# wumpus_server.py
from flask import Flask, jsonify, request
from flask_cors import CORS
import random
from collections import deque
import heapq

app = Flask(__name__)
CORS(app)

GRID_SIZE = 4

# Game state
game_state = {
    "wumpus": None,
    "gold": None,
    "pits": [],
    "player": [0, 0],
    "ai": [0, 0],
    "game_over": False,
    "has_gold": False,
    "ai_has_gold": False,
    "visited": set(),
    "ai_visited": set(),
    "safe_cells": set(),
    "danger_cells": set(),
    "knowledge_base": {}
}

def initialize_game(stage=1):
    """Initialize game with different difficulty stages"""
    stages = {
        1: {
            "wumpus": (2, 1),
            "pits": [(1, 2), (3, 0)],
            "gold": (1, 1)
        },
        2: {
            "wumpus": (3, 2),
            "pits": [(0, 2), (2, 0), (3, 1)],
            "gold": (2, 2)
        },
        3: {
            "wumpus": (1, 3),
            "pits": [(2, 3), (0, 1), (3, 0)],
            "gold": (3, 3)
        },
        4: {
            "wumpus": (2, 2),
            "pits": [(1, 1), (3, 1), (1, 3), (3, 3)],
            "gold": (0, 3)
        }
    }
    
    config = stages.get(stage, stages[1])
    
    game_state.update({
        "wumpus": config["wumpus"],
        "gold": config["gold"],
        "pits": config["pits"],
        "player": [0, 0],
        "ai": [0, 0],
        "game_over": False,
        "has_gold": False,
        "ai_has_gold": False,
        "visited": {(0, 0)},
        "ai_visited": {(0, 0)},
        "safe_cells": {(0, 0)},
        "danger_cells": set(),
        "knowledge_base": {(0, 0): {"safe": True, "visited": True}}
    })
    
    return game_state

def get_neighbors(x, y):
    """Get valid neighboring cells"""
    neighbors = []
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
            neighbors.append((nx, ny))
    return neighbors

def get_percepts(x, y):
    """Get percepts at given position"""
    percepts = {
        "stench": False,
        "breeze": False,
        "glitter": False,
        "bump": False
    }
    
    # Check for stench (Wumpus nearby)
    wumpus_x, wumpus_y = game_state["wumpus"]
    if abs(x - wumpus_x) + abs(y - wumpus_y) == 1:
        percepts["stench"] = True
    
    # Check for breeze (Pit nearby)
    for pit_x, pit_y in game_state["pits"]:
        if abs(x - pit_x) + abs(y - pit_y) == 1:
            percepts["breeze"] = True
            break
    
    # Check for glitter (Gold here)
    gold_x, gold_y = game_state["gold"]
    if x == gold_x and y == gold_y:
        percepts["glitter"] = True
    
    return percepts

def update_knowledge_base(x, y, percepts):
    """Update AI knowledge base with new information"""
    kb = game_state["knowledge_base"]
    
    # Mark current cell as safe and visited
    kb[(x, y)] = {
        "safe": True,
        "visited": True,
        "stench": percepts["stench"],
        "breeze": percepts["breeze"],
        "glitter": percepts["glitter"]
    }
    
    game_state["safe_cells"].add((x, y))
    
    neighbors = get_neighbors(x, y)
    
    # If no percepts, all neighbors are safe
    if not percepts["stench"] and not percepts["breeze"]:
        for nx, ny in neighbors:
            game_state["safe_cells"].add((nx, ny))
            if (nx, ny) not in kb:
                kb[(nx, ny)] = {"safe": True, "visited": False}
    
    # If stench, Wumpus is in one of the neighbors
    if percepts["stench"]:
        for nx, ny in neighbors:
            if (nx, ny) not in game_state["safe_cells"]:
                if (nx, ny) not in kb:
                    kb[(nx, ny)] = {"possible_wumpus": True}
                else:
                    kb[(nx, ny)]["possible_wumpus"] = True
    
    # If breeze, Pit is in one of the neighbors
    if percepts["breeze"]:
        for nx, ny in neighbors:
            if (nx, ny) not in game_state["safe_cells"]:
                if (nx, ny) not in kb:
                    kb[(nx, ny)] = {"possible_pit": True}
                else:
                    kb[(nx, ny)]["possible_pit"] = True

def heuristic(pos1, pos2):
    """Manhattan distance heuristic"""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

def a_star_search(start, goal, safe_only=True):
    """A* pathfinding algorithm"""
    start_tuple = tuple(start)
    goal_tuple = tuple(goal)
    
    frontier = [(0, start_tuple)]
    came_from = {start_tuple: None}
    cost_so_far = {start_tuple: 0}
    
    while frontier:
        _, current = heapq.heappop(frontier)
        
        if current == goal_tuple:
            # Reconstruct path
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
        
        for neighbor in get_neighbors(current[0], current[1]):
            # Skip unsafe cells if safe_only is True
            if safe_only:
                kb = game_state["knowledge_base"]
                if neighbor in kb:
                    if kb[neighbor].get("possible_wumpus") or kb[neighbor].get("possible_pit"):
                        continue
                elif neighbor not in game_state["safe_cells"]:
                    continue
            
            new_cost = cost_so_far[current] + 1
            
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic(neighbor, goal_tuple)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current
    
    return None  # No path found

def get_ai_action():
    """Optimized AI decision making"""
    ai_x, ai_y = game_state["ai"]
    current_pos = (ai_x, ai_y)
    
    # Update knowledge base with current percepts
    percepts = get_percepts(ai_x, ai_y)
    update_knowledge_base(ai_x, ai_y, percepts)
    
    # Strategy 1: If has gold, return to start
    if game_state["ai_has_gold"]:
        path = a_star_search(game_state["ai"], [0, 0], safe_only=True)
        if path and len(path) > 1:
            return list(path[1])
        return None
    
    # Strategy 2: If glitter detected, grab gold
    if percepts["glitter"]:
        game_state["ai_has_gold"] = True
        return [ai_x, ai_y]  # Stay in place to grab gold
    
    # Strategy 3: Find path to gold if we know it's safe
    gold_pos = tuple(game_state["gold"])
    if gold_pos in game_state["safe_cells"]:
        path = a_star_search(game_state["ai"], list(gold_pos), safe_only=True)
        if path and len(path) > 1:
            return list(path[1])
    
    # Strategy 4: Explore safe unvisited cells
    safe_unvisited = []
    for cell in game_state["safe_cells"]:
        if cell not in game_state["ai_visited"]:
            safe_unvisited.append(cell)
    
    if safe_unvisited:
        # Find closest unvisited safe cell
        closest = min(safe_unvisited, key=lambda c: heuristic(current_pos, c))
        path = a_star_search(game_state["ai"], list(closest), safe_only=True)
        if path and len(path) > 1:
            return list(path[1])
    
    # Strategy 5: Explore adjacent safe cells
    for neighbor in get_neighbors(ai_x, ai_y):
        if neighbor in game_state["safe_cells"] and neighbor not in game_state["ai_visited"]:
            return list(neighbor)
    
    # Strategy 6: Move to any safe cell
    for neighbor in get_neighbors(ai_x, ai_y):
        if neighbor in game_state["safe_cells"]:
            return list(neighbor)
    
    return None

@app.route('/api/init', methods=['POST'])
def init_game():
    """Initialize new game"""
    data = request.json or {}
    stage = data.get('stage', 1)
    state = initialize_game(stage)
    return jsonify({
        "status": "success",
        "state": {
            "wumpus": state["wumpus"],
            "gold": state["gold"],
            "pits": state["pits"],
            "player": state["player"],
            "ai": state["ai"]
        }
    })

@app.route('/api/state', methods=['GET'])
def get_state():
    """Get current game state"""
    return jsonify({
        "player": game_state["player"],
        "ai": game_state["ai"],
        "wumpus": game_state["wumpus"],
        "gold": game_state["gold"],
        "pits": game_state["pits"],
        "has_gold": game_state["has_gold"],
        "ai_has_gold": game_state["ai_has_gold"],
        "game_over": game_state["game_over"]
    })

@app.route('/api/player/move', methods=['POST'])
def player_move():
    """Handle player movement"""
    if game_state["game_over"]:
        return jsonify({"error": "Game is over"}), 400
    
    data = request.json
    direction = data.get("direction")
    
    x, y = game_state["player"]
    
    if direction == "up" and y < GRID_SIZE - 1:
        y += 1
    elif direction == "down" and y > 0:
        y -= 1
    elif direction == "left" and x > 0:
        x -= 1
    elif direction == "right" and x < GRID_SIZE - 1:
        x += 1
    
    game_state["player"] = [x, y]
    game_state["visited"].add((x, y))
    
    percepts = get_percepts(x, y)
    
    # Check game over conditions
    if (x, y) == game_state["wumpus"]:
        game_state["game_over"] = True
        return jsonify({
            "player": game_state["player"],
            "percepts": percepts,
            "game_over": True,
            "result": "wumpus"
        })
    
    if (x, y) in game_state["pits"]:
        game_state["game_over"] = True
        return jsonify({
            "player": game_state["player"],
            "percepts": percepts,
            "game_over": True,
            "result": "pit"
        })
    
    return jsonify({
        "player": game_state["player"],
        "percepts": percepts,
        "game_over": False
    })

@app.route('/api/player/grab', methods=['POST'])
def player_grab():
    """Player grabs gold"""
    x, y = game_state["player"]
    if (x, y) == game_state["gold"] and not game_state["has_gold"]:
        game_state["has_gold"] = True
        return jsonify({"success": True, "has_gold": True})
    return jsonify({"success": False, "has_gold": game_state["has_gold"]})

@app.route('/api/ai/move', methods=['POST'])
def ai_move():
    """AI makes optimal move"""
    if game_state["game_over"]:
        return jsonify({"error": "Game is over"}), 400
    
    next_pos = get_ai_action()
    
    if next_pos is None:
        return jsonify({
            "ai": game_state["ai"],
            "percepts": get_percepts(*game_state["ai"]),
            "message": "No safe move available"
        })
    
    x, y = next_pos
    game_state["ai"] = [x, y]
    game_state["ai_visited"].add((x, y))
    
    percepts = get_percepts(x, y)
    
    # Check game over conditions
    if (x, y) == game_state["wumpus"]:
        game_state["game_over"] = True
        return jsonify({
            "ai": game_state["ai"],
            "percepts": percepts,
            "game_over": True,
            "result": "wumpus"
        })
    
    if (x, y) in game_state["pits"]:
        game_state["game_over"] = True
        return jsonify({
            "ai": game_state["ai"],
            "percepts": percepts,
            "game_over": True,
            "result": "pit"
        })
    
    # Check win condition
    if game_state["ai_has_gold"] and x == 0 and y == 0:
        game_state["game_over"] = True
        return jsonify({
            "ai": game_state["ai"],
            "percepts": percepts,
            "game_over": True,
            "result": "win"
        })
    
    return jsonify({
        "ai": game_state["ai"],
        "percepts": percepts,
        "game_over": False,
        "has_gold": game_state["ai_has_gold"]
    })

@app.route('/api/reset', methods=['POST'])
def reset_game():
    """Reset game"""
    data = request.json or {}
    stage = data.get('stage', 1)
    initialize_game(stage)
    return jsonify({"status": "success", "message": "Game reset"})

if __name__ == '__main__':
    initialize_game()
    app.run(debug=True, port=5000)
