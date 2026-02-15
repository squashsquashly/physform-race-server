#!/usr/bin/env python3
"""
PhysForm Live Demo - Robot Racing WebSocket Server

Real-time robot race simulation comparing physics-aware vs baseline navigation.
Uses A* pathfinding with physics-aware agent avoiding RF dead zones.

Usage: python race_server.py --host 0.0.0.0 --port 8080
"""

import argparse
import asyncio
import heapq
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, List, Tuple, Dict

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

GRID_SIZE = 32
TICK_RATE = 15  # Updates per second
ROBOT_SPEED = 0.15  # Grid cells per tick
SIGNAL_DROP_THRESHOLD = 0.3
SIGNAL_DROP_DURATION = 5  # Ticks below threshold = 1 drop

# Material RF attenuation (dB at 2.4GHz)
MATERIAL_RF_LOSS = {
    0: 0.0,    # Air
    1: 12.0,   # Concrete
    2: 8.0,    # Brick
    3: 2.5,    # Glass
    4: 3.0,    # Gypsum
    5: 45.0,   # Metal
}


# =============================================================================
# PHYSICS SIMULATION
# =============================================================================

def compute_rf_field(building: np.ndarray) -> np.ndarray:
    """
    Compute RF signal strength field from building geometry.
    Places AP at center, computes signal with wall attenuation.
    """
    h, w = building.shape[:2]
    rf_field = np.ones((h, w), dtype=np.float32)
    
    # Access point at center
    ap_x, ap_y = w // 2, h // 2
    
    for y in range(h):
        for x in range(w):
            if building[y, x, 0] > 0:  # Wall cell
                rf_field[y, x] = 0.1
                continue
            
            # Ray trace from AP to this point
            distance = math.sqrt((x - ap_x)**2 + (y - ap_y)**2)
            if distance < 0.1:
                rf_field[y, x] = 1.0
                continue
            
            # Count walls crossed
            total_loss_db = 0.0
            steps = max(int(distance * 2), 1)
            for i in range(1, steps):
                t = i / steps
                cx = int(ap_x + t * (x - ap_x))
                cy = int(ap_y + t * (y - ap_y))
                if 0 <= cx < w and 0 <= cy < h:
                    mat = int(building[cy, cx, 0])
                    if mat > 0:
                        total_loss_db += MATERIAL_RF_LOSS.get(mat, 5.0) / 2
            
            # Free space path loss (simplified)
            fspl_db = 20 * math.log10(max(distance, 1)) + 20
            total_loss_db += fspl_db
            
            # Convert to linear signal strength (0-1)
            signal = 10 ** (-total_loss_db / 40)
            rf_field[y, x] = min(1.0, max(0.0, signal))
    
    return rf_field


def find_dead_zones(rf_field: np.ndarray, threshold: float = 0.3) -> set:
    """Find cells with signal below threshold."""
    dead = set()
    for y in range(rf_field.shape[0]):
        for x in range(rf_field.shape[1]):
            if rf_field[y, x] < threshold:
                dead.add((x, y))
    return dead


# =============================================================================
# A* PATHFINDING
# =============================================================================

def astar(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    building: np.ndarray,
    avoid_cells: set = None
) -> List[Tuple[float, float]]:
    """
    A* pathfinding with optional cell avoidance.
    Returns path as list of (x, y) waypoints.
    """
    h, w = building.shape[:2]
    avoid_cells = avoid_cells or set()
    
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    def neighbors(pos):
        x, y = pos
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                if building[ny, nx, 0] == 0:  # Not a wall
                    yield (nx, ny)
    
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    while open_set:
        _, current = heapq.heappop(open_set)
        
        if current == goal:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            # Convert to float coords (cell centers)
            return [(x + 0.5, y + 0.5) for x, y in path]
        
        for neighbor in neighbors(current):
            # Extra cost for cells to avoid
            avoid_penalty = 50.0 if neighbor in avoid_cells else 0.0
            
            # Diagonal movement cost
            dx = abs(neighbor[0] - current[0])
            dy = abs(neighbor[1] - current[1])
            move_cost = 1.414 if dx + dy == 2 else 1.0
            
            tentative_g = g_score[current] + move_cost + avoid_penalty
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    
    # No path found - return direct line
    return [(start[0] + 0.5, start[1] + 0.5), (goal[0] + 0.5, goal[1] + 0.5)]


# =============================================================================
# ROBOT STATE
# =============================================================================

@dataclass
class Robot:
    x: float
    y: float
    path: List[Tuple[float, float]] = field(default_factory=list)
    path_index: int = 0
    signal: float = 1.0
    drops: int = 0
    low_signal_ticks: int = 0
    finished: bool = False
    finish_time: float = 0.0
    
    def move_toward_next_waypoint(self, speed: float):
        if self.path_index >= len(self.path):
            return
        
        target = self.path[self.path_index]
        dx = target[0] - self.x
        dy = target[1] - self.y
        dist = math.sqrt(dx*dx + dy*dy)
        
        if dist < speed:
            self.x, self.y = target
            self.path_index += 1
        else:
            self.x += (dx / dist) * speed
            self.y += (dy / dist) * speed
    
    def update_signal(self, rf_field: np.ndarray):
        gx, gy = int(self.x), int(self.y)
        if 0 <= gx < rf_field.shape[1] and 0 <= gy < rf_field.shape[0]:
            self.signal = float(rf_field[gy, gx])
        else:
            self.signal = 0.5
        
        # Track signal drops
        if self.signal < SIGNAL_DROP_THRESHOLD:
            self.low_signal_ticks += 1
            if self.low_signal_ticks >= SIGNAL_DROP_DURATION:
                self.drops += 1
                self.low_signal_ticks = 0
        else:
            self.low_signal_ticks = 0
    
    def check_finished(self, goal: Tuple[int, int], start_time: float):
        gx, gy = goal
        if abs(self.x - (gx + 0.5)) < 0.5 and abs(self.y - (gy + 0.5)) < 0.5:
            if not self.finished:
                self.finished = True
                self.finish_time = time.time() - start_time


# =============================================================================
# RACE SESSION
# =============================================================================

class RaceSession:
    def __init__(
        self,
        building: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int]
    ):
        self.building = building
        self.start = start
        self.goal = goal
        self.rf_field = compute_rf_field(building)
        self.dead_zones = find_dead_zones(self.rf_field)
        
        # Physics robot avoids dead zones
        physics_path = astar(start, goal, building, self.dead_zones)
        self.physics_robot = Robot(
            x=start[0] + 0.5,
            y=start[1] + 0.5,
            path=physics_path
        )
        
        # Baseline robot ignores RF
        baseline_path = astar(start, goal, building, avoid_cells=set())
        self.baseline_robot = Robot(
            x=start[0] + 0.5,
            y=start[1] + 0.5,
            path=baseline_path
        )
        
        self.tick = 0
        self.start_time = time.time()
        self.complete = False
        
        logger.info(f"Race initialized: {start} -> {goal}")
        logger.info(f"Dead zones: {len(self.dead_zones)}")
        logger.info(f"Physics path: {len(physics_path)} waypoints")
        logger.info(f"Baseline path: {len(baseline_path)} waypoints")
    
    def step(self) -> dict:
        """Advance simulation one tick, return state update."""
        self.tick += 1
        
        # Move robots
        self.physics_robot.move_toward_next_waypoint(ROBOT_SPEED)
        self.baseline_robot.move_toward_next_waypoint(ROBOT_SPEED)
        
        # Update signals
        self.physics_robot.update_signal(self.rf_field)
        self.baseline_robot.update_signal(self.rf_field)
        
        # Check finish
        self.physics_robot.check_finished(self.goal, self.start_time)
        self.baseline_robot.check_finished(self.goal, self.start_time)
        
        # Determine status
        physics_status = "finished" if self.physics_robot.finished else (
            "signal_lost" if self.physics_robot.signal < 0.3 else "moving"
        )
        baseline_status = "finished" if self.baseline_robot.finished else (
            "signal_lost" if self.baseline_robot.signal < 0.3 else "moving"
        )
        
        # Check if race complete
        if self.physics_robot.finished and self.baseline_robot.finished:
            self.complete = True
        
        return {
            "type": "update",
            "tick": self.tick,
            "physics_robot": {
                "x": round(self.physics_robot.x, 2),
                "y": round(self.physics_robot.y, 2),
                "signal": round(self.physics_robot.signal, 2),
                "status": physics_status,
                "drops": self.physics_robot.drops
            },
            "baseline_robot": {
                "x": round(self.baseline_robot.x, 2),
                "y": round(self.baseline_robot.y, 2),
                "signal": round(self.baseline_robot.signal, 2),
                "status": baseline_status,
                "drops": self.baseline_robot.drops
            }
        }
    
    def get_result(self) -> dict:
        """Get final race results."""
        physics_time = self.physics_robot.finish_time
        baseline_time = self.baseline_robot.finish_time
        
        if physics_time < baseline_time:
            winner = "physics"
        elif baseline_time < physics_time:
            winner = "baseline"
        else:
            winner = "tie"
        
        return {
            "type": "complete",
            "physics_time": round(physics_time, 1),
            "baseline_time": round(baseline_time, 1),
            "physics_drops": self.physics_robot.drops,
            "baseline_drops": self.baseline_robot.drops,
            "winner": winner,
            "improvement": round((baseline_time - physics_time) / baseline_time * 100, 1) if baseline_time > 0 else 0
        }


# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(title="PhysForm Robot Racing Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "physform-race-server"}


@app.websocket("/race")
async def race_websocket(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connected")
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message.get("type") == "start_race":
                # Parse building data
                building_data = message.get("building", [])
                start = tuple(message.get("start", [5, 5]))
                goal = tuple(message.get("goal", [27, 27]))
                
                # Convert to numpy array
                if isinstance(building_data, list) and len(building_data) > 0:
                    # Handle sparse format: [[x, y, z, mat], ...]
                    if isinstance(building_data[0], list) and len(building_data[0]) == 4:
                        building = np.zeros((GRID_SIZE, GRID_SIZE, 1), dtype=np.int32)
                        for voxel in building_data:
                            x, y, z, mat = voxel
                            if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                                building[y, x, 0] = mat
                    else:
                        # Assume dense 3D array
                        building = np.array(building_data, dtype=np.int32)
                        if building.ndim == 3:
                            building = building[:, :, :1]  # Take first layer
                        elif building.ndim == 2:
                            building = building[:, :, np.newaxis]
                else:
                    # Empty building - create demo
                    building = np.zeros((GRID_SIZE, GRID_SIZE, 1), dtype=np.int32)
                    # Add some walls
                    building[10:12, 5:25, 0] = 1
                    building[20:22, 8:28, 0] = 1
                    building[5:25, 15:17, 0] = 5  # Metal wall
                
                # Initialize race
                session = RaceSession(building, start, goal)
                
                # Send race started
                await websocket.send_json({
                    "type": "race_started",
                    "grid_size": GRID_SIZE,
                    "start": start,
                    "goal": goal,
                    "dead_zones": len(session.dead_zones)
                })
                
                # Run simulation loop
                tick_interval = 1.0 / TICK_RATE
                
                while not session.complete:
                    update = session.step()
                    await websocket.send_json(update)
                    await asyncio.sleep(tick_interval)
                    
                    # Timeout after 60 seconds
                    if session.tick > TICK_RATE * 60:
                        break
                
                # Send result
                result = session.get_result()
                await websocket.send_json(result)
                logger.info(f"Race complete: {result}")
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    
    logger.info(f"Starting race server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
