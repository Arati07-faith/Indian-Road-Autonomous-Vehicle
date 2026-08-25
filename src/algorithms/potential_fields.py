"""Artificial Potential Field (APF) fallback planner for unstructured spaces."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from src.utils.kinematics import VehicleState
from src.utils.costmap_manager import CostmapManager

# APF Configuration Weights
KP = 5.0      # Attractive potential gain (pull to target)
ETA = 100.0   # Repulsive potential gain (push from obstacles)
MAX_A = 2.0   # Maximum attractive force magnitude
MAX_R = 5.0   # Maximum repulsive force magnitude
AREA = 10.0   # Area of influence for obstacles (metres)

@dataclass
class APFResult:
    """Result of the potential field calculation."""
    target_speed: float
    target_steering: float
    force_x: float
    force_y: float

class PotentialFieldPlanner:
    """Calculates attractive and repulsive forces for fallback navigation."""

    def __init__(self, costmap: CostmapManager):
        self.costmap = costmap

    def _calc_attractive_potential(self, x: float, y: float, gx: float, gy: float) -> Tuple[float, float]:
        """Calculate the attractive force vector pulling the vehicle to the goal."""
        dx = gx - x
        dy = gy - y
        angle = math.atan2(dy, dx)
        
        # Distance to goal
        dist = math.hypot(dx, dy)
        
        # Cap the attractive force so it doesn't overwhelm repulsive forces near the target
        force = min(KP * dist, MAX_A)
        
        fx = force * math.cos(angle)
        fy = force * math.sin(angle)
        return fx, fy

    def _calc_repulsive_potential(self, x: float, y: float) -> Tuple[float, float]:
        """Calculate the repulsive force vector pushing the vehicle away from obstacles."""
        fx, fy = 0.0, 0.0
        
        # Iterate through exact obstacle polygons in the costmap
        for obstacle in self.costmap.obstacles:
            # Find the closest point on the obstacle to the vehicle's current (x, y)
            from shapely.geometry import Point
            vehicle_point = Point(x, y)
            
            # Get distance and nearest point (simplified via Shapely)
            closest_point = obstacle.nearest_points(vehicle_point, obstacle)[1]
            ox, oy = closest_point.x, closest_point.y
            
            dx = x - ox
            dy = y - oy
            dist = math.hypot(dx, dy)
            
            # Only apply repulsive force if within the area of influence
            if 0.1 < dist <= AREA:  # Avoid division by zero
                # Formula: ETA * (1/dist - 1/AREA) * (1/dist^2)
                dq = dist
                repulsive_mag = ETA * (1.0 / dq - 1.0 / AREA) / (dq ** 2)
                
                # Cap repulsive force to prevent erratic math spikes
                repulsive_mag = min(repulsive_mag, MAX_R)
                
                angle = math.atan2(dy, dx)
                fx += repulsive_mag * math.cos(angle)
                fy += repulsive_mag * math.sin(angle)
                
        return fx, fy

    def calculate_commands(self, state: VehicleState, goal_x: float, goal_y: float) -> Optional[APFResult]:
        """Calculate the resultant force and convert it to vehicle commands."""
        
        # 1. Attractive force to goal
        fax, fay = self._calc_attractive_potential(state.x, state.y, goal_x, goal_y)
        
        # 2. Repulsive force from obstacles
        frx, fry = self._calc_repulsive_potential(state.x, state.y)
        
        # 3. Resultant vector
        rx = fax + frx
        ry = fay + fry
        
        # Calculate desired heading based on the resultant vector
        desired_yaw = math.atan2(ry, rx)
        
        # Calculate steering error (difference between desired yaw and current yaw)
        yaw_error = desired_yaw - state.yaw
        
        # Normalize yaw error to [-pi, pi]
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
        
        # Proportional control for steering
        steering_command = yaw_error * 0.5 
        
        # Speed control: slow down if facing high repulsive forces
        vector_magnitude = math.hypot(rx, ry)
        target_speed = min(vector_magnitude, self.costmap.vehicle_params.max_speed)
        
        # Brake drastically if repulsive forces are overwhelming the attractive force
        if math.hypot(frx, fry) > math.hypot(fax, fay):
            target_speed *= 0.2  # Crawl speed
            
        return APFResult(
            target_speed=max(0.0, target_speed),
            target_steering=steering_command,
            force_x=rx,
            force_y=ry
        )