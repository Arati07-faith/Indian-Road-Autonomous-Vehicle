"""
webots_perception.py
--------------------
Perception adapter for Webots Autonomous Vehicle Simulation.

Connects to Webots objects via:
1. Webots Supervisor Node API (Ground-truth global tracking of obstacle DEF / Solid nodes).
2. Webots Camera Recognition / Radar Sensor API (Onboard perception).

Maintains a sliding history window for each obstacle to calculate velocity,
heading, and heading variance dynamically during simulation execution.
"""

import math
import time
from typing import Dict, List, Tuple, Optional, Any
from .models import TrackedObject


class WebotsObstacleTracker:
    """
    Tracks obstacles in Webots across simulation time steps and builds
    TrackedObject instances with sliding temporal history.
    """

    def __init__(
        self,
        history_duration: float = 1.5,
        min_history_points: int = 2,
        class_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Args:
            history_duration: Time in seconds of past positions to retain (default: 1.5s).
            min_history_points: Minimum past points required for valid history.
            class_mapping: Optional dictionary mapping Webots node DEF/model names to standard classes
                           (e.g., {"COW_1": "cow", "PED_1": "pedestrian", "AUTO_1": "auto_rickshaw"}).
        """
        self.history_duration = history_duration
        self.min_history_points = min_history_points
        self.class_mapping = class_mapping or {}

        # Internal state: {object_id: [(x, y, t), ...]}
        self._history_buffers: Dict[str, List[Tuple[float, float, float]]] = {}
        # Object class cache: {object_id: obj_class}
        self._class_cache: Dict[str, str] = {}

    def register_class(self, object_id: str, obj_class: str) -> None:
        """Explicitly register the object class for a given ID."""
        self._class_cache[object_id] = obj_class

    def infer_class_from_name(self, name: str) -> str:
        """Infer standard object class taxonomy from node name or model string."""
        lower = name.lower()
        if name in self.class_mapping:
            return self.class_mapping[name]
        for key in ["cow", "cattle", "animal"]:
            if key in lower:
                return "cow"
        for key in ["pedestrian", "human", "person", "walker"]:
            if key in lower:
                return "pedestrian"
        for key in ["rickshaw", "auto", "tuk_tuk", "tuktuk"]:
            if key in lower:
                return "auto_rickshaw"
        for key in ["cyclist", "bicycle", "bike"]:
            if key in lower:
                return "cyclist"
        for key in ["car", "sedan", "suv", "taxi"]:
            if key in lower:
                return "car"
        for key in ["bus", "truck", "van", "lorry"]:
            if key in lower:
                return "bus"
        for key in ["pothole", "hole", "crater"]:
            if key in lower:
                return "pothole"
        for key in ["cart", "handcart", "vendor"]:
            if key in lower:
                return "cart"
        for key in ["barrier", "cone", "obstacle", "rock"]:
            if key in lower:
                return "barrier"
        return "obstacle"

    def update_object_position(
        self,
        object_id: str,
        position_2d: Tuple[float, float],
        timestamp: float,
        obj_class: Optional[str] = None,
    ) -> None:
        """
        Update the position of an obstacle at the current simulation timestamp.
        
        Args:
            object_id: Unique identifier for the obstacle.
            position_2d: (x, y) coordinates in meters (BEV / ground plane).
            timestamp: Simulation time in seconds.
            obj_class: Optional class label if known.
        """
        if obj_class:
            self._class_cache[object_id] = obj_class
        elif object_id not in self._class_cache:
            self._class_cache[object_id] = self.infer_class_from_name(object_id)

        if object_id not in self._history_buffers:
            self._history_buffers[object_id] = []

        buffer = self._history_buffers[object_id]
        x, y = position_2d
        buffer.append((float(x), float(y), float(timestamp)))

        # Prune points older than history_duration
        cutoff_time = timestamp - self.history_duration
        self._history_buffers[object_id] = [
            pt for pt in buffer if pt[2] >= cutoff_time
        ]

    def get_tracked_objects(self, current_timestamp: float) -> List[TrackedObject]:
        """
        Build and return the list of TrackedObject instances ready for prediction.
        
        Args:
            current_timestamp: Current simulation time in seconds.
            
        Returns:
            List of TrackedObject instances with current position and past history.
        """
        tracked_objects: List[TrackedObject] = []

        for obj_id, buffer in list(self._history_buffers.items()):
            if not buffer:
                continue

            # Latest position in buffer
            latest_x, latest_y, latest_t = buffer[-1]
            # Exclude stale objects not updated within 1.0 second
            if current_timestamp - latest_t > 1.0:
                continue

            # History is all points before the latest point
            history_points = buffer[:-1]

            obj_class = self._class_cache.get(obj_id, "obstacle")
            tracked = TrackedObject(
                id=obj_id,
                obj_class=obj_class,
                position=(latest_x, latest_y),
                timestamp=latest_t,
                history=history_points,
            )
            tracked_objects.append(tracked)

        return tracked_objects

    def reset(self) -> None:
        """Clear all tracking history."""
        self._history_buffers.clear()
        self._class_cache.clear()

    @staticmethod
    def webots_coords_to_bev(webots_pos_3d: List[float], coordinate_convention: str = "ENU") -> Tuple[float, float]:
        """
        Convert Webots 3D position to 2D Bird's-Eye-View (BEV) coordinates (x, y).
        
        In Webots:
        - ENU convention: ground is X (horizontal), Z (longitudinal / along road), Y (vertical).
        - FLU convention: ground is X (forward), Y (lateral / left), Z (up).
        
        Args:
            webots_pos_3d: [x, y, z] from Webots node.getPosition() or sensor.
            coordinate_convention: "ENU" (Webots default) or "FLU".
            
        Returns:
            (x, y) 2D plane coordinates in meters.
        """
        if coordinate_convention.upper() == "ENU":
            return (float(webots_pos_3d[0]), float(webots_pos_3d[2]))
        elif coordinate_convention.upper() == "FLU":
            return (float(webots_pos_3d[0]), float(webots_pos_3d[1]))
        else:
            return (float(webots_pos_3d[0]), float(webots_pos_3d[1]))
