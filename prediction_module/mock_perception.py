"""
mock_perception.py
------------------
Synthetic Perception Data Generator for Indian Road Scenarios.

Simulates realistic unstructured Indian road traffic containing:
- Stationary Cow (sitting on road lane)
- Weaving Pedestrian (abrupt direction shifts near roadside)
- Linear Car (steady highway speed)
- Swerving Auto-Rickshaw (high heading variance lane-cutting)
- Weaving Cyclist (sinusoidal lateral drift)
- Static Pothole (unmarked road hazard)

Allows developing, testing, and pitch demoing the Prediction module independently of the Perception team.
"""

import math
from typing import List, Tuple, Dict, Any
from .models import TrackedObject


class MockPerceptionGenerator:
    """
    Simulates perception tracking output over time.
    Generates single frames or step-by-step frame sequences with trajectory history.
    """

    def __init__(self, history_duration: float = 1.5, dt_history: float = 0.2):
        """
        Args:
            history_duration: Lookback window in seconds for past object positions.
            dt_history: Time resolution in seconds for historical trackpoints.
        """
        self.history_duration = history_duration
        self.dt_history = dt_history

    def _generate_trajectory_point(self, obj_id: str, t: float) -> Tuple[float, float]:
        """
        Closed-form trajectory formulas for each synthetic actor on an Indian road.
        
        World frame coordinates (X = forward along road, Y = lateral left/right).
        """
        if obj_id == "cow_01":
            # Stationary cow sitting near center-left lane
            return 14.0, 1.8

        elif obj_id == "pothole_01":
            # Static deep pothole on right shoulder
            return 22.0, -2.2

        elif obj_id == "car_01":
            # Linear car driving straight at constant 8.0 m/s (~29 km/h)
            x0, y0 = 2.0, 0.0
            vx, vy = 8.0, 0.0
            return x0 + vx * t, y0 + vy * t

        elif obj_id == "pedestrian_01":
            # Erratic pedestrian walking along roadside and suddenly jaywalking
            x0, y0 = 16.0, -3.0
            # Moves forward slowly, shifts direction dynamically at t > 0.5
            if t < 0.5:
                dx = 1.0 * t
                dy = 0.2 * t
            else:
                dx = 0.5 + 0.8 * (t - 0.5)
                dy = 0.1 + 1.6 * (t - 0.5)  # Sudden diagonal turn into lane
            return x0 + dx, y0 + dy

        elif obj_id == "auto_rickshaw_01":
            # Auto-rickshaw swerving dynamically across lanes
            x0, y0 = 8.0, -1.0
            # S-curve lane change trajectory
            x = x0 + 6.0 * t
            y = y0 + 1.8 * math.sin(1.8 * t)
            return x, y

        elif obj_id == "cyclist_01":
            # Cyclist weaving with sinusoidal wobble
            x0, y0 = 6.0, 3.2
            x = x0 + 3.0 * t
            y = y0 + 0.4 * math.sin(3.0 * t)
            return x, y

        else:
            return 10.0 + t, 0.0

    def generate_frame(self, t: float = 0.0) -> List[TrackedObject]:
        """
        Generate tracked objects at timestamp `t`, including historical trajectory points
        from `t - history_duration` to `t`.
        
        Args:
            t: Current simulation timestamp in seconds.
            
        Returns:
            List of TrackedObject instances.
        """
        actors = [
            ("cow_01", "cow"),
            ("pothole_01", "pothole"),
            ("car_01", "car"),
            ("pedestrian_01", "pedestrian"),
            ("auto_rickshaw_01", "auto_rickshaw"),
            ("cyclist_01", "cyclist"),
        ]

        tracked_objects = []

        for obj_id, obj_class in actors:
            # Current position at time t
            curr_x, curr_y = self._generate_trajectory_point(obj_id, t)

            # Generate history track points
            history: List[Tuple[float, float, float]] = []
            hist_t = t - self.history_duration
            while hist_t < t - 1e-4:
                hx, hy = self._generate_trajectory_point(obj_id, hist_t)
                history.append((round(hx, 3), round(hy, 3), round(hist_t, 3)))
                hist_t += self.dt_history

            tracked_objects.append(
                TrackedObject(
                    id=obj_id,
                    obj_class=obj_class,
                    position=(round(curr_x, 3), round(curr_y, 3)),
                    timestamp=round(t, 3),
                    history=history,
                )
            )

        return tracked_objects


def generate_mock_frame(t: float = 0.0) -> List[TrackedObject]:
    """Helper function to quickly generate a mock perception frame at time `t`."""
    generator = MockPerceptionGenerator()
    return generator.generate_frame(t)
