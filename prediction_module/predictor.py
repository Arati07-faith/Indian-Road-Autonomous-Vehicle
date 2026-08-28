"""
predictor.py
------------
Trajectory & Danger-Bubble Predictor ("The Imagination").
Generates future positions and spatial uncertainty regions ("Danger Bubbles") out to 3.0s
at 0.5s timesteps for tracked objects based on their behavior category (STATIC, ERRATIC, LINEAR).
"""

import math
from typing import List, Optional
from .models import TrackedObject, DangerBubble, ObjectPrediction, PredictionFrame
from .classifier import RuleBasedClassifier, BehaviorCategory, BaseClassifier


class TrajectoryPredictor:
    """
    Core trajectory and danger bubble predictor.
    
    Generates predictions for timesteps t = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] seconds.
    """

    DEFAULT_TIMESTEPS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    # Object base footprint dimensions (semi-major, semi-minor, base_radius)
    OBJECT_FOOTPRINTS = {
        "cow": {"r0": 1.0, "a0": 1.2, "b0": 0.6},
        "pothole": {"r0": 0.5, "a0": 0.5, "b0": 0.5},
        "parked_cart": {"r0": 1.0, "a0": 1.2, "b0": 0.8},
        "cart": {"r0": 1.0, "a0": 1.2, "b0": 0.8},
        "pedestrian": {"r0": 0.5, "a0": 0.5, "b0": 0.5},
        "cyclist": {"r0": 0.8, "a0": 1.0, "b0": 0.5},
        "auto_rickshaw": {"r0": 1.2, "a0": 1.5, "b0": 0.9},
        "car": {"r0": 1.5, "a0": 2.2, "b0": 1.0},
        "bus": {"r0": 2.5, "a0": 5.0, "b0": 1.4},
        "truck": {"r0": 2.5, "a0": 5.5, "b0": 1.5},
        "motorcycle": {"r0": 0.8, "a0": 1.1, "b0": 0.5},
        "dog": {"r0": 0.4, "a0": 0.5, "b0": 0.3},
    }

    def __init__(
        self,
        classifier: Optional[BaseClassifier] = None,
        sigma_static: float = 0.05,
        sigma_linear_lon: float = 0.35,
        sigma_linear_lat: float = 0.15,
        sigma_erratic: float = 1.10,
    ):
        """
        Args:
            classifier: Classifier instance to determine object categories. Defaults to RuleBasedClassifier.
            sigma_static: Radius expansion rate for STATIC objects (m/s).
            sigma_linear_lon: Longitudinal uncertainty growth rate for LINEAR objects (m/s).
            sigma_linear_lat: Lateral uncertainty growth rate for LINEAR objects (m/s).
            sigma_erratic: Rapid circular expansion rate for ERRATIC actors (m/s).
        """
        self.classifier = classifier or RuleBasedClassifier()
        self.sigma_static = sigma_static
        self.sigma_linear_lon = sigma_linear_lon
        self.sigma_linear_lat = sigma_linear_lat
        self.sigma_erratic = sigma_erratic

    def _get_footprint(self, obj_class: str) -> dict:
        cls_lower = obj_class.lower()
        return self.OBJECT_FOOTPRINTS.get(
            cls_lower, {"r0": 0.8, "a0": 1.5, "b0": 0.8}
        )

    def predict_object(
        self,
        tracked_obj: TrackedObject,
        timesteps: Optional[List[float]] = None,
        override_category: Optional[str] = None,
    ) -> ObjectPrediction:
        """
        Predict future trajectory and danger bubbles for a single tracked object.
        
        Args:
            tracked_obj: TrackedObject input from Perception
            timesteps: Future time horizons in seconds. Defaults to [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
            override_category: Optional category override (STATIC, ERRATIC, LINEAR)
            
        Returns:
            ObjectPrediction containing category, speed, heading, and list of DangerBubbles
        """
        t_steps = timesteps or self.DEFAULT_TIMESTEPS

        # 1. Compute current kinematics
        speed, heading, _ = self.classifier.compute_kinematics(tracked_obj)

        # 2. Determine behavior category
        category = override_category or self.classifier.classify(tracked_obj)

        # 3. Footprint base dimensions
        footprint = self._get_footprint(tracked_obj.obj_class)
        r0 = footprint["r0"]
        a0 = footprint["a0"]
        b0 = footprint["b0"]

        x0, y0 = tracked_obj.position
        bubbles: List[DangerBubble] = []

        # 4. Generate predictions per timestep
        for dt in t_steps:
            if category == BehaviorCategory.STATIC:
                # STATIC: Position remains unchanged, radius grows slowly (tracking margin)
                pred_x = x0
                pred_y = y0
                r_t = r0 + self.sigma_static * dt
                
                bubble = DangerBubble(
                    t=dt,
                    x=pred_x,
                    y=pred_y,
                    radius=r_t,
                    major_axis=r_t,
                    minor_axis=r_t,
                    heading=0.0,
                )

            elif category == BehaviorCategory.LINEAR:
                # LINEAR: Constant velocity extrapolation + longitudinal & lateral uncertainty ellipse
                pred_x = x0 + speed * math.cos(heading) * dt
                pred_y = y0 + speed * math.sin(heading) * dt

                # Longitudinal uncertainty grows with speed and time
                major = a0 + (speed * dt * 0.15) + self.sigma_linear_lon * dt
                # Lateral drift grows modestly with time
                minor = b0 + self.sigma_linear_lat * dt
                # Isotropic equivalent bounding radius
                equiv_r = max(major, minor)

                bubble = DangerBubble(
                    t=dt,
                    x=pred_x,
                    y=pred_y,
                    radius=equiv_r,
                    major_axis=major,
                    minor_axis=minor,
                    heading=heading,
                )

            elif category == BehaviorCategory.ERRATIC:
                # ERRATIC: Dampened/mean forward velocity + rapidly expanding isotropic circle
                # We assume a slight forward drift but large multidirectional uncertainty
                pred_x = x0 + (speed * 0.5) * math.cos(heading) * dt
                pred_y = y0 + (speed * 0.5) * math.sin(heading) * dt

                # Radius expands rapidly in all directions
                r_t = r0 + (speed * dt * 0.25) + self.sigma_erratic * dt

                bubble = DangerBubble(
                    t=dt,
                    x=pred_x,
                    y=pred_y,
                    radius=r_t,
                    major_axis=r_t,
                    minor_axis=r_t,
                    heading=heading,
                )

            else:
                # Fallback default
                pred_x = x0
                pred_y = y0
                bubble = DangerBubble(t=dt, x=pred_x, y=pred_y, radius=r0)

            bubbles.append(bubble)

        return ObjectPrediction(
            id=tracked_obj.id,
            obj_class=tracked_obj.obj_class,
            category=category,
            speed=speed,
            heading=heading,
            predictions=bubbles,
        )

    def predict_frame(
        self,
        tracked_objects: List[TrackedObject],
        frame_timestamp: float = 0.0,
        timesteps: Optional[List[float]] = None,
    ) -> PredictionFrame:
        """
        Predict future danger bubbles for all tracked objects in a frame.
        
        Args:
            tracked_objects: List of TrackedObject instances from Perception
            frame_timestamp: Current frame timestamp in seconds
            timesteps: Future lookahead steps in seconds
            
        Returns:
            PredictionFrame containing timestamp and list of ObjectPredictions
        """
        predictions = [
            self.predict_object(obj, timesteps=timesteps) for obj in tracked_objects
        ]
        return PredictionFrame(timestamp=frame_timestamp, objects=predictions)
