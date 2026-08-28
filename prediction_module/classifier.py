"""
classifier.py
-------------
Behavior classification module. Categorizes tracked objects into STATIC, ERRATIC, or LINEAR
using primary object class mapping refined by motion history kinematics (speed & heading variance).

Designed with an abstract interface (BaseClassifier) so a real ML classifier can replace
the rule-based logic seamlessly in the future.
"""

from abc import ABC, abstractmethod
import math
from typing import Tuple, List
from .models import TrackedObject


class BehaviorCategory:
    STATIC = "STATIC"
    ERRATIC = "ERRATIC"
    LINEAR = "LINEAR"


class BaseClassifier(ABC):
    """Abstract base class for behavior classifiers."""

    @abstractmethod
    def classify(self, tracked_obj: TrackedObject) -> str:
        """
        Classify tracked object into BehaviorCategory (STATIC, ERRATIC, LINEAR).
        
        Args:
            tracked_obj: TrackedObject input from Perception
            
        Returns:
            Behavior category string: "STATIC", "ERRATIC", or "LINEAR"
        """
        pass

    @abstractmethod
    def compute_kinematics(self, tracked_obj: TrackedObject) -> Tuple[float, float, float]:
        """
        Compute current speed (m/s), heading (radians), and heading variance (radians) from object history.
        
        Returns:
            (speed, heading, heading_variance)
        """
        pass


class RuleBasedClassifier(BaseClassifier):
    """
    Rule-based behavior classifier.
    
    Rule pipeline:
    1. Default category based on object class taxonomy.
    2. Kinematic refinement using motion history:
       - If speed < static_speed_threshold -> STATIC (e.g., parked car or idle pedestrian).
       - If heading variance > erratic_heading_var_threshold -> ERRATIC (e.g., swerving auto-rickshaw).
    """

    DEFAULT_CLASS_MAPPING = {
        # Static obstacles
        "cow": BehaviorCategory.STATIC,
        "parked_cart": BehaviorCategory.STATIC,
        "pothole": BehaviorCategory.STATIC,
        "barrier": BehaviorCategory.STATIC,
        "boulder": BehaviorCategory.STATIC,
        "cart": BehaviorCategory.STATIC,
        "static_object": BehaviorCategory.STATIC,
        
        # Erratic actors
        "pedestrian": BehaviorCategory.ERRATIC,
        "cyclist": BehaviorCategory.ERRATIC,
        "dog": BehaviorCategory.ERRATIC,
        "auto_rickshaw": BehaviorCategory.ERRATIC,
        "goat": BehaviorCategory.ERRATIC,
        
        # Linear dynamic vehicles
        "car": BehaviorCategory.LINEAR,
        "bus": BehaviorCategory.LINEAR,
        "truck": BehaviorCategory.LINEAR,
        "motorcycle": BehaviorCategory.LINEAR,
    }

    def __init__(
        self,
        static_speed_threshold: float = 0.15,
        erratic_heading_var_threshold: float = 0.35,
    ):
        """
        Args:
            static_speed_threshold: Speed below which object is deemed STATIC (m/s).
            erratic_heading_var_threshold: Heading std dev (radians) above which motion is ERRATIC.
        """
        self.static_speed_threshold = static_speed_threshold
        self.erratic_heading_var_threshold = erratic_heading_var_threshold

    def compute_kinematics(self, tracked_obj: TrackedObject) -> Tuple[float, float, float]:
        """
        Calculates speed (m/s), current heading (radians), and heading variance across history.
        Uses pure Python math without external dependencies.
        """
        history = tracked_obj.history
        curr_pos = tracked_obj.position
        curr_t = tracked_obj.timestamp

        # Combine history with current position
        pts = list(history)
        if not pts or (pts[-1][0] != curr_pos[0] or pts[-1][1] != curr_pos[1]):
            pts.append((curr_pos[0], curr_pos[1], curr_t))

        if len(pts) < 2:
            # Single point observation — default speed = 0, heading = 0, variance = 0
            return 0.0, 0.0, 0.0

        # Calculate point-to-point velocities and headings
        velocities = []
        headings = []
        
        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i-1][0]
            dy = pts[i][1] - pts[i-1][1]
            dt = pts[i][2] - pts[i-1][2]
            
            if dt <= 1e-4:
                continue
                
            v_x = dx / dt
            v_y = dy / dt
            spd = math.hypot(v_x, v_y)
            hdg = math.atan2(v_y, v_x)
            
            velocities.append(spd)
            headings.append(hdg)

        if not velocities:
            return 0.0, 0.0, 0.0

        # Recent speed (most recent step)
        speed = velocities[-1]
        
        # Most recent heading
        heading = headings[-1]

        # Calculate circular heading variance (handling angle wrap-around properly)
        if len(headings) >= 2:
            sin_sum = sum(math.sin(h) for h in headings)
            cos_sum = sum(math.cos(h) for h in headings)
            mean_heading = math.atan2(sin_sum, cos_sum)
            
            # Angular differences from mean
            diffs = [math.atan2(math.sin(h - mean_heading), math.cos(h - mean_heading)) for h in headings]
            variance = sum(d**2 for d in diffs) / len(diffs)
            heading_var = math.sqrt(variance)
        else:
            heading_var = 0.0

        return speed, heading, heading_var

    def classify(self, tracked_obj: TrackedObject) -> str:
        """
        Classifies behavior category based on taxonomy default and kinematic refinement.
        """
        # Step 1: Default category based on object class
        cls_lower = tracked_obj.obj_class.lower()
        category = self.DEFAULT_CLASS_MAPPING.get(cls_lower, BehaviorCategory.LINEAR)

        # Step 2: Extract motion kinematics
        speed, heading, heading_var = self.compute_kinematics(tracked_obj)

        # Step 3: Kinematic Refinement
        # Rule A: Near-zero speed objects become STATIC (e.g. parked car, stopped pedestrian)
        if speed < self.static_speed_threshold:
            category = BehaviorCategory.STATIC

        # Rule B: High heading variance or dynamic swerving escalates to ERRATIC
        elif heading_var > self.erratic_heading_var_threshold:
            category = BehaviorCategory.ERRATIC

        return category
