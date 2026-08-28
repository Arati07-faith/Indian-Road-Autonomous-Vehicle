"""
Prediction Module ("The Imagination")
=====================================
Behavior classification and danger-bubble trajectory forecasting for
autonomous vehicles on unstructured Indian roads.
"""

from .models import TrackedObject, DangerBubble, ObjectPrediction, PredictionFrame
from .classifier import RuleBasedClassifier, BehaviorCategory, BaseClassifier
from .predictor import TrajectoryPredictor
from .mock_perception import MockPerceptionGenerator
from .webots_perception import WebotsObstacleTracker
from .webots_display import WebotsRadarDisplay

__all__ = [
    "TrackedObject",
    "DangerBubble",
    "ObjectPrediction",
    "PredictionFrame",
    "RuleBasedClassifier",
    "BehaviorCategory",
    "BaseClassifier",
    "TrajectoryPredictor",
    "MockPerceptionGenerator",
    "WebotsObstacleTracker",
    "WebotsRadarDisplay",
]

