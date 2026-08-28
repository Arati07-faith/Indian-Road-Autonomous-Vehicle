"""
test_predictor.py
-----------------
Unit tests for Prediction Module ("The Imagination").
Tests behavior classification, motion history refinement, trajectory forecasting,
danger bubble growth dynamics, and JSON serialization.
"""

import math
import unittest
from prediction_module.models import TrackedObject, DangerBubble, PredictionFrame
from prediction_module.classifier import RuleBasedClassifier, BehaviorCategory
from prediction_module.predictor import TrajectoryPredictor
from prediction_module.mock_perception import generate_mock_frame, MockPerceptionGenerator


class TestPredictionModule(unittest.TestCase):

    def setUp(self):
        self.classifier = RuleBasedClassifier()
        self.predictor = TrajectoryPredictor(classifier=self.classifier)

    def test_static_cow_prediction(self):
        """Verify STATIC cow center remains fixed and radius grows at small drift rate."""
        history = [(14.0, 1.8, 0.0), (14.0, 1.8, 0.5), (14.0, 1.8, 1.0)]
        cow = TrackedObject(
            id="cow_test",
            obj_class="cow",
            position=(14.0, 1.8),
            timestamp=1.0,
            history=history,
        )

        pred = self.predictor.predict_object(cow, timesteps=[0.5, 1.0, 2.0, 3.0])

        self.assertEqual(pred.category, BehaviorCategory.STATIC)
        self.assertEqual(pred.speed, 0.0)

        # Center must remain exactly at (14.0, 1.8) for all future timesteps
        for bubble in pred.predictions:
            self.assertAlmostEqual(bubble.x, 14.0, places=3)
            self.assertAlmostEqual(bubble.y, 1.8, places=3)
            # Radius grows slowly: r_t = r0 + sigma_static * dt
            self.assertGreater(bubble.radius, 0.95)
            self.assertLessEqual(bubble.radius, 1.0 + 0.05 * 3.0 + 1e-3)

    def test_linear_car_prediction(self):
        """Verify LINEAR car extrapolates along heading with elliptical elongation."""
        # Car moving along +X axis at 10 m/s
        history = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.5), (10.0, 0.0, 1.0)]
        car = TrackedObject(
            id="car_test",
            obj_class="car",
            position=(10.0, 0.0),
            timestamp=1.0,
            history=history,
        )

        pred = self.predictor.predict_object(car, timesteps=[1.0, 2.0, 3.0])

        self.assertEqual(pred.category, BehaviorCategory.LINEAR)
        self.assertAlmostEqual(pred.speed, 10.0, places=1)
        self.assertAlmostEqual(pred.heading, 0.0, places=2)

        # Test future positions at t=1.0s, 2.0s, 3.0s
        t3_bubble = pred.predictions[2]  # t = 3.0s
        expected_x = 10.0 + 10.0 * 3.0  # 40.0m
        self.assertAlmostEqual(t3_bubble.x, expected_x, delta=0.2)
        self.assertAlmostEqual(t3_bubble.y, 0.0, delta=0.1)

        # Major axis (longitudinal) should be larger than minor axis (lateral)
        self.assertGreater(t3_bubble.major_axis, t3_bubble.minor_axis)
        self.assertAlmostEqual(t3_bubble.heading, 0.0, delta=0.05)

    def test_erratic_pedestrian_prediction(self):
        """Verify ERRATIC pedestrian isotropic bubble expands rapidly over time."""
        # Pedestrian changing direction across history
        history = [(15.0, -3.0, 0.0), (15.5, -2.8, 0.5), (16.0, -2.0, 1.0)]
        ped = TrackedObject(
            id="ped_test",
            obj_class="pedestrian",
            position=(16.0, -2.0),
            timestamp=1.0,
            history=history,
        )

        pred = self.predictor.predict_object(ped, timesteps=[0.5, 1.5, 3.0])

        self.assertEqual(pred.category, BehaviorCategory.ERRATIC)

        # Danger bubble at t=3.0s should be significantly larger than t=0.5s
        b_early = pred.predictions[0]  # t=0.5s
        b_late = pred.predictions[2]   # t=3.0s

        self.assertGreater(b_late.radius, b_early.radius + 2.0)  # Rapid growth
        self.assertEqual(b_late.major_axis, b_late.radius)  # Isotropic circle

    def test_classifier_heading_variance_escalation(self):
        """Verify classifier bumps swerving auto-rickshaw with high heading variance to ERRATIC."""
        # S-curve swerving trajectory
        history = [
            (8.0, 0.0, 0.0),
            (10.0, 1.5, 0.3),
            (12.0, -0.5, 0.6),
            (14.0, 1.8, 0.9),
        ]
        auto = TrackedObject(
            id="auto_test",
            obj_class="auto_rickshaw",
            position=(14.0, 1.8),
            timestamp=0.9,
            history=history,
        )

        category = self.classifier.classify(auto)
        self.assertEqual(category, BehaviorCategory.ERRATIC)

    def test_json_serialization_roundtrip(self):
        """Verify PredictionFrame JSON export and import produces identical dict structures."""
        generator = MockPerceptionGenerator()
        tracked = generator.generate_frame(t=0.5)
        frame = self.predictor.predict_frame(tracked, frame_timestamp=0.5)

        json_str = frame.to_json()
        loaded_frame = PredictionFrame.from_json(json_str)

        self.assertEqual(loaded_frame.timestamp, frame.timestamp)
        self.assertEqual(len(loaded_frame.objects), len(frame.objects))

        # Dict structures after serialization match 100%
        self.assertEqual(loaded_frame.to_dict(), frame.to_dict())

    def test_empty_history_fallback(self):
        """Verify robust prediction when object history is empty or single point."""
        cow_no_history = TrackedObject(
            id="cow_no_hist",
            obj_class="cow",
            position=(10.0, 2.0),
            timestamp=0.0,
            history=[],
        )

        pred = self.predictor.predict_object(cow_no_history)
        self.assertEqual(pred.category, BehaviorCategory.STATIC)
        self.assertEqual(len(pred.predictions), 6)


if __name__ == "__main__":
    unittest.main()
