"""
test_webots_perception.py
-------------------------
Unit tests for WebotsObstacleTracker and Webots Display adapter.
"""

import pytest
from prediction_module.webots_perception import WebotsObstacleTracker
from prediction_module.classifier import RuleBasedClassifier, BehaviorCategory
from prediction_module.predictor import TrajectoryPredictor
from prediction_module.webots_display import WebotsRadarDisplay


def test_infer_class_from_name():
    tracker = WebotsObstacleTracker()
    assert tracker.infer_class_from_name("COW_1") == "cow"
    assert tracker.infer_class_from_name("Pedestrian_cross") == "pedestrian"
    assert tracker.infer_class_from_name("AUTO_RICKSHAW_02") == "auto_rickshaw"
    assert tracker.infer_class_from_name("Car_Sedan") == "car"
    assert tracker.infer_class_from_name("Pothole_large") == "pothole"
    assert tracker.infer_class_from_name("unknown_box") == "obstacle"


def test_coordinate_conversion():
    # In ENU: X is horizontal, Z is longitudinal (depth), Y is vertical
    pos_3d = [10.5, 1.2, -4.5]
    pos_2d = WebotsObstacleTracker.webots_coords_to_bev(pos_3d, coordinate_convention="ENU")
    assert pos_2d == (10.5, -4.5)

    pos_flu = WebotsObstacleTracker.webots_coords_to_bev(pos_3d, coordinate_convention="FLU")
    assert pos_flu == (10.5, 1.2)


def test_tracker_history_and_prediction():
    tracker = WebotsObstacleTracker(history_duration=1.5)
    classifier = RuleBasedClassifier()
    predictor = TrajectoryPredictor(classifier=classifier)

    # Feed 5 timesteps of linear car motion (v = 10 m/s along +X)
    for i in range(5):
        t = i * 0.2
        pos = (i * 2.0, 0.0)
        tracker.update_object_position("car_1", pos, timestamp=t, obj_class="car")

    tracked_objs = tracker.get_tracked_objects(current_timestamp=0.8)
    assert len(tracked_objs) == 1
    assert tracked_objs[0].id == "car_1"
    assert tracked_objs[0].position == (8.0, 0.0)
    assert len(tracked_objs[0].history) == 4

    # Run prediction
    pred_frame = predictor.predict_frame(tracked_objs, frame_timestamp=0.8)
    assert len(pred_frame.objects) == 1
    car_pred = pred_frame.objects[0]
    assert car_pred.category == BehaviorCategory.LINEAR
    assert pytest.approx(car_pred.speed, abs=0.2) == 10.0
    assert len(car_pred.predictions) == 6


def test_display_helpers():
    display = WebotsRadarDisplay(display_device=None, width=400, height=400)
    sx, sy = display.world_to_screen(0.0, 0.0)
    assert isinstance(sx, int)
    assert isinstance(sy, int)
    r_px = display.meters_to_pixels(5.0)
    assert r_px > 0
