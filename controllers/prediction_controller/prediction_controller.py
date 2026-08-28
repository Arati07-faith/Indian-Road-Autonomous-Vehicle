"""
prediction_controller.py
------------------------
Webots Controller for Autonomous Vehicle Prediction Module ("The Imagination").

Runs directly inside Webots (as a Supervisor or Vehicle Controller):
1. In each simulation step (step(TIME_STEP)), tracks all dynamic/static obstacle nodes.
2. Updates rolling kinematic history buffer (positions, velocity, heading variance).
3. Classifies actors (STATIC, ERRATIC, LINEAR) and predicts 3.0s Danger Bubbles.
4. Exports live 'prediction_output.json' for Path Planning / MATLAB integration.
5. Updates real-time BEV Radar HUD on Webots Display device.

Can also be executed standalone (`python prediction_controller.py`) for validation.
"""

import os
import sys
import time

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prediction_module import (
    TrajectoryPredictor,
    RuleBasedClassifier,
    WebotsObstacleTracker,
    WebotsRadarDisplay,
)


def run_webots_controller():
    """Main controller execution loop inside Webots."""
    try:
        # Import Webots Python API (available when launched from Webots)
        from controller import Supervisor, Robot, Display, Emitter
    except ImportError:
        print("[PredictionController] 'controller' module not found. Running in standalone simulation mode.")
        run_standalone_mode()
        return

    # Try initializing as Supervisor (for full ground-truth tracking), fallback to Robot
    try:
        robot = Supervisor()
        is_supervisor = True
        print("[PredictionController] Initialized as Webots Supervisor (Ground-Truth World Tracking mode).")
    except Exception:
        robot = Robot()
        is_supervisor = False
        print("[PredictionController] Initialized as standard Webots Robot controller.")

    time_step = int(robot.getBasicTimeStep())
    if time_step <= 0:
        time_step = 32

    # Initialize Prediction Pipeline & Tracker
    tracker = WebotsObstacleTracker(history_duration=1.5)
    classifier = RuleBasedClassifier()
    predictor = TrajectoryPredictor(classifier=classifier)

    # Optional Webots Display device for live BEV Radar HUD
    radar_display = None
    try:
        display_device = robot.getDevice("radar_display")
        if display_device:
            radar_display = WebotsRadarDisplay(display_device=display_device, width=400, height=400)
            print("[PredictionController] Connected to Webots 'radar_display' device.")
    except Exception:
        pass

    # Optional Webots Emitter device to broadcast predictions to Path Planner
    emitter = None
    try:
        emitter = robot.getDevice("prediction_emitter")
        if emitter:
            print("[PredictionController] Connected to Webots 'prediction_emitter' device.")
    except Exception:
        pass

    # Known obstacle DEF names in the Indian Road simulation world
    KNOWN_OBSTACLE_DEFS = [
        "COW_1", "COW_2",
        "PEDESTRIAN_1", "PEDESTRIAN_2",
        "AUTO_RICKSHAW_1", "AUTO_RICKSHAW_2",
        "CAR_1", "BUS_1", "CYCLIST_1",
        "POTHOLE_1", "BARRIER_1"
    ]

    json_output_path = os.path.join(PROJECT_ROOT, "prediction_output.json")
    last_pred_time = -1.0
    pred_interval = 0.1  # Update predictions every 100ms (10 Hz)

    print(f"[PredictionController] Running prediction loop with step={time_step}ms, output='{json_output_path}'")

    while robot.step(time_step) != -1:
        current_sim_time = robot.getTime()

        # 1. Perception Step: Track Obstacles
        if is_supervisor:
            for def_name in KNOWN_OBSTACLE_DEFS:
                node = robot.getFromDef(def_name)
                if node:
                    pos_3d = node.getPosition()  # [x, y, z]
                    pos_2d = WebotsObstacleTracker.webots_coords_to_bev(pos_3d, coordinate_convention="ENU")
                    obj_id = def_name.lower()
                    tracker.update_object_position(obj_id, pos_2d, current_sim_time)

        # 2. Prediction Step (at 10 Hz)
        if current_sim_time - last_pred_time >= pred_interval:
            last_pred_time = current_sim_time
            tracked_objects = tracker.get_tracked_objects(current_sim_time)

            if tracked_objects:
                prediction_frame = predictor.predict_frame(tracked_objects, frame_timestamp=current_sim_time)

                # Save live JSON contract
                prediction_frame.save_json(json_output_path)

                # Broadcast via Webots Emitter if available
                if emitter:
                    json_str = prediction_frame.to_json()
                    emitter.send(json_str.encode("utf-8"))

                # Update live BEV Display HUD
                if radar_display:
                    radar_display.render_frame(prediction_frame)


def run_standalone_mode():
    """Standalone fallback mode demonstrating Webots tracking & prediction integration."""
    print("=" * 70)
    print("       WEBOTS PREDICTION CONTROLLER — STANDALONE VALIDATION RUN       ")
    print("=" * 70)

    tracker = WebotsObstacleTracker(history_duration=1.5)
    classifier = RuleBasedClassifier()
    predictor = TrajectoryPredictor(classifier=classifier)

    # Simulate 20 simulation timesteps (t=0.0s to 2.0s with dt=0.1s)
    simulated_actors = {
        "COW_1": {"class": "cow", "start": (14.0, 1.8), "vel": (0.0, 0.0)},
        "PEDESTRIAN_1": {"class": "pedestrian", "start": (8.0, -3.5), "vel": (0.2, 0.95)},
        "AUTO_RICKSHAW_1": {"class": "auto_rickshaw", "start": (22.0, -0.5), "vel": (6.0, 0.8)},
        "CAR_1": {"class": "car", "start": (35.0, 1.5), "vel": (10.0, 0.0)},
        "POTHOLE_1": {"class": "pothole", "start": (18.5, 0.0), "vel": (0.0, 0.0)},
    }

    dt = 0.1
    print("\n[1/3] Feeding simulated Webots obstacle node stream into WebotsObstacleTracker...")
    for step in range(21):
        t = round(step * dt, 2)
        for def_name, data in simulated_actors.items():
            x = data["start"][0] + data["vel"][0] * t
            z = data["start"][1] + data["vel"][1] * t  # Webots Z is road depth
            y = 0.0  # Elevation
            pos_2d = WebotsObstacleTracker.webots_coords_to_bev([x, y, z], coordinate_convention="ENU")
            tracker.update_object_position(def_name.lower(), pos_2d, t, obj_class=data["class"])

    print("[2/3] Generating PredictionFrame with dynamic Danger Bubbles...")
    tracked = tracker.get_tracked_objects(current_timestamp=2.0)
    pred_frame = predictor.predict_frame(tracked, frame_timestamp=2.0)

    print(f"\n      Classified & Forecasted {len(pred_frame.objects)} Obstacles at t=2.0s:")
    print("-" * 70)
    print(f"{'Object ID':<18} | {'Class':<14} | {'Category':<9} | {'Speed (m/s)':<11} | {'+3s Danger Radius'}")
    print("-" * 70)
    for obj in pred_frame.objects:
        r_3s = obj.predictions[-1].radius if obj.predictions else 0.0
        print(f"{obj.id:<18} | {obj.obj_class:<14} | {obj.category:<9} | {obj.speed:<11.2f} | {r_3s:<.2f} m")
    print("-" * 70)

    json_path = os.path.join(PROJECT_ROOT, "prediction_output.json")
    print(f"\n[3/3] Saving live JSON output contract -> '{json_path}'")
    pred_frame.save_json(json_path)
    print("=" * 70)
    print(" Standalone Webots Controller validation succeeded!")
    print("=" * 70)


if __name__ == "__main__":
    run_webots_controller()
