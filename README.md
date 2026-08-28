# Autonomous Vehicle Prediction Module ("The Imagination")

> **MathWorks Hackathon Problem Statement 26037**: Adaptive Path Planning and Collision Avoidance for Autonomous Vehicles on Unstructured Indian Roads.

---

## Overview

The **Prediction Module ("The Imagination")** acts as the core forecasting engine of the autonomous driving pipeline. Unstructured Indian road environments feature highly heterogeneous traffic without strict lane discipline — including cows, pedestrians, auto-rickshaws, cyclists, cars, buses, and potholes. 

This standalone module receives object tracks from **Perception**, classifies actor behaviors, and forecasts spatial uncertainty regions (**"Danger Bubbles"**) out to 3.0 seconds at 0.5s timesteps.

```
┌─────────────────┐      ┌─────────────────────────────┐      ┌─────────────────────────┐
│   PERCEPTION    │ ──── │   PREDICTION (THIS MODULE)  │ ──── │      PATH PLANNING      │
│ (IDD Trackers)  │      │ Behavior + Danger Bubbles   │      │   (Dynamic Corridor)    │
└─────────────────┘      └─────────────────────────────┘      └─────────────────────────┘
                                      │
                                      ▼
                         ┌───────────────────────────┐
                         │   MATLAB ROADRUNNER SIM   │
                         │   (JSON File Integration) │
                         └───────────────────────────┘
```

---

## Features & Behavior Categories

1. **`STATIC` Objects** (Cows, parked carts, potholes, barriers)
   - **Motion Model**: Center position remains fixed at $(x_0, y_0)$.
   - **Danger Bubble**: Isotropic circular region growing very slowly ($r_t = r_0 + \sigma_{static} \cdot t$) to allow a minimal tracking noise margin.

2. **`LINEAR` Dynamic Actors** (Cars, buses, trucks, high-speed vehicles)
   - **Motion Model**: Constant velocity extrapolation along current heading vector ($\mathbf{p}_t = \mathbf{p}_0 + \mathbf{v}_0 \cdot t$).
   - **Danger Bubble**: Oriented ellipse aligned with vehicle heading ($\theta$). Semi-major axis elongates longitudinally with speed and time; semi-minor axis expands laterally.

3. **`ERRATIC` Actors** (Pedestrians, cyclists, swerving auto-rickshaws)
   - **Motion Model**: Mean forward velocity continuation with high directional variance.
   - **Danger Bubble**: Rapidly expanding isotropic circular bubble ($r_t = r_0 + v_0 \cdot t \cdot 0.25 + \sigma_{erratic} \cdot t$) representing multi-directional intent uncertainty.

4. **Motion History Kinematic Refinement**:
   - Computes speed and circular heading variance across past trackpoints.
   - Automatically reclassifies low-speed actors ($< 0.15\text{ m/s}$) as `STATIC`.
   - Automatically escalates actors with high heading variance (e.g. swerving auto-rickshaws) to `ERRATIC`.

---

## Input Contract (from Perception)

The module accepts frames of `TrackedObject` instances:

```python
from prediction_module import TrackedObject

tracked_obj = TrackedObject(
    id="auto_01",
    obj_class="auto_rickshaw",     # "cow", "pedestrian", "cyclist", "car", "bus", "pothole", "cart", etc.
    position=(12.5, -1.2),         # (x, y) meters in bird's-eye view / world frame
    timestamp=0.5,                 # seconds
    history=[                      # Past positions (x, y, t) over last 1-2 seconds
        (10.0, -0.2, 0.1),
        (11.2, -0.6, 0.3),
    ]
)
```

---

## Output Contract (for Path Planning & MATLAB Integration)

The module outputs a `PredictionFrame` containing `ObjectPrediction` and `DangerBubble` objects:

```python
from prediction_module import TrajectoryPredictor

predictor = TrajectoryPredictor()
frame = predictor.predict_frame(tracked_objects, frame_timestamp=0.5)

# Export to JSON file for MATLAB or Path Planner
frame.save_json("prediction_output.json")
```

### JSON Structure

```json
{
  "timestamp": 0.5,
  "objects": [
    {
      "id": "car_01",
      "obj_class": "car",
      "category": "LINEAR",
      "speed": 8.0,
      "heading": 0.0,
      "predictions": [
        {
          "t": 0.5,
          "x": 6.0,
          "y": 0.0,
          "radius": 2.975,
          "major_axis": 2.975,
          "minor_axis": 1.075,
          "heading": 0.0
        },
        ...
        {
          "t": 3.0,
          "x": 26.0,
          "y": 0.0,
          "radius": 6.65,
          "major_axis": 6.65,
          "minor_axis": 1.45,
          "heading": 0.0
        }
      ]
    }
  ]
}
```

---

## Simulation Output Format

The module outputs predictions in JSON format that can be easily loaded by various simulation environments and analysis tools:

```json
{
  "timestamp": 0.5,
  "objects": [
    {
      "id": "car_01",
      "obj_class": "car",
      "category": "LINEAR",
      "speed": 8.0,
      "heading": 0.0,
      "predictions": [
        {
          "t": 0.5,
          "x": 6.0,
          "y": 0.0,
          "radius": 2.975,
          "major_axis": 2.975,
          "minor_axis": 1.075,
          "heading": 0.0
        },
        ...
        {
          "t": 3.0,
          "x": 26.0,
          "y": 0.0,
          "radius": 6.65,
          "major_axis": 6.65,
          "minor_axis": 1.45,
          "heading": 0.0
        }
      ]
    }
  ]
}
```

---

## Quickstart & Demo

### 1. Run End-to-End Demo
Executes synthetic perception, runs prediction pipeline, prints log table, exports JSON, and renders static PNG + animated GIF:

```bash
python demo.py
```

Generated deliverables:
- `prediction_output.json`: MATLAB-readable JSON output
- `prediction_frame.png`: Static BEV plot of danger bubbles
- `prediction_demo.gif`: Animated 3-second simulation sequence for hackathon presentation

### 2. Run Automated Unit Tests

```bash
pytest
```

---

## Webots Simulation Integration

The Prediction Module directly integrates into **Webots** to forecast dynamic trajectories and Danger Bubbles for all obstacles present in the simulation world.

### 1. Webots World & Controller Setup
- **World File**: `worlds/indian_road_demo.wbt` contains an unstructured Indian road with Cow, Pedestrian, Auto-Rickshaw, Car, and Pothole.
- **Supervisor / Vehicle Controller**: `controllers/prediction_controller/prediction_controller.py` tracks obstacle nodes, maintains rolling history, runs prediction every $100\text{ms}$, updates `prediction_output.json`, and updates the in-simulation radar HUD (`WebotsRadarDisplay`).

### 2. How to Run in Webots
1. Open Webots.
2. Select **File -> Open World...** and choose [`worlds/indian_road_demo.wbt`](file:///c:/Users/Krishna/Desktop/SIH%20Project/worlds/indian_road_demo.wbt).
3. Press **Play / Run (Real-Time)** in the Webots toolbar.
4. The `prediction_controller` will automatically track all obstacles and output live predictions to `prediction_output.json`.

### 3. Standalone Controller Validation (Without Webots GUI)
You can also run the Webots controller script directly from the terminal:
```bash
py controllers/prediction_controller/prediction_controller.py
```

---

## Directory Structure

```
prediction_module/
├── __init__.py          # Package interface exports
├── models.py            # Data structures (TrackedObject, DangerBubble, PredictionFrame)
├── classifier.py        # Behavior Classifier (STATIC, ERRATIC, LINEAR)
├── predictor.py         # Physics & spatial uncertainty forecaster
├── mock_perception.py   # Synthetic Indian road scenario generator
├── webots_perception.py # Webots obstacle tracker & ENU/FLU coordinate adapter
├── webots_display.py    # Webots Display device 2D radar HUD renderer
└── visualize.py         # Matplotlib BEV plotter & animated GIF generator

controllers/
└── prediction_controller/
    └── prediction_controller.py # Webots Robot/Supervisor controller

worlds/
└── indian_road_demo.wbt         # Webots Indian road simulation world

demo.py                  # Standalone execution demo
tests/
├── test_predictor.py    # Predictor unit tests
└── test_webots_perception.py # Webots perception & tracker unit tests
README.md                # Integration document
```

---

## ML Classifier Extension

To replace the `RuleBasedClassifier` with a trained ML classifier (e.g., XGBoost, Random Forest, or PyTorch sequence classifier):

1. Inherit from `BaseClassifier` in `prediction_module/classifier.py`.
2. Implement `classify(tracked_obj)` and `compute_kinematics(tracked_obj)`.
3. Pass your ML classifier instance to `TrajectoryPredictor(classifier=my_ml_classifier)`.
