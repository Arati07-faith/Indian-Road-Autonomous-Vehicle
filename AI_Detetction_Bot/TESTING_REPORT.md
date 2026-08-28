# SIH PS-26037 – Perception & Adaptive Path Planning Testing

## Test 1 – Clear Road

Input:
road.jpg

Result:
- Obstacles detected: 0
- LEFT safety score: 100
- CENTER safety score: 100
- RIGHT safety score: 100
- Recommendation: FORWARD

Status: PASS

---

## Test 2 – Road With Obstacles

Input:
obstacle.jpg

Result:
- Obstacles detected: 5
- LEFT safety score: 35
- CENTER safety score: 65
- RIGHT safety score: 90
- Recommendation: RIGHT

Status: PASS

---

## Test 3 – Complete Pipeline

Command:

python main.py

Result:
- Perception executed successfully
- Obstacle information generated
- perception.json generated
- Adaptive path planner executed
- Visual planner executed
- planner_result.jpg generated

Status: PASS

---

## Overall Result

The prototype successfully demonstrates:

1. Object detection using YOLO.
2. Obstacle position classification.
3. Basic danger estimation.
4. Perception data stored in JSON format.
5. Adaptive safety scoring for LEFT, CENTER and RIGHT.
6. Selection of a safer direction.
7. Visual representation of the planned direction.
8. Complete pipeline execution using one command.

Command used:

python main.py