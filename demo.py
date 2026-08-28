"""
demo.py
-------
Standalone End-to-End Execution Script for Prediction Module ("The Imagination").

Runs complete pipeline:
1. Generates synthetic unstructured Indian road scenarios via Mock Perception.
2. Classifies behavior categories (STATIC, ERRATIC, LINEAR) with motion history analysis.
3. Forecasts trajectory danger bubbles out to 3.0 seconds at 0.5s timesteps.
4. Exports predictions to JSON format (`prediction_output.json`).
5. Generates high-quality static plot (`prediction_frame.png`) and animated GIF (`prediction_demo.gif`).
"""

import os
import sys
from prediction_module.mock_perception import MockPerceptionGenerator
from prediction_module.classifier import RuleBasedClassifier
from prediction_module.predictor import TrajectoryPredictor
from prediction_module.visualize import plot_prediction_frame, create_animated_gif
from prediction_module.models import PredictionFrame


def main():
    print("=" * 70)
    print("      AUTONOMOUS VEHICLE PREDICTION MODULE ('THE IMAGINATION')      ")
    print("   MathWorks PS 26037 — Unstructured Indian Road Collision Avoidance ")
    print("=" * 70)
    print()

    # 1. Initialize Pipeline Components
    mock_perception = MockPerceptionGenerator(history_duration=1.5, dt_history=0.2)
    classifier = RuleBasedClassifier()
    predictor = TrajectoryPredictor(classifier=classifier)

    # 2. Run Single Frame Benchmark (t = 0.5s)
    print("[1/4] Running Perception & Prediction for Single Frame (t = 0.5s)...")
    tracked_objects = mock_perception.generate_frame(t=0.5)
    prediction_frame = predictor.predict_frame(tracked_objects, frame_timestamp=0.5)

    print(f"      Processed {len(prediction_frame.objects)} tracked objects:")
    print("-" * 70)
    print(f"{'Object ID':<18} | {'Class':<15} | {'Category':<10} | {'Speed (m/s)':<11} | {'Heading (deg)'}")
    print("-" * 70)

    for pred in prediction_frame.objects:
        heading_deg = pred.heading * (180.0 / 3.14159)
        print(f"{pred.id:<18} | {pred.obj_class:<15} | {pred.category:<10} | {pred.speed:<11.2f} | {heading_deg:<10.1f}")

    print("-" * 70)
    print()

    # 3. Export JSON Contract
    json_path = "prediction_output.json"
    print(f"[2/4] Exporting JSON contract to '{json_path}'...")
    prediction_frame.save_json(json_path)
    
    # Verify JSON loadability
    loaded_frame = PredictionFrame.load_json(json_path)
    print(f"      Verified JSON contract roundtrip! ({len(loaded_frame.objects)} objects verified)")
    print()

    # 4. Generate Static BEV Visualization Image
    png_path = "prediction_frame.png"
    print(f"[3/4] Generating static Bird's-Eye View visualization image '{png_path}'...")
    plot_prediction_frame(
        prediction_frame=prediction_frame,
        tracked_objects=tracked_objects,
        title="Indian Road Perception & Prediction — Danger Bubbles (t = 0.5s)",
        save_path=png_path,
    )
    print(f"      Saved static plot to {os.path.abspath(png_path)}")
    print()

    # 5. Generate Multi-Step Dynamic GIF for Hackathon Pitch
    print("[4/4] Simulating dynamic sequence (t = 0.0s to 3.0s) & rendering GIF...")
    time_sequence = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    animation_data = []

    for t in time_sequence:
        objs = mock_perception.generate_frame(t=t)
        frame = predictor.predict_frame(objs, frame_timestamp=t)
        animation_data.append((frame, objs))

    gif_path = "prediction_demo.gif"
    create_animated_gif(animation_data, gif_path=gif_path, fps=3)
    print(f"      Saved animated pitch GIF to {os.path.abspath(gif_path)}")
    print()

    print("=" * 70)
    print(" DEMO COMPLETED SUCCESSFULLY!")
    print(f" Artifacts generated:")
    print(f"   - JSON Output: {os.path.abspath(json_path)}")
    print(f"   - Static Plot Image:    {os.path.abspath(png_path)}")
    print(f"   - Pitch Animated GIF:   {os.path.abspath(gif_path)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
