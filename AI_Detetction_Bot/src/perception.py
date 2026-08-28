import cv2
import numpy as np
import json
from ultralytics import YOLO

# Load image
image_path = "test_images/obstacle.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Could not find obstacle.jpg")
    exit()

# Load YOLO
model = YOLO("yolo26n.pt")

# Detect objects
results = model(image)

# Image dimensions
height, width = image.shape[:2]

# -----------------------------
# Free-space detection
# -----------------------------

roi_start = int(height * 0.45)
roi = image[roi_start:height, :]

hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

lower = np.array([0, 0, 40])
upper = np.array([180, 100, 220])

mask = cv2.inRange(hsv, lower, upper)

kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)

overlay = np.zeros_like(roi)
overlay[:, :] = (0, 255, 0)

green_area = cv2.bitwise_and(
    overlay,
    overlay,
    mask=mask
)

result_roi = cv2.addWeighted(
    roi,
    0.70,
    green_area,
    0.30,
    0
)

output = image.copy()
output[roi_start:height, :] = result_roi

# -----------------------------
# Obstacle detection
# -----------------------------

obstacles = []

for result in results:

    for box in result.boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        confidence = float(box.conf[0])

        center_x = (x1 + x2) / 2

        # Position
        if center_x < width / 3:
            position = "LEFT"

        elif center_x < 2 * width / 3:
            position = "CENTER"

        else:
            position = "RIGHT"

        # Danger estimate
        if y2 > height * 0.75:
            danger = "HIGH"

        elif y2 > height * 0.50:
            danger = "MEDIUM"

        else:
            danger = "LOW"

        # Store obstacle
        obstacles.append({
            "type": object_name,
            "confidence": round(confidence, 2),
            "position": position,
            "danger": danger,
            "bbox": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            }
        })

        # Draw box
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        # Label
        label = f"{object_name} {confidence:.2f} {position}"

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

# -----------------------------
# Save outputs
# -----------------------------

cv2.imwrite(
    "outputs/final_perception.jpg",
    output
)

with open(
    "outputs/perception.json",
    "w"
) as file:
    json.dump(obstacles, file, indent=4)

print("--------------------------------")
print("PERCEPTION COMPLETE")
print("Obstacles detected:", len(obstacles))
print("Image saved: outputs/final_perception.jpg")
print("JSON saved: outputs/perception.json")
print("--------------------------------")