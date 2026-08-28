import cv2
import json

# Load image
image = cv2.imread("test_images/obstacle.jpg")

if image is None:
    print("Could not find obstacle.jpg")
    exit()

# Load perception data
with open("outputs/perception.json", "r") as file:
    obstacles = json.load(file)

height, width = image.shape[:2]

# --------------------------------
# Calculate adaptive safety scores
# --------------------------------

left_score = 100
center_score = 100
right_score = 100

for obstacle in obstacles:

    position = obstacle["position"]
    danger = obstacle["danger"]

    if danger == "HIGH":
        penalty = 40
    elif danger == "MEDIUM":
        penalty = 25
    else:
        penalty = 10

    if position == "LEFT":
        left_score -= penalty

    elif position == "CENTER":
        center_score -= penalty

    elif position == "RIGHT":
        right_score -= penalty

left_score = max(0, left_score)
center_score = max(0, center_score)
right_score = max(0, right_score)

# --------------------------------
# Select safest direction
# --------------------------------

scores = {
    "LEFT": left_score,
    "CENTER": center_score,
    "RIGHT": right_score
}

# If there are no obstacles, continue forward
if len(obstacles) == 0:
    recommendation = "FORWARD"

else:
    best_direction = max(scores, key=scores.get)

    if max(scores.values()) < 30:
        recommendation = "SLOW / STOP"
    else:
        recommendation = best_direction

# --------------------------------
# Draw obstacles
# --------------------------------

for obstacle in obstacles:

    x1 = obstacle["bbox"]["x1"]
    y1 = obstacle["bbox"]["y1"]
    x2 = obstacle["bbox"]["x2"]
    y2 = obstacle["bbox"]["y2"]

    object_name = obstacle["type"]
    confidence = obstacle["confidence"]
    danger = obstacle["danger"]

    # Red bounding box
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    label = f"{object_name} {confidence:.2f} {danger}"

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2
    )

# --------------------------------
# Draw direction arrow
# --------------------------------

start_x = width // 2
start_y = height - 20

if recommendation == "LEFT":

    end_x = width // 4
    color = (255, 0, 0)

elif recommendation == "RIGHT":

    end_x = 3 * width // 4
    color = (0, 255, 0)

elif recommendation == "CENTER":

    end_x = width // 2
    color = (0, 255, 0)

else:

    end_x = width // 2
    color = (0, 0, 255)

end_y = height // 2

cv2.arrowedLine(
    image,
    (start_x, start_y),
    (end_x, end_y),
    color,
    5,
    tipLength=0.15
)

# --------------------------------
# Display safety scores
# --------------------------------

cv2.putText(
    image,
    f"LEFT: {left_score}",
    (20, height - 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (255, 0, 0),
    2
)

cv2.putText(
    image,
    f"CENTER: {center_score}",
    (20, height - 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"RIGHT: {right_score}",
    (20, height - 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 255, 0),
    2
)

# --------------------------------
# Recommendation
# --------------------------------

text = "RECOMMENDATION: " + recommendation

cv2.putText(
    image,
    text,
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    color,
    3
)

# --------------------------------
# Save
# --------------------------------

cv2.imwrite(
    "outputs/planner_result.jpg",
    image
)

print("--------------------------------")
print("VISUAL ADAPTIVE PLANNER")
print("--------------------------------")
print("LEFT safety score:", left_score)
print("CENTER safety score:", center_score)
print("RIGHT safety score:", right_score)
print("Recommended direction:", recommendation)
print("--------------------------------")
print("Saved: outputs/planner_result.jpg")