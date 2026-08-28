from ultralytics import YOLO

# Load the AI model
model = YOLO("yolo26n.pt")

# Look at the obstacle image
results = model("test_images/obstacle.jpg")

# Count obstacles in each part of the image
left_obstacles = 0
center_obstacles = 0
right_obstacles = 0

# Print information about every detected object
for result in results:

    for box in result.boxes:

        # Object name
        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        # Confidence
        confidence = float(box.conf[0])

        # Bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Get image height
        image_height = result.orig_shape[0]

        # Find the center of the obstacle
        center_x = (x1 + x2) / 2

        # Get the actual image width
        image_width = result.orig_shape[1]

        # Divide the image into 3 equal sections
        left_limit = image_width / 3
        right_limit = 2 * image_width / 3

        # Decide whether it is left, center, or right
        if center_x < left_limit:
            position = "LEFT"
            left_obstacles += 1

        elif center_x < right_limit:
            position = "CENTER"
            center_obstacles += 1

        else:
            position = "RIGHT"
            right_obstacles += 1
            # Estimate how close the obstacle is
            image_height = result.orig_shape[0]

        if y2 > image_height * 0.75:
            danger = "HIGH"
        elif y2 > image_height * 0.50:
            danger = "MEDIUM"
        else:
            danger = "LOW"

        # Print the information
        print("--------------------------------")
        print("Object:", object_name)
        print("Confidence:", round(confidence, 2))
        print("Position:", position)
        print("Danger:", danger)
        print("Location:")
        print("  x1 =", round(x1))
        print("  y1 =", round(y1))
        print("  x2 =", round(x2))
        print("  y2 =", round(y2))

# Save the image with boxes
for result in results:
    result.save(filename="outputs/obstacle_result.jpg")

print("--------------------------------")
print("LEFT obstacles:", left_obstacles)
print("CENTER obstacles:", center_obstacles)
print("RIGHT obstacles:", right_obstacles)
# Simple direction recommendation
if center_obstacles == 0:
    recommendation = "FORWARD"

elif left_obstacles < right_obstacles:
    recommendation = "LEFT"

elif right_obstacles < left_obstacles:
    recommendation = "RIGHT"

else:
    recommendation = "SLOW / STOP"

print("Recommended direction:", recommendation)
print("Done!")