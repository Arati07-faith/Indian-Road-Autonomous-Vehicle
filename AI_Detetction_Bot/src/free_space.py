import cv2
import numpy as np

# Load road image
image = cv2.imread("test_images/road.jpg")

if image is None:
    print("Could not find road.jpg")
    exit()

# Get image dimensions
height, width = image.shape[:2]

# We mainly care about the lower part of the image
# because that is where the road usually appears.
roi = image[int(height * 0.45):height, :]

# Convert to HSV color space
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

# Detect pixels that are likely to belong to the road
lower = np.array([0, 0, 40])
upper = np.array([180, 100, 220])

mask = cv2.inRange(hsv, lower, upper)

# Remove small noise
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Create a green overlay
overlay = np.zeros_like(roi)
overlay[:, :] = (0, 255, 0)

# Put green only where road-like pixels were detected
green_area = cv2.bitwise_and(overlay, overlay, mask=mask)

# Combine original image and green area
result_roi = cv2.addWeighted(roi, 0.65, green_area, 0.35, 0)

# Put the processed ROI back into the original image
result = image.copy()
result[int(height * 0.45):height, :] = result_roi

# Save result
cv2.imwrite("outputs/free_space_result.jpg", result)

print("Free-space detection complete!")
print("Saved: outputs/free_space_result.jpg")