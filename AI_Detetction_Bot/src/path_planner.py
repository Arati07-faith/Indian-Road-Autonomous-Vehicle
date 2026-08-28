import json

# Load perception data
with open("outputs/perception.json", "r") as file:
    obstacles = json.load(file)

# Starting score for each direction
left_score = 100
center_score = 100
right_score = 100

# Reduce score when obstacles are present
for obstacle in obstacles:

    position = obstacle["position"]
    danger = obstacle["danger"]

    # More dangerous obstacle = bigger penalty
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

# Don't allow scores below zero
left_score = max(0, left_score)
center_score = max(0, center_score)
right_score = max(0, right_score)

# Find safest direction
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

    # If every direction is very unsafe
    if max(scores.values()) < 30:
        recommendation = "SLOW / STOP"
    else:
        recommendation = best_direction

# Display result
print("--------------------------------")
print("ADAPTIVE PATH PLANNER")
print("--------------------------------")

print("LEFT safety score:", left_score)
print("CENTER safety score:", center_score)
print("RIGHT safety score:", right_score)

print("--------------------------------")
print("Recommended direction:", recommendation)
print("--------------------------------")