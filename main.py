import cv2
import numpy as np
from ultralytics import YOLO
from controller import steering_decision

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("models/yolov8n.pt")

# -----------------------------
# Load Road Image
# -----------------------------
image = cv2.imread("assets/road.jpg")

if image is None:
    print("❌ Image not found")
    exit()

print("✅ Image loaded")

# -----------------------------
# Lane Detection
# -----------------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

height, width = edges.shape
mask = np.zeros_like(edges)

polygon = np.array([[
    (0, height),
    (width, height),
    (width // 2, int(height * 0.5))
]], np.int32)

cv2.fillPoly(mask, polygon, 255)
masked = cv2.bitwise_and(edges, mask)

lines = cv2.HoughLinesP(
    masked,
    1,
    np.pi / 180,
    50,
    minLineLength=100,
    maxLineGap=50
)

line_image = image.copy()

left_lines = []
right_lines = []

if lines is not None:

    print(f"Lines detected: {len(lines)}")

    for line in lines:

        x1, y1, x2, y2 = line.reshape(4)

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.5:
            continue

        if slope < 0:
            left_lines.append((x1, y1, x2, y2))
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 3)

        else:
            right_lines.append((x1, y1, x2, y2))
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

# -----------------------------
# Steering Decision
# -----------------------------
left_detected = len(left_lines) > 0
right_detected = len(right_lines) > 0

steering_decision(left_detected, right_detected)

# -----------------------------
# YOLO Object Detection
# -----------------------------
results = model(image)

annotated = results[0].plot()

# -----------------------------
# Merge Lane + YOLO
# -----------------------------
final_output = cv2.addWeighted(line_image, 0.7, annotated, 0.8, 0)

# -----------------------------
# Show Output
# -----------------------------
cv2.imshow("Autonomous Vehicle Simulation", final_output)

cv2.waitKey(0)
cv2.destroyAllWindows()