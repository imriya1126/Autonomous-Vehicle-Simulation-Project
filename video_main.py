import cv2
import numpy as np
import time
from ultralytics import YOLO
from controller import steering_decision
from lane_utils import (
    region_of_interest,
    average_slope_intercept,
    draw_lane_lines
)

# ==========================
# Load YOLO Model
# ==========================
model = YOLO("models/yolov8n.pt")

# ==========================
# Open Video
# ==========================
cap = cv2.VideoCapture("assets/road.mp4")

if not cap.isOpened():
    print("❌ Could not open video")
    exit()

print("✅ Video opened successfully")

# ==========================
# Window
# ==========================
window_name = "Autonomous Vehicle Simulation"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# ==========================
# Output Video
# ==========================
fps_input = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "output.mp4",
    fourcc,
    fps_input,
    (width, height)
)

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        print("✅ Video Finished")
        break

    # ==========================
    # Lane Detection
    # ==========================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    masked = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        masked,
        2,
        np.pi / 180,
        100,
        np.array([]),
        minLineLength=40,
        maxLineGap=5
    )

    lane_lines = average_slope_intercept(frame, lines)

    lane_frame = draw_lane_lines(frame, lane_lines)

    left = len(lane_lines) >= 1
    right = len(lane_lines) >= 2

    # ==========================
    # Steering
    # ==========================
    steering_decision(left, right)

    if left and right:
        steering_text = "GO STRAIGHT"
    elif left:
        steering_text = "TURN LEFT"
    elif right:
        steering_text = "TURN RIGHT"
    else:
        steering_text = "NO LANE"

    # ==========================
    # YOLO Detection
    # ==========================
    results = model(
        lane_frame,
        imgsz=320,
        conf=0.4,
        verbose=False
    )

    output = results[0].plot()

    # ==========================
    # Vehicle Count + Collision
    # ==========================
    car_count = 0
    collision = False

    for box in results[0].boxes:

        cls = int(box.cls[0])
        name = model.names[cls]

        if name in ["car", "truck", "bus", "motorcycle"]:

            car_count += 1

            x1, y1, x2, y2 = box.xyxy[0]

            width_box = x2 - x1
            height_box = y2 - y1

            area = width_box * height_box

            if area > 45000:
                collision = True

    # ==========================
    # FPS
    # ==========================
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    # ==========================
    # Dashboard
    # ==========================
    cv2.rectangle(
        output,
        (10, 10),
        (430, 180),
        (40, 40, 40),
        -1
    )

    cv2.putText(
        output,
        "AUTONOMOUS VEHICLE SIMULATION",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Steering : {steering_text}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Vehicles : {car_count}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"FPS : {fps:.1f}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # ==========================
    # Collision Warning
    # ==========================
    if collision:

        cv2.rectangle(
            output,
            (340, 20),
            (980, 90),
            (0, 0, 255),
            -1
        )

        cv2.putText(
            output,
            "COLLISION WARNING!",
            (365, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            3
        )

    # ==========================
    # Resize for Display
    # ==========================
    display = cv2.resize(output, (960, 540))

    cv2.imshow(window_name, display)

    # ==========================
    # Save Output
    # ==========================
    out.write(output)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q") or key == ord("Q") or key == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Output video saved as output.mp4")