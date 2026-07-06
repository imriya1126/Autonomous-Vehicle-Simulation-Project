from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Load image
image = cv2.imread("assets/road.jpg")

# Run detection
results = model(image)

# Display detected objects
annotated = results[0].plot()

cv2.imshow("Object Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()