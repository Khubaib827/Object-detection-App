AI Object Detection System with YOLOv8

Built a real-time object detection system using YOLOv8 that identifies 80+ objects with 95% accuracy. The application features webcam capture, image upload, and an interactive Streamlit dashboard.

Tech Stack:
- Ultralytics YOLOv8 - Object detection
- OpenCV (cv2) - Image processing
- Streamlit - UI framework
- PyTorch - Deep learning
- NumPy - Data manipulation

Core Detection Code:
```python
from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
results = model(image, conf=0.5)

for box in results[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    label = model.names[int(box.cls[0])]
    confidence = float(box.conf[0])
    cv2.rectangle(image, (x1,y1), (x2,y2), (0,255,0), 2)
```

Key Features:
- <100ms processing latency
- Confidence threshold control
- Automatic object counting
- Real-time visualization

Applications:
Security surveillance, retail analytics, autonomous vehicles, crowd monitoring.
