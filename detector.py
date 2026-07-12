import cv2
import numpy as np
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self):
        try:
            self.model = YOLO('yolov8n.pt')
        except:
            self.model = YOLO('yolov8n.pt')
        self.confidence = 0.5
    
    def detect(self, image):
        results = self.model(image, conf=self.confidence, verbose=False)
        detections = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'label': self.model.names[cls]
                    })
        counts = {}
        for d in detections:
            counts[d['label']] = counts.get(d['label'], 0) + 1
        return {'detections': detections, 'counts': counts, 'total': len(detections)}
    
    def draw_detections(self, image, detections):
        img = image.copy()
        for d in detections:
            x1, y1, x2, y2 = d['bbox']
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{d['label']} {d['confidence']:.2f}", 
                       (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return img
