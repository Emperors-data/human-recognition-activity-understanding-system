import cv2
from ultralytics import YOLO
import numpy as np

class HumanDetector:
    def __init__(self, model_name="yolov8n.pt", conf=0.5):
        self.model = YOLO(model_name)      # CPU by default [web:83]
        self.conf = conf
        self.person_class_id = 0           # COCO 'person' [web:83]

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        detections = []
        for x1, y1, x2, y2, c, cls in results.boxes.data.tolist():
            if int(cls) == self.person_class_id:
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": float(c)
                })
        return detections
