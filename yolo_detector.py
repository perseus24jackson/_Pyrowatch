"""
PyroWatch – YOLOv8 Fire Detection Module
=========================================
Detects fire/smoke regions in satellite imagery patches using YOLOv8.

Usage:
    python yolo_detector.py --image patch.jpg
    python yolo_detector.py --train  --data dataset.yaml
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# ── Training (requires: pip install ultralytics) ──────────────────────────────
DATASET_YAML = """
# dataset.yaml  — place in your project root
path: ./data          # dataset root
train: images/train   # relative to 'path'
val:   images/val

nc: 2                 # number of classes
names: ['fire', 'smoke']
"""

TRAIN_COMMANDS = """
# 1. Install dependencies
pip install ultralytics torch torchvision opencv-python

# 2. Download wildfire dataset (Roboflow public)
#    Visit: https://universe.roboflow.com/search?q=wildfire
#    Download in YOLOv8 format → unzip to ./data/

# 3. Train YOLOv8n (nano – fast, good for laptops)
yolo detect train \\
    model=yolov8n.pt \\
    data=dataset.yaml \\
    epochs=50 \\
    imgsz=640 \\
    batch=8 \\
    name=pyrowatch_fire \\
    project=runs/detect

# 4. Best weights saved at:
#    runs/detect/pyrowatch_fire/weights/best.pt

# 5. Validate
yolo detect val \\
    model=runs/detect/pyrowatch_fire/weights/best.pt \\
    data=dataset.yaml

# 6. Predict on new image
yolo detect predict \\
    model=runs/detect/pyrowatch_fire/weights/best.pt \\
    source=satellite_patch.jpg \\
    conf=0.4
"""


class YOLOFireDetector:
    """
    Wraps YOLOv8 for satellite fire/smoke detection.
    Falls back to heuristic pixel analysis when model not available.
    """

    def __init__(self, model_path: str = "yolov8n.pt"):
        self.model = None
        self.model_path = model_path
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                print(f"[YOLO] Loaded: {self.model_path}")
            else:
                print("[YOLO] Model not found – using heuristic fallback")
        except ImportError:
            print("[YOLO] ultralytics not installed – using heuristic fallback")

    def detect(self, image_path: str) -> dict:
        """
        Run fire detection on an image.
        Returns dict with detections list and fire_detected bool.
        """
        if self.model is not None:
            return self._yolo_detect(image_path)
        return self._heuristic_detect(image_path)

    def _yolo_detect(self, image_path: str) -> dict:
        results  = self.model(image_path, conf=0.4, verbose=False)
        result   = results[0]
        boxes    = result.boxes
        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            xyxy   = box.xyxy[0].tolist()
            detections.append({
                "class":      ["fire", "smoke"][cls_id],
                "confidence": round(conf, 3),
                "bbox":       [round(v, 1) for v in xyxy],
            })
        return {
            "fire_detected": any(d["class"] == "fire" for d in detections),
            "smoke_detected": any(d["class"] == "smoke" for d in detections),
            "detections":    detections,
            "method":        "yolov8",
        }

    def _heuristic_detect(self, image_path: str) -> dict:
        """
        Pixel-level heuristic: look for high Red + low Blue ratio
        (fire pixels in MODIS band imagery).
        """
        try:
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                return {"fire_detected": False, "detections": [], "method": "heuristic"}
            r = img[:, :, 2].astype(float)
            g = img[:, :, 1].astype(float)
            b = img[:, :, 0].astype(float)
            # Fire mask: high red, low blue, warmer than green
            fire_mask = (r > 180) & (b < 80) & (r > g * 1.2)
            pct = float(np.mean(fire_mask) * 100)
            return {
                "fire_detected":  pct > 0.5,
                "fire_pixel_pct": round(pct, 2),
                "detections":     [{"class": "fire", "confidence": min(pct / 10, 0.99)}] if pct > 0.5 else [],
                "method":         "heuristic",
            }
        except Exception as e:
            return {"fire_detected": False, "detections": [], "method": "error", "error": str(e)}


def train():
    print("=== PyroWatch YOLOv8 Training Guide ===\n")
    print(DATASET_YAML)
    print(TRAIN_COMMANDS)


def predict(image_path: str):
    detector = YOLOFireDetector("runs/detect/pyrowatch_fire/weights/best.pt")
    result   = detector.detect(image_path)
    print(f"\nImage: {image_path}")
    print(f"Fire detected : {result['fire_detected']}")
    print(f"Detections    : {len(result.get('detections', []))}")
    for d in result.get("detections", []):
        print(f"  - {d['class']} (conf={d['confidence']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyroWatch YOLO Fire Detector")
    parser.add_argument("--train",  action="store_true", help="Show training commands")
    parser.add_argument("--image",  type=str,            help="Path to image to detect fire in")
    args = parser.parse_args()

    if args.train:
        train()
    elif args.image:
        predict(args.image)
    else:
        parser.print_help()
