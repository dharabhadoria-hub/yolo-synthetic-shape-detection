#!/usr/bin/env python3
"""Train YOLOv8n on the synthetic shape dataset (settings used for results/)."""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()

model = YOLO("yolov8n.pt")  # downloaded automatically on first run
model.train(data="shapes.yaml", epochs=args.epochs, imgsz=640, batch=args.batch)
