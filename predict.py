#!/usr/bin/env python3
"""Run the trained shape detector on an image, folder, or webcam (source=0).

Usage: python predict.py path/to/image.jpg     # or: python predict.py 0
"""
import sys
from ultralytics import YOLO

source = sys.argv[1] if len(sys.argv) > 1 else "0"
model = YOLO("weights/shapes_yolov8n_best.pt")
# The released weights were trained with class 2 mislabelled "pentagon" in the yaml;
# the training images for class 2 are hexagons, so relabel it here.
model.model.names[2] = "hexagon"
model.predict(source=int(source) if source.isdigit() else source, show=True, save=True)
