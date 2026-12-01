#!/usr/bin/env python3
import cv2
import numpy as np
import os
import random
import argparse

# ----- Parameters -----
ap = argparse.ArgumentParser(description="Generate a synthetic YOLO dataset of filled black shapes on white.")
ap.add_argument("--out", default="dataset")
ap.add_argument("--per-shape", type=int, default=200, help="images per shape")
ap.add_argument("--seed", type=int, default=0, help="random seed (reproducible dataset)")
args = ap.parse_args()
random.seed(args.seed)

output_dir = args.out
img_size = 640      # width and height
num_images = args.per_shape    # number of images per shape
shapes = ["triangle", "square", "hexagon", "circle"]

# ----- YOLO class IDs -----
class_ids = {"triangle":0, "square":1, "hexagon":2, "circle":3}

# ----- Create folder structure -----
for split in ["train", "val"]:
    for folder in ["images", "labels"]:
        path = os.path.join(output_dir, folder, split)
        os.makedirs(path, exist_ok=True)

# ----- Helper to generate polygon points -----
def regular_polygon(center, radius, vertices):
    pts = []
    for i in range(vertices):
        angle = 2 * np.pi * i / vertices - np.pi/2
        x = int(center[0] + radius * np.cos(angle))
        y = int(center[1] + radius * np.sin(angle))
        pts.append([x, y])
    return np.array(pts, np.int32)

# ----- Generate images -----
for shape in shapes:
    for i in range(num_images):
        # Random background (white)
        img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255

        # Random size and position
        radius = random.randint(50, 150)
        center = (random.randint(radius, img_size-radius), random.randint(radius, img_size-radius))

        # Draw shape
        if shape == "circle":
            cv2.circle(img, center, radius, (0,0,0), -1)
            x1, y1 = center[0]-radius, center[1]-radius
            x2, y2 = center[0]+radius, center[1]+radius
        else:
            vertices = {"triangle":3, "square":4, "hexagon":6}[shape]
            pts = regular_polygon(center, radius, vertices)
            cv2.fillPoly(img, [pts], (0,0,0))
            x1, y1 = pts[:,0].min(), pts[:,1].min()
            x2, y2 = pts[:,0].max(), pts[:,1].max()

        # Randomly assign to train or val
        split = "train" if random.random() < 0.8 else "val"

        # Save image
        img_path = os.path.join(output_dir, "images", split, f"{shape}_{i}.jpg")
        cv2.imwrite(img_path, img)

        # Compute YOLO normalized bbox
        x_center = ((x1+x2)/2)/img_size
        y_center = ((y1+y2)/2)/img_size
        w = (x2-x1)/img_size
        h = (y2-y1)/img_size

        # Save label
        label_path = os.path.join(output_dir, "labels", split, f"{shape}_{i}.txt")
        with open(label_path, "w") as f:
            f.write(f"{class_ids[shape]} {x_center} {y_center} {w} {h}\n")

print("Dataset generation complete!")
