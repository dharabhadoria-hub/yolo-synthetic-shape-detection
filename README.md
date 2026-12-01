# YOLOv8 Shape Detection on a Synthetic Dataset

Generates a synthetic dataset of filled black shapes (triangle, square, hexagon, circle) on white
640×640 images with YOLO-format labels, trains YOLOv8n on it, and runs detection.

| File | Purpose |
|---|---|
| `generate_dataset.py` | Creates `dataset/images|labels/{train,val}` (≈80/20 split, 200 images per shape, seeded) |
| `shapes.yaml` | YOLO dataset config |
| `train.py` | Trains YOLOv8n (100 epochs, batch 16, imgsz 640) |
| `predict.py` | Runs `weights/shapes_yolov8n_best.pt` on an image, folder or webcam |
| `results/` | Training curves, PR curve, confusion matrix, sample predictions |

## Results (YOLOv8n, 100 epochs)
| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.999 | 1.000 | 0.995 | 0.995 |

The task is deliberately easy (clean synthetic shapes), so scores are near-perfect.

## Run
```bash
pip install -r requirements.txt
python generate_dataset.py
python train.py
python predict.py some_image.jpg     # or: python predict.py 0  (webcam)
```

## Changes in this cleanup
- `shapes.yaml` named class 2 **pentagon**, but the generator draws **hexagons** for class 2. It's renamed to hexagon;
  the released weights still carry the old name, so `predict.py` relabels it.
- Absolute `/home/dhara/...` paths replaced with repo-relative ones; dataset generation is now seeded and configurable.
