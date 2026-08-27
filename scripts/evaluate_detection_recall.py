import os
import sys
import json
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from shapely import wkt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from inference_pipeline import load_models, run_localization, extract_boxes

DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
IOU_MATCH_THRESHOLD = 0.3

def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-8)

def get_gt_boxes(label_path):
    with open(label_path) as f:
        data = json.load(f)
    boxes = []
    for feat in data["features"]["xy"]:
        poly = wkt.loads(feat["wkt"])
        minx, miny, maxx, maxy = poly.bounds
        boxes.append((minx, miny, maxx, maxy))
    return boxes

def match_boxes(pred_boxes, gt_boxes, threshold):
    matched_gt = set()
    tp = 0
    for pb in pred_boxes:
        best_iou, best_idx = 0, -1
        for idx, gb in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = box_iou(pb, gb)
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        if best_iou >= threshold:
            matched_gt.add(best_idx)
            tp += 1
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet, classifier, grad_cam = load_models(device)

    images_dir = Path(DATASET_ROOT) / "test" / "images"
    labels_dir = Path(DATASET_ROOT) / "test" / "labels"

    total_tp = total_fp = total_fn = 0
    pre_files = sorted(images_dir.glob("*_pre_disaster.png"))
    print(f"Evaluating detection on {len(pre_files)} test scenes...")

    for i, pre_path in enumerate(pre_files):
        base = pre_path.stem.replace("_pre_disaster", "")
        label_path = labels_dir / f"{base}_pre_disaster.json"
        if not label_path.exists():
            continue

        gt_boxes = get_gt_boxes(label_path)
        if not gt_boxes:
            continue

        pre_img = np.array(Image.open(pre_path).convert("RGB"))
        h, w = pre_img.shape[:2]
        mask = run_localization(pre_img, unet, device)
        pred_boxes = extract_boxes(mask, w, h)

        tp, fp, fn = match_boxes(pred_boxes, gt_boxes, IOU_MATCH_THRESHOLD)
        total_tp += tp; total_fp += fp; total_fn += fn

        if (i + 1) % 50 == 0:
            print(f"  processed {i+1}/{len(pre_files)}  "
                  f"(running recall so far: {total_tp/(total_tp+total_fn+1e-8):.3f})")

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    print("\n=== Full Test-Split Detection Results ===")
    print(f"Total GT buildings   : {total_tp + total_fn}")
    print(f"Total detected (TP)  : {total_tp}")
    print(f"Precision            : {precision:.4f}")
    print(f"Recall               : {recall:.4f}")
    print(f"F1                   : {f1:.4f}")

if __name__ == "__main__":
    main()