import os
import json
from pathlib import Path
import numpy as np
import cv2
from shapely import wkt
from shapely.geometry import mapping

DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
IMG_SIZE = 1024

def build_masks(split):
    labels_dir = Path(DATASET_ROOT) / split / "labels"
    targets_dir = Path(DATASET_ROOT) / split / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    pre_labels = sorted(labels_dir.glob("*_pre_disaster.json"))
    print(f"{split}: found {len(pre_labels)} pre-disaster label files")

    count = 0
    for label_path in pre_labels:
        base = label_path.stem
        out_path = targets_dir / f"{base}_target.png"
        if out_path.exists():
            continue

        with open(label_path, "r") as f:
            data = json.load(f)

        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        for feat in data["features"]["xy"]:
            poly = wkt.loads(feat["wkt"])
            coords = np.array(mapping(poly)["coordinates"][0], dtype=np.int32)
            cv2.fillPoly(mask, [coords], 1)

        cv2.imwrite(str(out_path), mask * 255)
        count += 1

    print(f"{split}: wrote {count} mask files to {targets_dir}")

if __name__ == "__main__":
    build_masks("tier3")