import os
import json
import csv
from pathlib import Path
from PIL import Image
from shapely import wkt

CROP_SIZE = 128
PAD = 15

DAMAGE_MAP = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
    "un-classified": -1
}

def get_buildings(label_path):
    with open(label_path, "r") as f:
        data = json.load(f)
    buildings = []
    for feat in data["features"]["xy"]:
        subtype = feat["properties"].get("subtype", "no-damage")
        if subtype not in DAMAGE_MAP or DAMAGE_MAP[subtype] == -1:
            continue
        poly = wkt.loads(feat["wkt"])
        minx, miny, maxx, maxy = poly.bounds
        buildings.append({
            "bbox": (minx, miny, maxx, maxy),
            "label": DAMAGE_MAP[subtype]
        })
    return buildings

def crop_building(img, bbox, img_size=1024):
    minx, miny, maxx, maxy = bbox
    minx = max(0, minx - PAD)
    miny = max(0, miny - PAD)
    maxx = min(img_size, maxx + PAD)
    maxy = min(img_size, maxy + PAD)
    crop = img.crop((minx, miny, maxx, maxy))
    return crop.resize((CROP_SIZE, CROP_SIZE))

def process_split(dataset_root, split, out_root):
    images_dir = Path(dataset_root) / split / "images"
    labels_dir = Path(dataset_root) / split / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        print(f"SKIP {split}: images/labels folder not found at {images_dir}")
        return

    out_pre = Path(out_root) / split / "pre"
    out_post = Path(out_root) / split / "post"
    out_pre.mkdir(parents=True, exist_ok=True)
    out_post.mkdir(parents=True, exist_ok=True)

    rows = []
    post_labels = sorted(labels_dir.glob("*_post_disaster.json"))
    crop_id = 0

    print(f"{split}: found {len(post_labels)} post-disaster label files")

    for label_path in post_labels:
        base_name = label_path.stem.replace("_post_disaster", "")
        pre_img_path = images_dir / f"{base_name}_pre_disaster.png"
        post_img_path = images_dir / f"{base_name}_post_disaster.png"

        if not pre_img_path.exists() or not post_img_path.exists():
            continue

        buildings = get_buildings(label_path)
        if not buildings:
            continue

        pre_img = Image.open(pre_img_path).convert("RGB")
        post_img = Image.open(post_img_path).convert("RGB")

        for b in buildings:
            pre_crop = crop_building(pre_img, b["bbox"])
            post_crop = crop_building(post_img, b["bbox"])

            pre_name = f"{crop_id:07d}_pre.png"
            post_name = f"{crop_id:07d}_post.png"
            pre_crop.save(out_pre / pre_name)
            post_crop.save(out_post / post_name)

            rows.append([crop_id, pre_name, post_name, b["label"]])
            crop_id += 1

    csv_path = Path(out_root) / f"crops_{split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "pre_file", "post_file", "label"])
        writer.writerows(rows)

    print(f"{split}: DONE -> {crop_id} crops written to {csv_path}")

if __name__ == "__main__":
    DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
    OUT_ROOT = r"D:\Building-Damage-Assessment-2\crops"

    process_split(DATASET_ROOT, "train", OUT_ROOT)
    process_split(DATASET_ROOT, "test", OUT_ROOT)
    process_split(DATASET_ROOT, "tier3", OUT_ROOT)