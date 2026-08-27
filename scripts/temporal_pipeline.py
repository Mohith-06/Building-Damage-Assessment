import os
import sys
import json
import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from inference_pipeline import (
    load_models, run_localization, extract_boxes,
    classify_building, CLASS_NAMES, CLASS_COLORS, MEAN, STD, CLS_IMG_SIZE
)

def run_temporal(pre_path, post_entries, output_dir):
    """
    pre_path: path to the pre-disaster image (baseline for building detection)
    post_entries: list of (day_label, post_image_path) tuples, in chronological order
    output_dir: where to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet, classifier, _ = load_models(device)

    pre_img = np.array(Image.open(pre_path).convert("RGB"))
    orig_h, orig_w = pre_img.shape[:2]

    mask = run_localization(pre_img, unet, device)
    boxes = extract_boxes(mask, orig_w, orig_h)
    print(f"Detected {len(boxes)} buildings from pre-disaster image")

    day_labels = [label for label, _ in post_entries]
    post_images = {label: np.array(Image.open(path).convert("RGB")) for label, path in post_entries}

    buildings_timeline = []

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        pre_crop = pre_img[y1:y2, x1:x2]

        timeline = []
        for label in day_labels:
            post_crop = post_images[label][y1:y2, x1:x2]
            class_idx, confidence, probs = classify_building(pre_crop, post_crop, classifier, device)
            timeline.append({
                "day": label,
                "class_idx": class_idx,
                "class_name": CLASS_NAMES[class_idx],
                "confidence": round(confidence, 4)
            })

        severities = [t["class_idx"] for t in timeline]
        if severities == sorted(severities) and severities[-1] > severities[0]:
            trend = "worsening"
        elif severities == sorted(severities, reverse=True) and severities[-1] < severities[0]:
            trend = "improving"
        elif len(set(severities)) == 1:
            trend = "stable"
        else:
            trend = "fluctuating"

        buildings_timeline.append({
            "building_id": idx + 1,
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "timeline": timeline,
            "trend": trend
        })

    summary_path = os.path.join(output_dir, "temporal_results.json")
    with open(summary_path, "w") as f:
        json.dump({"days": day_labels, "buildings": buildings_timeline}, f, indent=2)
    print(f"Saved: {summary_path}")

    avg_severity_by_day = []
    for label in day_labels:
        scores = [b["timeline"][day_labels.index(label)]["class_idx"] for b in buildings_timeline]
        avg_severity_by_day.append(np.mean(scores) if scores else 0)

    plt.figure(figsize=(8, 5))
    plt.plot(day_labels, avg_severity_by_day, marker="o", linewidth=2)
    plt.ylim(-0.2, 3.2)
    plt.yticks([0, 1, 2, 3], CLASS_NAMES)
    plt.xlabel("Timeline")
    plt.ylabel("Average damage severity")
    plt.title("Damage severity progression across all detected buildings")
    plt.grid(True, alpha=0.3)
    chart_path = os.path.join(output_dir, "severity_trend.png")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=120)
    plt.close()
    print(f"Saved: {chart_path}")

    trend_counts = {}
    for b in buildings_timeline:
        trend_counts[b["trend"]] = trend_counts.get(b["trend"], 0) + 1
    print(f"Trend summary: {trend_counts}")

    return buildings_timeline

if __name__ == "__main__":
    PRE_PATH = r"D:\Building-Damage-Assessment-2\dataset\tier3\images\joplin-tornado_00000067_pre_disaster.png"

    POST_ENTRIES = [
        ("day2", r"D:\Building-Damage-Assessment-2\dataset\tier3\images\joplin-tornado_00000067_pre_disaster.png"),
        ("day5", r"D:\Building-Damage-Assessment-2\dataset\tier3\images\joplin-tornado_00000067_post_disaster.png"),
        ("day10", r"D:\Building-Damage-Assessment-2\dataset\tier3\images\joplin-tornado_00000067_pre_disaster.png")
    ]

    OUTPUT_DIR = r"D:\Building-Damage-Assessment-2\outputs\temporal_test"

    run_temporal(PRE_PATH, POST_ENTRIES, OUTPUT_DIR)