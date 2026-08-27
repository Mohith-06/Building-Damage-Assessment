import os
import sys
import numpy as np
import torch
from PIL import Image
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.unet import UNet

DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
CHECKPOINT = r"D:\Building-Damage-Assessment-2\checkpoints\localization_unet_best.pth"
IMG_SIZE = 256
THRESHOLD = 0.5  # standard eval threshold, distinct from the 0.3 inference-time detection threshold

def load_pair(pre_path, target_path):
    img = Image.open(pre_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img, dtype=np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

    mask = Image.open(target_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    mask = (np.array(mask) > 0).astype(np.float32)
    return img, mask

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    images_dir = Path(DATASET_ROOT) / "test" / "images"
    targets_dir = Path(DATASET_ROOT) / "test" / "targets"

    total_tp = total_fp = total_fn = total_tn = 0
    iou_scores, dice_scores = [], []

    pre_files = sorted(images_dir.glob("*_pre_disaster.png"))
    print(f"Evaluating on {len(pre_files)} test images...")

    for i, pre_path in enumerate(pre_files):
        base = pre_path.stem.replace("_pre_disaster", "")
        target_path = targets_dir / f"{base}_pre_disaster_target.png"
        if not target_path.exists():
            continue

        img, gt_mask = load_pair(pre_path, target_path)
        img = img.to(device)

        with torch.no_grad():
            pred = torch.sigmoid(model(img)).squeeze().cpu().numpy()
        pred_mask = (pred > THRESHOLD).astype(np.float32)

        tp = np.sum((pred_mask == 1) & (gt_mask == 1))
        fp = np.sum((pred_mask == 1) & (gt_mask == 0))
        fn = np.sum((pred_mask == 0) & (gt_mask == 1))
        tn = np.sum((pred_mask == 0) & (gt_mask == 0))

        total_tp += tp; total_fp += fp; total_fn += fn; total_tn += tn

        if tp + fp + fn > 0:
            iou_scores.append(tp / (tp + fp + fn))
            dice_scores.append(2 * tp / (2 * tp + fp + fn))

        if (i + 1) % 100 == 0:
            print(f"  processed {i+1}/{len(pre_files)}")

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    print("\n=== Localization Test-Split Results (933 images) ===")
    print(f"Mean IoU  : {np.mean(iou_scores):.4f}")
    print(f"Mean Dice : {np.mean(dice_scores):.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")

if __name__ == "__main__":
    main()