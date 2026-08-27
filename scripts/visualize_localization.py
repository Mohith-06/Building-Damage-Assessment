import os
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.unet import UNet

DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
CHECKPOINT_PATH = r"D:\Building-Damage-Assessment-2\checkpoints\localization_unet_best.pth"
OUTPUT_DIR = r"D:\Building-Damage-Assessment-2\outputs\localization_preview"
IMG_SIZE = 256
NUM_SAMPLES = 6

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(in_channels=3, out_channels=1).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval()

images_dir = os.path.join(DATASET_ROOT, "test", "images")
targets_dir = os.path.join(DATASET_ROOT, "test", "targets")

pre_files = sorted([f for f in os.listdir(images_dir) if f.endswith("_pre_disaster.png")])[:NUM_SAMPLES]

for fname in pre_files:
    base = fname.replace("_pre_disaster.png", "")
    img_path = os.path.join(images_dir, fname)
    target_path = os.path.join(targets_dir, f"{base}_pre_disaster_target.png")

    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        pred_mask = (pred > 0.5).astype(np.float32)

    gt = None
    if os.path.exists(target_path):
        gt = Image.open(target_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        gt = (np.array(gt) > 0).astype(np.float32)

    fig, axes = plt.subplots(1, 3 if gt is not None else 2, figsize=(15, 5))
    axes[0].imshow(img_np)
    axes[0].set_title("Input (pre-disaster)")
    axes[0].axis("off")

    axes[1].imshow(pred_mask, cmap="gray")
    axes[1].set_title("Predicted buildings")
    axes[1].axis("off")

    if gt is not None:
        axes[2].imshow(gt, cmap="gray")
        axes[2].set_title("Ground truth")
        axes[2].axis("off")

    out_path = os.path.join(OUTPUT_DIR, f"{base}_preview.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"Saved: {out_path}")

print("Done. Open the images in outputs/localization_preview/")