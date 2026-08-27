import os
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.siamese_classifier import SiameseClassifier
from gradcam import GradCAM

CHECKPOINT_PATH = r"D:\Building-Damage-Assessment-2\checkpoints\siamese_classifier_best.pth"
CROPS_ROOT = r"D:\Building-Damage-Assessment-2\crops\train"
OUTPUT_DIR = r"D:\Building-Damage-Assessment-2\outputs\gradcam_preview"
IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_and_preprocess(path, device):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    display_img = arr.copy()  # unnormalized, for visualization
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - MEAN[c]) / STD[c]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor, display_img

def overlay_heatmap(display_img, cam, alpha=0.45):
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE)))
    cam_resized = cam_resized / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]  # drop alpha channel
    overlay = (1 - alpha) * display_img + alpha * heatmap
    return np.clip(overlay, 0, 1)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SiameseClassifier(num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    # Target layer: last conv block of the ResNet encoder (before avgpool)
    target_layer = model.encoder[-2]  # layer4 of resnet18
    grad_cam = GradCAM(model, target_layer)

    # Pick a few crop IDs to test — edit these to any IDs you want to inspect
    sample_ids = ["0004521", "0012893", "0033012"]

    for sid in sample_ids:
        pre_path = os.path.join(CROPS_ROOT, "pre", f"{sid}_pre.png")
        post_path = os.path.join(CROPS_ROOT, "post", f"{sid}_post.png")

        if not os.path.exists(pre_path) or not os.path.exists(post_path):
            print(f"Skipping {sid}, files not found")
            continue

        pre_tensor, pre_display = load_and_preprocess(pre_path, device)
        post_tensor, post_display = load_and_preprocess(post_path, device)

        cam, pred_class = grad_cam.generate(pre_tensor, post_tensor)
        overlay = overlay_heatmap(post_display, cam)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(pre_display)
        axes[0].set_title("Pre-disaster")
        axes[0].axis("off")

        axes[1].imshow(post_display)
        axes[1].set_title("Post-disaster")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(f"Grad-CAM: {CLASS_NAMES[pred_class]}")
        axes[2].axis("off")

        out_path = os.path.join(OUTPUT_DIR, f"{sid}_gradcam.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=100)
        plt.close()
        print(f"Saved: {out_path} (predicted: {CLASS_NAMES[pred_class]})")

if __name__ == "__main__":
    main()
