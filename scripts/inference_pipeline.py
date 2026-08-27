import os
import sys
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from gradcam import GradCAM

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.unet import UNet
from models.siamese_classifier import SiameseClassifier

LOCALIZATION_CKPT = r"D:\Building-Damage-Assessment-2\checkpoints\localization_unet_best.pth"
CLASSIFIER_CKPT = r"D:\Building-Damage-Assessment-2\checkpoints\siamese_classifier_best.pth"

LOC_IMG_SIZE = 256
CLS_IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_COLORS = {
    0: (34, 197, 94),    # green
    1: (234, 179, 8),    # yellow
    2: (249, 115, 22),   # orange
    3: (239, 68, 68),    # red
}

MIN_BOX_AREA = 80   # skip tiny noise blobs, in original-image pixel space
PAD = 15


# def load_models(device):
#     unet = UNet(in_channels=3, out_channels=1).to(device)
#     unet.load_state_dict(torch.load(LOCALIZATION_CKPT, map_location=device))
#     unet.eval()

#     classifier = SiameseClassifier(num_classes=4, pretrained=False).to(device)
#     classifier.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=device))
#     classifier.eval()

#     return unet, classifier
def load_models(device):
    unet = UNet(in_channels=3, out_channels=1).to(device)
    unet.load_state_dict(torch.load(LOCALIZATION_CKPT, map_location=device))
    unet.eval()

    classifier = SiameseClassifier(num_classes=4, pretrained=False).to(device)
    classifier.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=device))
    classifier.eval()

    target_layer = classifier.encoder[-2]
    grad_cam = GradCAM(classifier, target_layer)

    return unet, classifier, grad_cam


def run_localization(pre_img_np, unet, device):
    """pre_img_np: HxWx3 uint8 array. Returns binary mask at original resolution."""
    orig_h, orig_w = pre_img_np.shape[:2]

    resized = cv2.resize(pre_img_np, (LOC_IMG_SIZE, LOC_IMG_SIZE))
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = unet(tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()

    mask_small = (pred > 0.3).astype(np.uint8)
    mask_full = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return mask_full


def extract_boxes(mask, orig_w, orig_h):
    """Connected components -> list of (x1, y1, x2, y2) boxes, padded and clamped."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    boxes = []
    for i in range(1, num_labels):  # skip background label 0
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_BOX_AREA:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        x1 = max(0, x - PAD)
        y1 = max(0, y - PAD)
        x2 = min(orig_w, x + w + PAD)
        y2 = min(orig_h, y + h + PAD)
        boxes.append((x1, y1, x2, y2))

    return boxes


def preprocess_crop(img_np, box):
    x1, y1, x2, y2 = box
    crop = img_np[y1:y2, x1:x2]
    crop = cv2.resize(crop, (CLS_IMG_SIZE, CLS_IMG_SIZE))
    arr = crop.astype(np.float32) / 255.0
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - MEAN[c]) / STD[c]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def classify_building(pre_crop_np, post_crop_np, classifier, device):
    pre_tensor = preprocess_crop(pre_crop_np, (0, 0, pre_crop_np.shape[1], pre_crop_np.shape[0])).to(device)
    post_tensor = preprocess_crop(post_crop_np, (0, 0, post_crop_np.shape[1], post_crop_np.shape[0])).to(device)

    with torch.no_grad():
        output = classifier(pre_tensor, post_tensor)
        probs = F.softmax(output, dim=1).squeeze().cpu().numpy()

    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    return class_idx, confidence, probs.tolist()

def generate_gradcam_overlay(pre_crop_np, post_crop_np, grad_cam, class_idx, device, output_path):
    pre_tensor = preprocess_crop(pre_crop_np, (0, 0, pre_crop_np.shape[1], pre_crop_np.shape[0])).to(device)
    post_tensor = preprocess_crop(post_crop_np, (0, 0, post_crop_np.shape[1], post_crop_np.shape[0])).to(device)

    cam, _ = grad_cam.generate(pre_tensor, post_tensor, class_idx=class_idx)

    post_resized = cv2.resize(post_crop_np, (CLS_IMG_SIZE, CLS_IMG_SIZE))
    post_display = post_resized.astype(np.float32) / 255.0

    cam_resized = cv2.resize(cam, (CLS_IMG_SIZE, CLS_IMG_SIZE))
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    overlay = 0.55 * post_display + 0.45 * heatmap
    overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)

    Image.fromarray(overlay).save(output_path)


def draw_results(post_img_np, results):
    img = Image.fromarray(post_img_np)
    draw = ImageDraw.Draw(img)

    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = CLASS_COLORS[r["class_idx"]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f'{r["class_name"]} {int(r["confidence"]*100)}%'
        draw.rectangle([x1, y1 - 16, x1 + len(label) * 7, y1], fill=color)
        draw.text((x1 + 2, y1 - 15), label, fill=(0, 0, 0))

    return img


def run_inference(pre_path, post_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # unet, classifier = load_models(device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet, classifier, grad_cam = load_models(device)
    gradcam_dir = os.path.join(output_dir, "gradcam")
    os.makedirs(gradcam_dir, exist_ok=True)
    
    pre_img = np.array(Image.open(pre_path).convert("RGB"))
    post_img = np.array(Image.open(post_path).convert("RGB"))
    orig_h, orig_w = pre_img.shape[:2]

    mask = run_localization(pre_img, unet, device)
    boxes = extract_boxes(mask, orig_w, orig_h)
    print(f"Detected {len(boxes)} buildings")

    results = []
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        pre_crop = pre_img[y1:y2, x1:x2]
        post_crop = post_img[y1:y2, x1:x2]

        class_idx, confidence, probs = classify_building(pre_crop, post_crop, classifier, device)

        gradcam_filename = f"building_{idx+1}_gradcam.png"
        gradcam_path = os.path.join(gradcam_dir, gradcam_filename)
        generate_gradcam_overlay(pre_crop, post_crop, grad_cam, class_idx, device, gradcam_path)

       
        results.append({
            "building_id": idx + 1,
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "class_idx": class_idx,
            "class_name": CLASS_NAMES[class_idx],
            "confidence": round(confidence, 4),
            "probs": [round(p, 4) for p in probs],
            "gradcam_path": os.path.join("gradcam", gradcam_filename),
        })

    annotated = draw_results(post_img, results)
    annotated_path = os.path.join(output_dir, "annotated_result.png")
    annotated.save(annotated_path)

    counts = {name: 0 for name in CLASS_NAMES}
    for r in results:
        counts[r["class_name"]] += 1

    summary = {
        "total_buildings": len(results),
        "counts": counts,
        "buildings": results,
    }

    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved annotated image: {annotated_path}")
    print(f"Saved results JSON: {json_path}")
    print(f"Summary: {counts}")

    return summary


if __name__ == "__main__":
    PRE_PATH = r"D:\Building-Damage-Assessment-2\dataset\test\images\guatemala-volcano_00000009_pre_disaster.png"
    POST_PATH = r"D:\Building-Damage-Assessment-2\dataset\test\images\guatemala-volcano_00000009_post_disaster.png"
    OUTPUT_DIR = r"D:\Building-Damage-Assessment-2\outputs\inference_test"

    run_inference(PRE_PATH, POST_PATH, OUTPUT_DIR)