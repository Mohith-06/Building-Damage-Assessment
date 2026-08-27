import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.siamese_classifier import SiameseClassifier
from dataset_crops import CropDataset
from torch.utils.data import DataLoader

CROPS_ROOT = r"D:\Building-Damage-Assessment-2\crops"
CHECKPOINT = r"D:\Building-Damage-Assessment-2\checkpoints\siamese_classifier_best.pth"
OUTPUT_DIR = r"D:\Building-Damage-Assessment-2\outputs\evaluation"
CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_dataset = CropDataset([(
        os.path.join(CROPS_ROOT, "test"),
        os.path.join(CROPS_ROOT, "crops_test.csv")
    )])
    loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    model = SiameseClassifier(num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for i, (pre, post, labels) in enumerate(loader):
            pre, post = pre.to(device), post.to(device)
            outputs = model(pre, post)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            if (i + 1) % 100 == 0:
                print(f"  batch {i+1}/{len(loader)}")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("\n=== Classification Report (Full Test Split) ===")
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4)
    print(report)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Damage Classification Confusion Matrix (Test Split)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig7_confusion_matrix.png"), dpi=200)
    plt.close()

    from sklearn.metrics import f1_score
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, per_class_f1, color=["#22c55e", "#eab308", "#f97316", "#ef4444"])
    for b, v in zip(bars, per_class_f1):
        plt.text(b.get_x() + b.get_width()/2, v, f"{v:.3f}", ha="center", va="bottom")
    plt.ylim(0, 1.05)
    plt.ylabel("F1-score")
    plt.title("Class-wise F1-score (Test Split)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig8_classwise_f1.png"), dpi=200)
    plt.close()

    print(f"\nSaved: {OUTPUT_DIR}\\fig7_confusion_matrix.png")
    print(f"Saved: {OUTPUT_DIR}\\fig8_classwise_f1.png")

if __name__ == "__main__":
    main()