import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.siamese_classifier import SiameseClassifier
from dataset_crops import CropDataset

CROPS_ROOT = r"D:\Building-Damage-Assessment-2\crops"
CHECKPOINT_DIR = r"D:\Building-Damage-Assessment-2\checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Start with train only. To add tier3 later, add its (root, csv) tuple below.
SPLITS = [
    (os.path.join(CROPS_ROOT, "train"), os.path.join(CROPS_ROOT, "crops_train.csv")),
    (os.path.join(CROPS_ROOT, "tier3"), os.path.join(CROPS_ROOT, "crops_tier3.csv")),
]

BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_dataset = CropDataset(SPLITS)
    counts = full_dataset.class_counts()
    print(f"Class counts: {dict(zip(CLASS_NAMES, counts))}")

    # inverse-frequency class weights to handle imbalance
    total = sum(counts)
    weights = [total / (c if c > 0 else 1) for c in counts]
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    weights = weights / weights.sum() * len(CLASS_NAMES)
    print(f"Class weights: {weights.tolist()}")

    val_size = int(0.15 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    model = SiameseClassifier(num_classes=4, pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=weights)

    ckpt_path = os.path.join(CHECKPOINT_DIR, "siamese_classifier_best.pth")
    best_f1 = 0.0

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Resumed weights from: {ckpt_path}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for pre, post, labels in train_loader:
            pre, post, labels = pre.to(device), post.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(pre, post)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * pre.size(0)
        train_loss /= len(train_ds)

        model.eval()
        correct = 0
        per_class_tp = [0, 0, 0, 0]
        per_class_fp = [0, 0, 0, 0]
        per_class_fn = [0, 0, 0, 0]
        with torch.no_grad():
            for pre, post, labels in val_loader:
                pre, post, labels = pre.to(device), post.to(device), labels.to(device)
                outputs = model(pre, post)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                for c in range(4):
                    per_class_tp[c] += ((preds == c) & (labels == c)).sum().item()
                    per_class_fp[c] += ((preds == c) & (labels != c)).sum().item()
                    per_class_fn[c] += ((preds != c) & (labels == c)).sum().item()

        val_acc = correct / len(val_ds)
        f1s = []
        for c in range(4):
            tp, fp, fn = per_class_tp[c], per_class_fp[c], per_class_fn[c]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1s.append(f1)
        macro_f1 = sum(f1s) / len(f1s)

        print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f} - val_acc: {val_acc:.4f} - macro_F1: {macro_f1:.4f}")
        print(f"  per-class F1: {dict(zip(CLASS_NAMES, [round(f,3) for f in f1s]))}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> saved new best checkpoint (macro_F1 {macro_f1:.4f})")

    print(f"Training done. Best macro_F1: {best_f1:.4f}")

if __name__ == "__main__":
    main()