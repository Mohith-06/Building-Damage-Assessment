import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.unet import UNet
from dataset_localization import LocalizationDataset

DATASET_ROOT = r"D:\Building-Damage-Assessment-2\dataset"
CHECKPOINT_DIR = r"D:\Building-Damage-Assessment-2\checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 4
EPOCHS = 15
LR = 3e-5

def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()

def iou_score(pred, target, eps=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = ((pred + target) >= 1).float().sum(dim=(1, 2, 3))
    return ((intersection + eps) / (union + eps)).mean().item()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_dataset = LocalizationDataset(DATASET_ROOT, splits=("train","tier3"))
    val_size = int(0.15 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # model = UNet(in_channels=3, out_channels=1).to(device)
    # optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # bce = nn.BCEWithLogitsLoss()

    # best_iou = 0.0
    model = UNet(in_channels=3, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()

    ckpt_path = os.path.join(CHECKPOINT_DIR, "localization_unet_best.pth")
    best_iou = 0.0
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Resumed weights from: {ckpt_path}")
        
        
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = bce(preds, masks) + dice_loss(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        train_loss /= len(train_ds)

        model.eval()
        val_iou = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                val_iou += iou_score(preds, masks) * imgs.size(0)
        val_iou /= len(val_ds)

        print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f} - val_IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> saved new best checkpoint (IoU {val_iou:.4f})")

    print(f"Training done. Best val IoU: {best_iou:.4f}")

if __name__ == "__main__":
    main()