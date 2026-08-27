import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_SIZE = 256

class LocalizationDataset(Dataset):
    def __init__(self, dataset_root, splits=("train",)):
        self.pairs = []
        for split in splits:
            images_dir = Path(dataset_root) / split / "images"
            targets_dir = Path(dataset_root) / split / "targets"
            found_this_split = 0
            for pre_path in sorted(images_dir.glob("*_pre_disaster.png")):
                base = pre_path.stem.replace("_pre_disaster", "")
                target_path = targets_dir / f"{base}_pre_disaster_target.png"
                if not target_path.exists():
                    target_path = targets_dir / f"{base}_target.png"
                if target_path.exists():
                    self.pairs.append((pre_path, target_path))
                    found_this_split += 1
            print(f"LocalizationDataset[{split}]: {found_this_split} pairs found")

        print(f"LocalizationDataset TOTAL: {len(self.pairs)} pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, target_path = self.pairs[idx]

        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img = np.array(img, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        mask = Image.open(target_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        mask = np.array(mask, dtype=np.float32)
        mask = (mask > 0).astype(np.float32)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return img, mask