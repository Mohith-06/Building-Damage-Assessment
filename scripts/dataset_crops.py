import os
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

class CropDataset(Dataset):
    def __init__(self, crop_roots_and_csvs):
        """
        crop_roots_and_csvs: list of (crop_root_dir, csv_path) tuples
        e.g. [("D:/.../crops/train", "D:/.../crops/crops_train.csv")]
        """
        self.samples = []  # (pre_path, post_path, label)
        for crop_root, csv_path in crop_roots_and_csvs:
            crop_root = Path(crop_root)
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pre_path = crop_root / "pre" / row["pre_file"]
                    post_path = crop_root / "post" / row["post_file"]
                    label = int(row["label"])
                    self.samples.append((pre_path, post_path, label))

        print(f"CropDataset: {len(self.samples)} total samples loaded")

    def class_counts(self):
        counts = [0, 0, 0, 0]
        for _, _, label in self.samples:
            counts[label] += 1
        return counts

    def __len__(self):
        return len(self.samples)

    def _load(self, path):
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        for c in range(3):
            arr[:, :, c] = (arr[:, :, c] - MEAN[c]) / STD[c]
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx):
        pre_path, post_path, label = self.samples[idx]
        pre_tensor = self._load(pre_path)
        post_tensor = self._load(post_path)
        return pre_tensor, post_tensor, torch.tensor(label, dtype=torch.long)