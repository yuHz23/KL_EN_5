"""
Dataset and DataLoader for APTOS 2019 — Improved Pipeline v2.
Image size 384, batch_size 14 (an toàn RTX 3060 12GB).
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .preprocessing import improved_preprocess


class RetinopathyDataset(Dataset):
    """APTOS 2019 DR Dataset with Improved Preprocessing + RAM Cache."""

    def __init__(self, csv_path, img_dir, img_size=384, transform=None, cache_in_ram=False):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.img_size = img_size
        self.transform = transform
        self.cache_in_ram = cache_in_ram
        self._cache = {}

        if cache_in_ram:
            print(f'[Cache] Pre-loading & preprocessing {len(self.df)} images into RAM...')
            for idx in range(len(self.df)):
                row = self.df.iloc[idx]
                img_path = os.path.join(self.img_dir, f"{row['id_code']}.png")
                img = cv2.imread(img_path)
                if img is None:
                    img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = improved_preprocess(img, self.img_size)
                self._cache[idx] = img
            print(f'[Cache] Done! {len(self._cache)} images cached.')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.cache_in_ram and idx in self._cache:
            img = self._cache[idx]
        else:
            img_path = os.path.join(self.img_dir, f"{row['id_code']}.png")
            img = cv2.imread(img_path)

            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = improved_preprocess(img, self.img_size)

        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']

        label = int(row['diagnosis'])
        return img, label


def get_dataloaders(train_csv, val_csv, img_dir, img_size=384,
                    batch_size=14, num_workers=4,
                    train_transform=None, val_transform=None):
    """Create train/val DataLoaders with WeightedRandomSampler."""

    train_dataset = RetinopathyDataset(train_csv, img_dir, img_size, train_transform)
    val_dataset = RetinopathyDataset(val_csv, img_dir, img_size, val_transform)

    # WeightedRandomSampler for class imbalance
    train_labels = train_dataset.df['diagnosis'].values
    class_counts = np.bincount(train_labels, minlength=5)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[train_labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=sampler, num_workers=num_workers, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=False
    )

    return train_loader, val_loader
