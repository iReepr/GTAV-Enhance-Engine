"""Dataset loader for paired GTA V legacy/enhanced image data.

Walks a nested directory structure (Area/Condition/image.jpg) and creates
aligned image pairs with synchronized random augmentations.
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


class GTADataset(Dataset):
    """Paired image dataset for GTA V legacy-to-enhanced translation.

    Expects a directory structure of: root/Area/Condition/image.jpg
    for both legacy and enhanced roots, and pairs images sharing the
    same relative path.

    Args:
        legacy_root: Path to the legacy (low-quality) image directory.
        enhanced_root: Path to the enhanced (high-quality) image directory.
        image_size: Target crop size for training (default: 256).
    """

    def __init__(self, legacy_root, enhanced_root, image_size=256):
        self.legacy_root = legacy_root
        self.enhanced_root = enhanced_root
        self.image_pairs = []

        print("[DATA] Scanning directories...")

        for area in os.listdir(legacy_root):
            area_path = os.path.join(legacy_root, area)
            if not os.path.isdir(area_path):
                continue

            for condition in os.listdir(area_path):
                condition_path = os.path.join(area_path, condition)
                if not os.path.isdir(condition_path):
                    continue

                for file in os.listdir(condition_path):
                    if not file.endswith('.jpg'):
                        continue

                    rel_path = os.path.join(area, condition, file)
                    leg_path = os.path.join(self.legacy_root, rel_path)
                    enh_path = os.path.join(self.enhanced_root, rel_path)

                    if os.path.exists(enh_path):
                        self.image_pairs.append((leg_path, enh_path))

        print(f"[DATA] Scan complete! {len(self.image_pairs)} aligned image pairs found.")

        self.resize = transforms.Resize(int(image_size * 1.12))
        self.crop_size = image_size
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        """Returns a dict with keys 'A' (legacy) and 'B' (enhanced) as tensors."""
        leg_path, enh_path = self.image_pairs[idx]

        legacy_img = Image.open(leg_path).convert('RGB')
        enhanced_img = Image.open(enh_path).convert('RGB')

        # Resize
        legacy_img = self.resize(legacy_img)
        enhanced_img = self.resize(enhanced_img)

        # Synchronized random crop (same crop for both images)
        w, h = legacy_img.size
        th, tw = self.crop_size, self.crop_size
        i = torch.randint(0, h - th + 1, size=(1, )).item()
        j = torch.randint(0, w - tw + 1, size=(1, )).item()
        legacy_img = transforms.functional.crop(legacy_img, i, j, th, tw)
        enhanced_img = transforms.functional.crop(enhanced_img, i, j, th, tw)

        # Synchronized random horizontal flip
        if torch.rand(1) > 0.5:
            legacy_img = transforms.functional.hflip(legacy_img)
            enhanced_img = transforms.functional.hflip(enhanced_img)

        # Normalize to [-1, 1]
        item_A = self.normalize(legacy_img)
        item_B = self.normalize(enhanced_img)

        return {'A': item_A, 'B': item_B}