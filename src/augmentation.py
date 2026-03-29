"""
Data Augmentation + Mixup + TTA transforms.
Giữ baseline augmentation, Mixup α=0.3, thêm TTA.
"""

import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(img_size=384):
    """
    Training augmentation — giữ nguyên baseline:
    HFlip, VFlip, ShiftScaleRotate, ColorJitter, CoarseDropout
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=45, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3),
        A.CoarseDropout(max_holes=8, max_height=img_size // 12, max_width=img_size // 12, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size=384):
    """Validation: only resize + normalize."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_tta_transforms(img_size=384):
    """
    Cải tiến 8: TTA — 5 transforms khác nhau khi inference.
    """
    norm = dict(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return [
        # 1. Original
        A.Compose([A.Resize(img_size, img_size),
                    A.Normalize(**norm), ToTensorV2()]),
        # 2. Horizontal Flip
        A.Compose([A.Resize(img_size, img_size), A.HorizontalFlip(p=1.0),
                    A.Normalize(**norm), ToTensorV2()]),
        # 3. Vertical Flip
        A.Compose([A.Resize(img_size, img_size), A.VerticalFlip(p=1.0),
                    A.Normalize(**norm), ToTensorV2()]),
        # 4. Rotate 90°
        A.Compose([A.Resize(img_size, img_size),
                    A.Rotate(limit=(90, 90), p=1.0, border_mode=cv2.BORDER_REFLECT_101),
                    A.Normalize(**norm), ToTensorV2()]),
        # 5. Rotate 270°
        A.Compose([A.Resize(img_size, img_size),
                    A.Rotate(limit=(270, 270), p=1.0, border_mode=cv2.BORDER_REFLECT_101),
                    A.Normalize(**norm), ToTensorV2()]),
    ]


def mixup_data(x, y, alpha=0.3):
    """
    Mixup (α=0.3, nhẹ hơn baseline 0.4).
    Trộn mờ 2 ảnh — giữ cấu trúc local, phù hợp ảnh y tế.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    # Đảm bảo lam >= 0.5 (ảnh gốc luôn chiếm tỷ trọng lớn hơn)
    lam = max(lam, 1 - lam)

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Loss cho Mixup."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# Import cv2 for TTA transforms
import cv2
