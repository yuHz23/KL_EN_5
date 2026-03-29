"""
Model builder — hỗ trợ nhiều backbone.
EfficientNetB3/B4/B5, ViT, Swin Transformer.
"""

import os
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HUGGINGFACE_HUB_VERBOSITY'] = 'error'

import warnings
warnings.filterwarnings('ignore')

import torch.nn as nn
import timm


def build_model(model_name='efficientnet_b5', num_classes=5, pretrained=True):
    """
    Build model with pretrained weights, replace classifier head.
    Supports: efficientnet_b3, efficientnet_b4, efficientnet_b5,
              vit_base_patch16_224, swin_base_patch4_window7_224
    """
    model = timm.create_model(model_name, pretrained=pretrained)

    # Thay classifier head (tùy kiến trúc)
    if hasattr(model, 'classifier'):
        # EfficientNet family
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )
    elif hasattr(model, 'head'):
        # ViT, Swin family
        if hasattr(model.head, 'in_features'):
            in_features = model.head.in_features
        else:
            in_features = model.head.fc.in_features if hasattr(model.head, 'fc') else model.num_features
        model.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )
    elif hasattr(model, 'fc'):
        # ResNet family
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )

    return model


def freeze_backbone(model):
    """Freeze all layers except classifier/head."""
    for name, param in model.named_parameters():
        if not any(key in name for key in ['classifier', 'head', 'fc']):
            param.requires_grad = False


def unfreeze_backbone(model):
    """Unfreeze all layers."""
    for param in model.parameters():
        param.requires_grad = True
