"""
Label Smoothing Focal Loss — Cải tiến 6.
Focal Loss (γ=2.0) + Label Smoothing (ε=0.05).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingFocalLoss(nn.Module):
    """
    Focal Loss + Label Smoothing:
    - Focal (γ=2.0): tập trung vào hard examples, xử lý class imbalance
    - Label Smoothing (ε=0.05): giảm overconfident, regularization nhẹ
    """

    def __init__(self, gamma=2.0, smoothing=0.05, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        num_classes = inputs.size(1)

        # Label Smoothing: [0,0,1,0,0] → [0.0125, 0.0125, 0.95, 0.0125, 0.0125]
        with torch.no_grad():
            smooth_targets = torch.full_like(inputs, self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        # Log softmax
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)

        # Focal weight: (1 - p)^γ
        focal_weight = (1 - probs) ** self.gamma

        # Loss = -focal_weight × smooth_target × log_prob
        loss = -(focal_weight * smooth_targets * log_probs).sum(dim=1)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
