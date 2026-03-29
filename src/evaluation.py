"""
Evaluation: Metrics, TTA, Confusion Matrix, Training Curves.
"""

import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, cohen_kappa_score
)
from tqdm import tqdm

from .preprocessing import improved_preprocess
from .augmentation import get_tta_transforms


CLASS_NAMES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']


def compute_metrics(y_true, y_pred, y_probs=None):
    """Tính tất cả metrics: Accuracy, Precision, Recall, F1, QWK, AUC."""
    metrics = {}
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    metrics['Precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['F1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['QWK'] = cohen_kappa_score(y_true, y_pred, weights='quadratic')

    if y_probs is not None:
        try:
            metrics['AUC'] = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')
        except ValueError:
            metrics['AUC'] = 0.0

    return metrics


def tta_predict(model, val_csv, img_dir, img_size, device, batch_size=14):
    """
    Cải tiến 8: TTA (Test-Time Augmentation)
    Predict 5 lần (gốc + HFlip + VFlip + Rot90 + Rot270) → trung bình.
    """
    import pandas as pd
    df = pd.read_csv(val_csv)
    tta_transforms = get_tta_transforms(img_size)

    all_probs = []
    all_labels = df['diagnosis'].values

    model.eval()
    with torch.no_grad():
        for tta_idx, transform in enumerate(tta_transforms):
            batch_probs = []
            for i in tqdm(range(0, len(df), batch_size),
                         desc=f'TTA {tta_idx+1}/{len(tta_transforms)}', leave=False):
                batch_imgs = []
                for j in range(i, min(i + batch_size, len(df))):
                    row = df.iloc[j]
                    img_path = os.path.join(img_dir, f"{row['id_code']}.png")
                    img = cv2.imread(img_path)

                    if img is None:
                        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
                    else:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = improved_preprocess(img, img_size)

                    augmented = transform(image=img)
                    batch_imgs.append(augmented['image'])

                batch_tensor = torch.stack(batch_imgs).to(device)
                outputs = model(batch_tensor)
                probs = torch.softmax(outputs, dim=1)
                batch_probs.extend(probs.cpu().numpy())

            all_probs.append(np.array(batch_probs))

    # Trung bình 5 predictions
    avg_probs = np.mean(all_probs, axis=0)
    tta_preds = np.argmax(avg_probs, axis=1)

    return tta_preds, all_labels, avg_probs


def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', save_path=None):
    """Vẽ confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_training_curves(history, title='Training Curves', save_path=None):
    """Vẽ training curves (Loss + Accuracy)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{title} — Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{title} — Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def print_results_table(metrics, method_name='Improved'):
    """In bảng kết quả."""
    print('\n' + '=' * 50)
    print(f'KẾT QUẢ — {method_name}')
    print('=' * 50)
    for k, v in metrics.items():
        print(f'  {k:12s}: {v:.4f}')
    print('=' * 50)
