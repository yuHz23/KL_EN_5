"""
Run evaluation + TTA + plots from trained model.
Use after training is complete.
"""
import sys, os, torch, json, warnings
import numpy as np

warnings.filterwarnings('ignore')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

PROJECT_ROOT = r'd:\KLS_02\Method2_Effb5'
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# Device
if torch.xpu.is_available():
    device = torch.device('xpu')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f'Device: {device}')

# Config
IMG_SIZE = 384
BATCH_SIZE = 2
VAL_CSV = os.path.join(PROJECT_ROOT, 'val_split.csv')
IMG_DIR = os.path.join(PROJECT_ROOT, 'train_images')

# Load model
from src.models import build_model
model = build_model(model_name='efficientnet_b5', num_classes=5, pretrained=False)
model.load_state_dict(torch.load('best_improved_efficientnetb5.pth', map_location='cpu', weights_only=True))
model = model.to(device)
model.eval()
print('Model loaded!')

# Extract history from epoch checkpoint if needed
if not os.path.exists('training_history_resume.json') and os.path.exists('epoch_checkpoint.pth'):
    ckpt = torch.load('epoch_checkpoint.pth', map_location='cpu', weights_only=False)
    with open('training_history_resume.json', 'w') as f:
        json.dump(ckpt['history'], f, indent=4)
    print(f'>>> Extracted history ({len(ckpt["history"]["train_loss"])} epochs) from checkpoint')
    del ckpt

# Load history
if os.path.exists('training_history_resume.json'):
    with open('training_history_resume.json') as f:
        history = json.load(f)
    print(f'>>> History: {len(history["train_loss"])} epochs')
else:
    history = None
    print('>>> No history found')

# Evaluation
from src.evaluation import (
    compute_metrics, print_results_table, tta_predict,
    plot_training_curves, plot_confusion_matrix
)
from src.augmentation import get_val_transforms
from src.dataset import RetinopathyDataset
from torch.utils.data import DataLoader

# Validate (no TTA)
print('\n>>> Running validation (no TTA)...')
val_transform = get_val_transforms(IMG_SIZE)
val_dataset = RetinopathyDataset(VAL_CSV, IMG_DIR, IMG_SIZE, val_transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs.float(), dim=1)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
        del images, outputs, preds, probs
        if device.type == 'xpu':
            torch.xpu.empty_cache()

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

metrics_no_tta = compute_metrics(all_labels, all_preds, all_probs)
print_results_table(metrics_no_tta, 'EfficientNetB5 Improved (No TTA)')

# TTA
print('\n>>> Running TTA (5 augmentations)...')
tta_preds, tta_labels, tta_probs = tta_predict(
    model=model, val_csv=VAL_CSV, img_dir=IMG_DIR,
    img_size=IMG_SIZE, device=device, batch_size=BATCH_SIZE,
)
metrics_tta = compute_metrics(tta_labels, tta_preds, tta_probs)
print_results_table(metrics_tta, 'EfficientNetB5 Improved + TTA')

# Save metrics JSON for dashboard
eval_results = {
    'no_tta': {k: float(v) for k, v in metrics_no_tta.items()},
    'tta': {k: float(v) for k, v in metrics_tta.items()},
}
with open('evaluation_metrics.json', 'w') as f:
    json.dump(eval_results, f, indent=4)
print('>>> Saved: evaluation_metrics.json')

# Plots
import matplotlib
matplotlib.use('Agg')

if history:
    plot_training_curves(history, title='EfficientNetB5 Improved v2 (Resume)',
                         save_path='improved_training_curves.png')
    print('>>> Saved: improved_training_curves.png')

plot_confusion_matrix(tta_labels, tta_preds,
                     title='Confusion Matrix — EfficientNetB5 Improved + TTA',
                     save_path='improved_confusion_matrix.png')
print('>>> Saved: improved_confusion_matrix.png')

# Baseline comparison
print('\n' + '=' * 68)
print('SO SANH: BASELINE vs IMPROVED v2')
print('=' * 68)
print(f'{"Metric":<15} {"Baseline":<12} {"No TTA":<12} {"+ TTA":<12} {"Delta":<12}')
print('-' * 68)

baseline = {
    'Accuracy': 0.8336, 'Precision': 0.6966, 'Recall': 0.6910,
    'F1': 0.6927, 'QWK': 0.8809, 'AUC': 0.9217
}

for k in baseline:
    b = baseline[k]
    n = metrics_no_tta.get(k, 0)
    t = metrics_tta.get(k, 0)
    d = t - b
    s = '+' if d >= 0 else ''
    print(f'{k:<15} {b:<12.4f} {n:<12.4f} {t:<12.4f} {s}{d:<12.4f}')
print('=' * 68)

# Cleanup
try:
    if os.path.exists('epoch_checkpoint.pth'):
        os.remove('epoch_checkpoint.pth')
        print('\n>>> Removed epoch_checkpoint.pth')
except PermissionError:
    print('\n>>> epoch_checkpoint.pth locked — delete manually later')

print('\n=== DONE! ===')
