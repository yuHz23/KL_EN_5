"""
Resume Training EfficientNetB5 on Intel Arc XPU — OPTIMIZED
- Gradient Accumulation (effective batch=8)
- Mixed Precision (torch.autocast xpu)
- RAM Cache preprocessing (skip 6-step CV2 after epoch 1)
- Aggressive memory cleanup (prevent XPU crash)
- Epoch checkpoint resume (never lose progress on crash)
"""

import sys, os, gc, time, torch, warnings
import numpy as np
from tqdm import tqdm

warnings.filterwarnings('ignore')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

PROJECT_ROOT = r'd:\KLS_02\Method2_Effb5'
DATA_ROOT = r'd:\KLS_02\Method2_Effb5'
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# ============================================================
# DEVICE SETUP
# ============================================================
if torch.xpu.is_available():
    device = torch.device('xpu')
    print(f'Device: XPU - {torch.xpu.get_device_name(0)}')
    props = torch.xpu.get_device_properties(0)
    print(f'VRAM: {props.total_memory / 1024**3:.1f} GB')
elif torch.cuda.is_available():
    device = torch.device('cuda')
    print(f'Device: CUDA - {torch.cuda.get_device_name(0)}')
else:
    device = torch.device('cpu')
    print(f'Device: CPU (WARNING: training will be very slow!)')

print(f'PyTorch: {torch.__version__}')

# ============================================================
# CONFIG — OPTIMIZED FOR XPU STABILITY + SPEED
# ============================================================
CONFIG = {
    'train_csv': os.path.join(DATA_ROOT, 'train_split.csv'),
    'val_csv': os.path.join(DATA_ROOT, 'val_split.csv'),
    'img_dir': os.path.join(DATA_ROOT, 'train_images'),
    'img_size': 384,
    'batch_size': 2,                  # Physical batch (XPU safe)
    'gradient_accumulation_steps': 4, # Effective batch = 2 * 4 = 8
    'num_workers': 0,                 # Prevent Windows deadlock
    'num_epochs': 25,
    'lr': 5e-5,                      # Lower LR — resume from pretrained weights
    'weight_decay': 1e-4,
    'freeze_epochs': 2,
    'use_mixup': True,
    'mixup_alpha': 0.3,
    'model_name': 'efficientnet_b5',
    'cache_in_ram': False,            # OFF — shared memory XPU, avoid OOM
    'empty_cache_every_n': 50,        # Clear XPU cache every N batches
}

print('\n=== CONFIG (OPTIMIZED) ===')
for k, v in CONFIG.items():
    print(f'  {k}: {v}')
eff_batch = CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']
print(f'  effective_batch_size: {eff_batch}')

# ============================================================
# DATA — WITH RAM CACHE
# ============================================================
from src.augmentation import get_train_transforms, get_val_transforms
from src.dataset import RetinopathyDataset
from torch.utils.data import DataLoader, WeightedRandomSampler

train_transform = get_train_transforms(CONFIG['img_size'])
val_transform = get_val_transforms(CONFIG['img_size'])

print('\n>>> Loading datasets...')
t0 = time.time()
train_dataset = RetinopathyDataset(
    CONFIG['train_csv'], CONFIG['img_dir'], CONFIG['img_size'], train_transform,
    cache_in_ram=CONFIG['cache_in_ram']
)
val_dataset = RetinopathyDataset(
    CONFIG['val_csv'], CONFIG['img_dir'], CONFIG['img_size'], val_transform,
    cache_in_ram=CONFIG['cache_in_ram']
)
print(f'>>> Datasets loaded in {time.time()-t0:.1f}s')

# WeightedRandomSampler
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
    train_dataset, batch_size=CONFIG['batch_size'],
    sampler=sampler, num_workers=CONFIG['num_workers'], pin_memory=False
)
val_loader = DataLoader(
    val_dataset, batch_size=CONFIG['batch_size'],
    shuffle=False, num_workers=CONFIG['num_workers'], pin_memory=False
)

print(f'Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches')
print(f'Val:   {len(val_loader.dataset)} samples, {len(val_loader)} batches')

# ============================================================
# MODEL + LOAD CHECKPOINT
# ============================================================
from src.models import build_model, freeze_backbone, unfreeze_backbone

model = build_model(model_name=CONFIG['model_name'], num_classes=5, pretrained=True)

checkpoint_path = 'best_improved_efficientnetb5.pth'
if os.path.exists(checkpoint_path):
    print(f'\n>>> Loading checkpoint: {checkpoint_path}')
    state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    print('>>> Checkpoint loaded successfully!')
    del state_dict
else:
    print(f'\n>>> No checkpoint found. Starting from ImageNet weights.')

model = model.to(device)
print(f'Model: {CONFIG["model_name"]}')
print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
print(f'Device: {next(model.parameters()).device}')

# ============================================================
# DETECT AMP SUPPORT
# ============================================================
use_amp = False
try:
    with torch.autocast('xpu', dtype=torch.float16):
        dummy = torch.randn(1, 3, 32, 32, device=device)
        _ = torch.nn.functional.conv2d(dummy, torch.randn(1, 3, 3, 3, device=device))
    use_amp = True
    print('>>> Mixed Precision (AMP): ENABLED — fp16 on XPU')
except Exception:
    print('>>> Mixed Precision (AMP): NOT SUPPORTED — using fp32')

# ============================================================
# TRAINING FUNCTIONS — OPTIMIZED
# ============================================================
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from src.augmentation import mixup_data, mixup_criterion
from src.losses import LabelSmoothingFocalLoss


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device,
                    use_mixup=True, mixup_alpha=0.3,
                    accum_steps=4, empty_cache_every_n=50):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc='Training', leave=False)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass (with optional AMP)
        do_mixup = use_mixup and np.random.random() > 0.5
        labels_b = None

        if use_amp:
            with torch.autocast('xpu', dtype=torch.float16):
                if do_mixup:
                    images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
        else:
            if do_mixup:
                images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

        # Track batch size before any cleanup
        batch_n = labels.size(0)
        loss_val = loss.item()

        # Scale loss for gradient accumulation
        (loss / accum_steps).backward()

        # Accuracy tracking
        with torch.no_grad():
            _, preds = outputs.max(1)
            if do_mixup:
                correct += (lam * preds.eq(labels_a).sum().item() +
                           (1 - lam) * preds.eq(labels_b).sum().item())
            else:
                correct += preds.eq(labels).sum().item()
        total += batch_n
        running_loss += loss_val * batch_n

        # Optimizer step every accum_steps
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # Memory cleanup — free XPU tensors immediately
        del images, labels, outputs, loss, preds
        if do_mixup:
            del labels_a, labels_b

        # Periodic XPU cache clearing
        if (batch_idx + 1) % empty_cache_every_n == 0:
            if torch.xpu.is_available():
                torch.xpu.empty_cache()

        pbar.set_postfix({'loss': f'{running_loss/max(total,1):.4f}'})

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(loader, desc='Validating', leave=False)):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.autocast('xpu', dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            _, preds = outputs.max(1)
            probs = torch.softmax(outputs.float(), dim=1)

            running_loss += loss.item() * images.size(0)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            del images, labels, outputs, loss, preds, probs

            if (batch_idx + 1) % CONFIG['empty_cache_every_n'] == 0:
                if torch.xpu.is_available():
                    torch.xpu.empty_cache()

    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels), np.array(all_probs)


# ============================================================
# EPOCH CHECKPOINT — CRASH RECOVERY
# ============================================================
import json

EPOCH_CKPT_PATH = 'epoch_checkpoint.pth'
HISTORY_PATH = 'training_history_resume.json'


def save_epoch_checkpoint(epoch, model, optimizer, scheduler, history, best_acc):
    """Save everything needed to resume from any epoch."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'history': history,
        'best_acc': best_acc,
    }, EPOCH_CKPT_PATH)


def load_epoch_checkpoint(model, device):
    """Load epoch checkpoint if exists. Returns (start_epoch, optimizer_state, scheduler_state, history, best_acc) or None."""
    if not os.path.exists(EPOCH_CKPT_PATH):
        return None
    print(f'\n>>> Found epoch checkpoint: {EPOCH_CKPT_PATH}')
    ckpt = torch.load(EPOCH_CKPT_PATH, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    print(f'>>> Resuming from epoch {ckpt["epoch"]+1}, best_acc={ckpt["best_acc"]:.4f}')
    return ckpt


# ============================================================
# TRAINING LOOP — WITH CRASH RECOVERY
# ============================================================
print('\n' + '=' * 60)
print('STARTING RESUME TRAINING (OPTIMIZED FOR XPU)')
print('=' * 60)

num_epochs = CONFIG['num_epochs']
lr = CONFIG['lr']
freeze_epochs = CONFIG['freeze_epochs']
accum_steps = CONFIG['gradient_accumulation_steps']

# Adjust scheduler steps for gradient accumulation
steps_per_epoch = len(train_loader) // accum_steps + (1 if len(train_loader) % accum_steps else 0)

# Check for crash recovery checkpoint
epoch_ckpt = load_epoch_checkpoint(model, device)

if epoch_ckpt is not None:
    start_epoch = epoch_ckpt['epoch'] + 1
    history = epoch_ckpt['history']
    best_acc = epoch_ckpt['best_acc']

    # Rebuild optimizer & scheduler for current phase
    if start_epoch < freeze_epochs:
        freeze_backbone(model)
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=lr, weight_decay=CONFIG['weight_decay'])
        scheduler = OneCycleLR(
            optimizer, max_lr=lr * 3,
            steps_per_epoch=steps_per_epoch,
            epochs=freeze_epochs,
            pct_start=0.3
        )
        # Fast-forward scheduler
        for _ in range(start_epoch * steps_per_epoch):
            scheduler.step()
    else:
        unfreeze_backbone(model)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=CONFIG['weight_decay'])
        scheduler = OneCycleLR(
            optimizer, max_lr=lr * 3,
            steps_per_epoch=steps_per_epoch,
            epochs=num_epochs - freeze_epochs,
            pct_start=0.1
        )
        # Fast-forward scheduler
        elapsed = start_epoch - freeze_epochs
        for _ in range(elapsed * steps_per_epoch):
            scheduler.step()
else:
    start_epoch = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0

    # Phase 1: Freeze backbone
    freeze_backbone(model)
    criterion = LabelSmoothingFocalLoss(gamma=2.0, smoothing=0.05)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=lr, weight_decay=CONFIG['weight_decay'])
    scheduler = OneCycleLR(
        optimizer, max_lr=lr * 3,
        steps_per_epoch=steps_per_epoch,
        epochs=freeze_epochs,
        pct_start=0.3
    )

criterion = LabelSmoothingFocalLoss(gamma=2.0, smoothing=0.05)
best_preds = None
best_labels = None
best_probs = None

print(f'\nTraining epochs {start_epoch+1} -> {num_epochs}')
print(f'Gradient Accumulation: {accum_steps} steps (effective batch={eff_batch})')
print(f'AMP: {"ENABLED" if use_amp else "DISABLED"}')

for epoch in range(start_epoch, num_epochs):
    epoch_start = time.time()
    print(f'\nEpoch {epoch+1}/{num_epochs}')
    print('-' * 40)

    # Phase 2: Unfreeze backbone
    if epoch == freeze_epochs:
        print('>>> Unfreeze backbone!')
        unfreeze_backbone(model)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=CONFIG['weight_decay'])
        scheduler = OneCycleLR(
            optimizer, max_lr=lr * 3,
            steps_per_epoch=steps_per_epoch,
            epochs=num_epochs - freeze_epochs,
            pct_start=0.1
        )

    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, scheduler, device,
        use_mixup=CONFIG['use_mixup'], mixup_alpha=CONFIG['mixup_alpha'],
        accum_steps=accum_steps,
        empty_cache_every_n=CONFIG['empty_cache_every_n']
    )
    val_loss, val_acc, val_preds, val_labels, val_probs = validate(
        model, val_loader, criterion, device
    )

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    current_lr = optimizer.param_groups[0]['lr']
    epoch_time = time.time() - epoch_start
    print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
    print(f'Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | LR: {current_lr:.6f}')
    print(f'Epoch Time: {epoch_time:.1f}s')

    if val_acc > best_acc:
        best_acc = val_acc
        best_preds = val_preds
        best_labels = val_labels
        best_probs = val_probs
        torch.save(model.state_dict(), 'best_improved_efficientnetb5.pth')
        print(f'>>> Saved best model (acc={best_acc:.4f})')

    # Save epoch checkpoint for crash recovery
    save_epoch_checkpoint(epoch, model, optimizer, scheduler, history, best_acc)

    # Save history mỗi epoch (không mất khi shutdown)
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history, f, indent=4)

    # Aggressive memory cleanup between epochs
    if torch.xpu.is_available():
        torch.xpu.empty_cache()
    gc.collect()

print(f'\n{"=" * 60}')
print(f'TRAINING COMPLETE! Best Val Accuracy: {best_acc:.4f}')
print(f'{"=" * 60}')

# Clean up epoch checkpoint (training done)
if os.path.exists(EPOCH_CKPT_PATH):
    try:
        os.remove(EPOCH_CKPT_PATH)
        print('>>> Removed epoch checkpoint (training complete)')
    except PermissionError:
        print('>>> Cannot delete epoch_checkpoint.pth (file locked) — delete manually later')

# ============================================================
# EVALUATION & AUTOMATED TASKS
# ============================================================
with open(HISTORY_PATH, 'w') as f:
    json.dump(history, f, indent=4)
print('>>> Saved training history to training_history_resume.json')

if best_preds is not None:
    from src.evaluation import (
        compute_metrics, print_results_table, tta_predict,
        plot_training_curves, plot_confusion_matrix
    )

    # KET QUA KHONG TTA
    metrics_no_tta = compute_metrics(best_labels, best_preds, best_probs)
    print_results_table(metrics_no_tta, 'EfficientNetB5 Improved (Resume - No TTA)')

    # ============================================================
    # TTA PREDICTION
    # ============================================================
    print('\n' + '=' * 50)
    print('Dang chay TTA (5 augmentations) tren XPU...')
    print('=' * 50)

    model.load_state_dict(torch.load('best_improved_efficientnetb5.pth', map_location=device, weights_only=True))
    model = model.to(device)

    tta_preds, tta_labels, tta_probs = tta_predict(
        model=model,
        val_csv=CONFIG['val_csv'],
        img_dir=CONFIG['img_dir'],
        img_size=CONFIG['img_size'],
        device=device,
        batch_size=CONFIG['batch_size'],
    )

    metrics_tta = compute_metrics(tta_labels, tta_preds, tta_probs)
    print_results_table(metrics_tta, 'EfficientNetB5 Improved (Resume + TTA)')

    # ============================================================
    # BIEU DO (PLOT)
    # ============================================================
    print('\n>>> Ve bieu do...')
    import matplotlib
    matplotlib.use('Agg')

    plot_training_curves(history, title='EfficientNetB5 Improved v2 (Resume)',
                         save_path='improved_training_curves.png')

    plot_confusion_matrix(tta_labels, tta_preds,
                         title='Confusion Matrix — EfficientNetB5 Improved + TTA',
                         save_path='improved_confusion_matrix.png')

    print('>>> Da luu bieu do: improved_training_curves.png va improved_confusion_matrix.png')

    # ============================================================
    # SO SANH BASELINE VS IMPROVED
    # ============================================================
    print('\n' + '=' * 68)
    print('SO SANH: BASELINE vs IMPROVED v2 (Resume)')
    print('=' * 68)
    print(f'{"Metric":<15} {"Baseline":<12} {"No TTA":<12} {"+ TTA":<12} {"D vs Base":<12}')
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

    print('\n=== TAT CA TAC VU DA HOAN TAT TU DONG! ===')
