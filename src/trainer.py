"""
Training loop — Improved Pipeline v2 (OPTIMIZED FOR XPU).
Gradient Accumulation + AMP + Memory Cleanup + Epoch Checkpoint.
"""

import os
import gc
import time
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
import numpy as np

from .augmentation import mixup_data, mixup_criterion
from .models import freeze_backbone, unfreeze_backbone
from .losses import LabelSmoothingFocalLoss


def detect_amp(device):
    """Auto-detect mixed precision support on XPU."""
    if device.type != 'xpu':
        return False
    try:
        with torch.autocast('xpu', dtype=torch.float16):
            dummy = torch.randn(1, 3, 32, 32, device=device)
            _ = torch.nn.functional.conv2d(dummy, torch.randn(1, 3, 3, 3, device=device))
        return True
    except Exception:
        return False


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device,
                    use_mixup=True, mixup_alpha=0.3,
                    accum_steps=1, empty_cache_every_n=50, use_amp=False):
    """Train 1 epoch with Gradient Accumulation + AMP + Memory Cleanup."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc='Training', leave=False)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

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

        batch_n = labels.size(0)
        loss_val = loss.item()

        # Gradient accumulation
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

        # Memory cleanup
        del images, labels, outputs, loss, preds
        if do_mixup:
            del labels_a, labels_b

        # Periodic cache clearing
        if (batch_idx + 1) % empty_cache_every_n == 0:
            if device.type == 'xpu':
                torch.xpu.empty_cache()

        pbar.set_postfix({'loss': f'{running_loss/max(total,1):.4f}'})

    return running_loss / total, correct / total


def validate(model, loader, criterion, device, use_amp=False, empty_cache_every_n=50):
    """Evaluate on val set with AMP + Memory Cleanup."""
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

            if (batch_idx + 1) % empty_cache_every_n == 0:
                if device.type == 'xpu':
                    torch.xpu.empty_cache()

    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels), np.array(all_probs)


EPOCH_CKPT_PATH = 'epoch_checkpoint.pth'


def save_epoch_checkpoint(epoch, model, optimizer, scheduler, history, best_acc, phase):
    """Save everything needed to resume from any epoch."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'history': history,
        'best_acc': best_acc,
        'phase': phase,
    }, EPOCH_CKPT_PATH)


def load_epoch_checkpoint():
    """Load epoch checkpoint if exists."""
    if not os.path.exists(EPOCH_CKPT_PATH):
        return None
    print(f'>>> Found epoch checkpoint: {EPOCH_CKPT_PATH}')
    ckpt = torch.load(EPOCH_CKPT_PATH, map_location='cpu', weights_only=False)
    print(f'>>> Can resume from epoch {ckpt["epoch"]+1}, best_acc={ckpt["best_acc"]:.4f}')
    return ckpt


def train_model(model, train_loader, val_loader, device,
                num_epochs=30, lr=1e-4, weight_decay=1e-4,
                freeze_epochs=2, use_mixup=True, mixup_alpha=0.3,
                save_name='best_model.pth',
                accum_steps=4, empty_cache_every_n=50):
    """
    Full training loop — OPTIMIZED:
    - Gradient Accumulation (effective batch = batch_size * accum_steps)
    - Mixed Precision (auto-detect XPU AMP)
    - Memory cleanup every batch + periodic empty_cache
    - Epoch checkpoint for crash recovery
    """
    model = model.to(device)
    use_amp = detect_amp(device)
    print(f'Mixed Precision (AMP): {"ENABLED" if use_amp else "DISABLED"}')
    print(f'Gradient Accumulation: {accum_steps} steps')

    criterion = LabelSmoothingFocalLoss(gamma=2.0, smoothing=0.05)

    # Adjust scheduler steps for gradient accumulation
    steps_per_epoch = len(train_loader) // accum_steps + (1 if len(train_loader) % accum_steps else 0)

    # Check for crash recovery
    ckpt = load_epoch_checkpoint()

    if ckpt is not None:
        start_epoch = ckpt['epoch'] + 1
        history = ckpt['history']
        best_acc = ckpt['best_acc']
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)

        if start_epoch < freeze_epochs:
            freeze_backbone(model)
            optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=lr, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr * 3,
                steps_per_epoch=steps_per_epoch,
                epochs=freeze_epochs, pct_start=0.3
            )
            for _ in range(start_epoch * steps_per_epoch):
                scheduler.step()
        else:
            unfreeze_backbone(model)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr * 3,
                steps_per_epoch=steps_per_epoch,
                epochs=num_epochs - freeze_epochs, pct_start=0.1
            )
            for _ in range((start_epoch - freeze_epochs) * steps_per_epoch):
                scheduler.step()

        print(f'>>> Resuming training from epoch {start_epoch+1}')
        del ckpt
    else:
        start_epoch = 0
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_acc = 0.0

        if freeze_epochs > 0:
            freeze_backbone(model)
            optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=lr, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr * 3,
                steps_per_epoch=steps_per_epoch,
                epochs=freeze_epochs, pct_start=0.3
            )
        else:
            unfreeze_backbone(model)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr * 3,
                steps_per_epoch=steps_per_epoch,
                epochs=num_epochs, pct_start=0.1
            )

    best_preds = None
    best_labels = None
    best_probs = None

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 40)

        # Phase 2: Unfreeze backbone
        if freeze_epochs > 0 and epoch == freeze_epochs:
            print('>>> Unfreeze backbone!')
            unfreeze_backbone(model)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr * 3,
                steps_per_epoch=steps_per_epoch,
                epochs=num_epochs - freeze_epochs, pct_start=0.1
            )

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device,
            use_mixup=use_mixup, mixup_alpha=mixup_alpha,
            accum_steps=accum_steps, empty_cache_every_n=empty_cache_every_n,
            use_amp=use_amp
        )
        val_loss, val_acc, val_preds, val_labels, val_probs = validate(
            model, val_loader, criterion, device,
            use_amp=use_amp, empty_cache_every_n=empty_cache_every_n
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
            torch.save(model.state_dict(), save_name)
            print(f'>>> Saved best model (acc={best_acc:.4f})')

        # Epoch checkpoint for crash recovery
        phase = 'freeze' if epoch < freeze_epochs else 'unfreeze'
        save_epoch_checkpoint(epoch, model, optimizer, scheduler, history, best_acc, phase)

        # Save history mỗi epoch (không mất khi shutdown)
        import json
        with open('training_history_resume.json', 'w') as f:
            json.dump(history, f, indent=4)

        # Aggressive memory cleanup
        if device.type == 'xpu':
            torch.xpu.empty_cache()
        gc.collect()

    # Clean up epoch checkpoint
    if os.path.exists(EPOCH_CKPT_PATH):
        os.remove(EPOCH_CKPT_PATH)
        print('>>> Removed epoch checkpoint (training complete)')

    print(f'\nBest Val Accuracy: {best_acc:.4f}')
    return history, best_preds, best_labels, best_probs
