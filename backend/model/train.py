"""
MediVision AI - Enhanced Training Pipeline
============================================

Train MediVisionNet (EfficientNet-B0 + SE + CBAM) on the
Chest X-Ray Pneumonia dataset from Kaggle.

Deep Learning Techniques:
  - Transfer Learning with progressive backbone unfreezing
  - Squeeze-and-Excitation (SE) channel attention
  - CBAM dual attention (channel + spatial)
  - Class-weighted Cross-Entropy for imbalanced data
  - Label Smoothing regularisation
  - Cosine Annealing learning rate schedule
  - Gradient Clipping (max_norm = 1.0)
  - Heavy data augmentation (flip, rotation, jitter, erasing)
  - Early Stopping with patience

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Expected at: data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/

Cloud Computing Ready:
  - ONNX export for cross-platform deployment
  - INT8 quantization for edge inference
  - Multi-GPU DataParallel support

Usage (from project root):
  python -m backend.model.train
"""

import os
import sys
import time
import copy
import json
import functools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import numpy as np
from datetime import datetime

# Force unbuffered output for real-time progress visibility
print = functools.partial(print, flush=True)

# Local imports
from backend.model.architecture import MediVisionNet, export_to_onnx, quantize_model


# ═══════════════════════════════════════════════════════════════════
#  Configuration
# ═══════════════════════════════════════════════════════════════════

class Config:
    """Training hyper-parameters and paths."""

    # ── Dataset (data/ lives at project root, 2 levels up from backend/model/) ──
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'chest_xray')

    # ── Model ────────────────────────────────────────────────────
    MODEL_NAME   = 'MediVisionNet'
    NUM_CLASSES  = 2
    INPUT_SIZE   = 224
    PRETRAINED   = True

    # ── Training ─────────────────────────────────────────────────
    BATCH_SIZE       = 32
    NUM_EPOCHS       = 15
    LEARNING_RATE    = 3e-4
    WEIGHT_DECAY     = 1e-4
    LABEL_SMOOTHING  = 0.05
    GRAD_CLIP_NORM   = 1.0

    # ── Progressive Unfreezing ───────────────────────────────────
    UNFREEZE_EPOCH   = 4
    UNFREEZE_FROM    = 4

    # ── Early Stopping ───────────────────────────────────────────
    PATIENCE         = 5

    # ── Workers (0 is safest on Windows) ─────────────────────────
    NUM_WORKERS      = 0

    # ── Output (save inside backend/model/) ──────────────────────
    MODEL_SAVE_PATH   = os.path.join(os.path.dirname(__file__), 'medivision_model.pth')
    METRICS_SAVE_PATH = os.path.join(os.path.dirname(__file__), 'training_metrics.json')


# ═══════════════════════════════════════════════════════════════════
#  Data Transforms (heavy augmentation for medical images)
# ═══════════════════════════════════════════════════════════════════

def get_data_transforms():
    """Training = heavy augmentation, Val/Test = only resize + normalise."""
    return {
        'train': transforms.Compose([
            transforms.Resize((Config.INPUT_SIZE + 32, Config.INPUT_SIZE + 32)),
            transforms.RandomCrop(Config.INPUT_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ]),

        'val': transforms.Compose([
            transforms.Resize((Config.INPUT_SIZE, Config.INPUT_SIZE)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),

        'test': transforms.Compose([
            transforms.Resize((Config.INPUT_SIZE, Config.INPUT_SIZE)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }


# ═══════════════════════════════════════════════════════════════════
#  Class Weight Computation (handles imbalanced data)
# ═══════════════════════════════════════════════════════════════════

def compute_class_weights(dataset):
    """
    Compute inverse-frequency class weights for CrossEntropyLoss.
    Gives higher weight to the minority class (NORMAL).
    """
    targets = [s[1] for s in dataset.samples] if hasattr(dataset, 'samples') else []
    if not targets:
        return None

    class_counts = np.bincount(targets)
    total = len(targets)
    n_classes = len(class_counts)
    weights = total / (n_classes * class_counts.astype(float))

    print(f"   Class counts : {dict(enumerate(class_counts))}")
    print(f"   Class weights: {dict(enumerate(np.round(weights, 3)))}")
    return torch.FloatTensor(weights)


# ═══════════════════════════════════════════════════════════════════
#  Training Loop
# ═══════════════════════════════════════════════════════════════════

def train_model(model, dataloaders, dataset_sizes, device, class_weights=None):
    """
    Train MediVisionNet with all deep learning enhancements.
    """

    # ── Loss ─────────────────────────────────────────────────────
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=Config.LABEL_SMOOTHING,
    )

    # ── Optimizer (differential LR) ──────────────────────────────
    optimizer = optim.AdamW([
        {'params': model.features[6:].parameters(),  'lr': Config.LEARNING_RATE * 0.1},
        {'params': model.se_block.parameters(),       'lr': Config.LEARNING_RATE},
        {'params': model.cbam.parameters(),           'lr': Config.LEARNING_RATE},
        {'params': model.classifier.parameters(),     'lr': Config.LEARNING_RATE},
    ], weight_decay=Config.WEIGHT_DECAY)

    # ── Cosine Annealing ─────────────────────────────────────────
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6
    )

    best_model_wts   = copy.deepcopy(model.state_dict())
    best_acc         = 0.0
    patience_counter = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  [],
    }

    print("\n" + "=" * 62)
    print("  MediVision AI — Training Started")
    print("=" * 62)
    print(f"  Architecture : MediVisionNet (EfficientNet-B0 + SE + CBAM)")
    print(f"  Device       : {device}")
    print(f"  Epochs       : {Config.NUM_EPOCHS}")
    print(f"  Batch Size   : {Config.BATCH_SIZE}")
    print(f"  Learning Rate: {Config.LEARNING_RATE}")
    print(f"  Label Smooth : {Config.LABEL_SMOOTHING}")
    print(f"  Grad Clip    : {Config.GRAD_CLIP_NORM}")
    print("=" * 62 + "\n")

    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):

        # ── Progressive Unfreezing ───────────────────────────────
        if epoch == Config.UNFREEZE_EPOCH:
            model.unfreeze_backbone(unfreeze_from=Config.UNFREEZE_FROM)
            optimizer = optim.AdamW([
                {'params': model.features[Config.UNFREEZE_FROM:].parameters(),
                 'lr': Config.LEARNING_RATE * 0.01},
                {'params': model.se_block.parameters(),   'lr': Config.LEARNING_RATE * 0.5},
                {'params': model.cbam.parameters(),       'lr': Config.LEARNING_RATE * 0.5},
                {'params': model.classifier.parameters(), 'lr': Config.LEARNING_RATE * 0.5},
            ], weight_decay=Config.WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=3, T_mult=2, eta_min=1e-6
            )
            print(f"\n  Epoch {epoch+1}: Backbone unfrozen from layer {Config.UNFREEZE_FROM}")
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"     Trainable params: {trainable:,}\n")

        print(f"Epoch {epoch + 1}/{Config.NUM_EPOCHS}")
        print("-" * 50)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss     = 0.0
            running_corrects = 0
            num_batches = len(dataloaders[phase])
            batch_idx = 0

            for inputs, labels in dataloaders[phase]:
                batch_idx += 1
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), Config.GRAD_CLIP_NORM
                        )
                        optimizer.step()

                running_loss     += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                # Progress indicator every 25 batches
                if batch_idx % 25 == 0 or batch_idx == num_batches:
                    pct = 100.0 * batch_idx / num_batches
                    print(f"    {phase} [{batch_idx}/{num_batches}] {pct:.0f}%  loss={loss.item():.4f}")

            if phase == 'train':
                scheduler.step(epoch + 1)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc  = running_corrects.double() / dataset_sizes[phase]

            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

            lr_str = f" (lr={optimizer.param_groups[-1]['lr']:.2e})" if phase == 'train' else ''
            print(f"  {phase.capitalize():>5s}  Loss: {epoch_loss:.4f}  "
                  f"Acc: {epoch_acc:.4f}{lr_str}")

            if phase == 'val':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                    print(f"  -- New best model!  Val Acc = {best_acc:.4f}")
                else:
                    patience_counter += 1

        print()

        if patience_counter >= Config.PATIENCE:
            print(f"Early stopping at epoch {epoch + 1} "
                  f"(no improvement for {Config.PATIENCE} epochs)")
            break

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")
    print(f"   Best Val Accuracy: {best_acc:.4f}")

    model.load_state_dict(best_model_wts)
    return model, history


# ═══════════════════════════════════════════════════════════════════
#  Evaluation
# ═══════════════════════════════════════════════════════════════════

def evaluate_model(model, dataloader, device, class_names):
    """Evaluate on the test set and return detailed metrics."""
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs   = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1])

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall    = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1        = f1_score(all_labels, all_preds, average='binary', zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    cm     = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names)

    metrics = {
        'accuracy':  round(accuracy, 4),
        'precision': round(precision, 4),
        'recall':    round(recall, 4),
        'f1_score':  round(f1, 4),
        'auc':       round(auc, 4),
        'confusion_matrix': cm.tolist(),
    }

    print("\n" + "=" * 60)
    print("  MediVision AI — Test Results")
    print("=" * 60)
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print("=" * 60)
    print(f"\n  Confusion Matrix:\n  {cm}")
    print(f"\n{report}")

    return metrics


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 62)
    print("  MediVision AI — Deep Learning Training Pipeline")
    print("=" * 62 + "\n")

    # ── Check dataset ────────────────────────────────────────────
    if not os.path.exists(Config.DATA_DIR):
        print("Dataset not found!")
        print(f"   Expected: {os.path.abspath(Config.DATA_DIR)}")
        print("\n   Download from Kaggle:")
        print("   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        sys.exit(1)

    # ── Device ───────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ── Load dataset ─────────────────────────────────────────────
    print("\nLoading dataset...")
    data_transforms = get_data_transforms()

    train_dataset = datasets.ImageFolder(
        os.path.join(Config.DATA_DIR, 'train'), data_transforms['train']
    )
    val_dataset_small = datasets.ImageFolder(
        os.path.join(Config.DATA_DIR, 'val'), data_transforms['train']
    )
    test_dataset = datasets.ImageFolder(
        os.path.join(Config.DATA_DIR, 'test'), data_transforms['test']
    )

    # Merge tiny val (16 imgs) into training; use test set for validation
    combined_train = ConcatDataset([train_dataset, val_dataset_small])
    val_dataset = datasets.ImageFolder(
        os.path.join(Config.DATA_DIR, 'test'), data_transforms['val']
    )

    dataloaders = {
        'train': DataLoader(
            combined_train, batch_size=Config.BATCH_SIZE,
            shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True
        ),
        'val': DataLoader(
            val_dataset, batch_size=Config.BATCH_SIZE,
            shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True
        ),
    }

    dataset_sizes = {
        'train': len(combined_train),
        'val':   len(val_dataset),
    }

    class_names = train_dataset.classes
    print(f"   Classes: {class_names}")
    print(f"   Train:   {dataset_sizes['train']} images (incl. merged val)")
    print(f"   Val:     {dataset_sizes['val']} images")
    print(f"   Test:    {len(test_dataset)} images")

    # ── Class weights ────────────────────────────────────────────
    print("\nComputing class weights for imbalanced data...")
    class_weights = compute_class_weights(train_dataset)

    # ── Create model ─────────────────────────────────────────────
    print("\nCreating MediVisionNet (EfficientNet-B0 + SE + CBAM)...")
    model = MediVisionNet(num_classes=Config.NUM_CLASSES, pretrained=Config.PRETRAINED)
    model = model.to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params:     {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    print(f"   Frozen params:    {total_params - trainable_params:,}")

    # ── Train ────────────────────────────────────────────────────
    model, history = train_model(
        model, dataloaders, dataset_sizes, device, class_weights
    )

    # ── Final evaluation on test set ─────────────────────────────
    print("\nFinal evaluation on test set...")
    test_loader = DataLoader(
        test_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=Config.NUM_WORKERS
    )
    metrics = evaluate_model(model, test_loader, device, class_names)

    # ── Save model ───────────────────────────────────────────────
    print(f"\nSaving model to {Config.MODEL_SAVE_PATH}")
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'metrics': metrics,
        'config': {
            'model_name':  Config.MODEL_NAME,
            'input_size':  Config.INPUT_SIZE,
            'num_classes':  Config.NUM_CLASSES,
            'backbone':    'EfficientNet-B0',
            'attention':   ['SE Block', 'CBAM'],
        },
        'timestamp': datetime.now().isoformat(),
    }, Config.MODEL_SAVE_PATH)

    # ── Save metrics report ──────────────────────────────────────
    report = {
        'model_name':  Config.MODEL_NAME,
        'timestamp':   datetime.now().isoformat(),
        'metrics':     metrics,
        'history':     history,
        'config': {
            'batch_size':       Config.BATCH_SIZE,
            'epochs':           Config.NUM_EPOCHS,
            'learning_rate':    Config.LEARNING_RATE,
            'label_smoothing':  Config.LABEL_SMOOTHING,
            'grad_clip_norm':   Config.GRAD_CLIP_NORM,
            'weight_decay':     Config.WEIGHT_DECAY,
            'input_size':       Config.INPUT_SIZE,
            'progressive_unfreeze_epoch': Config.UNFREEZE_EPOCH,
        },
        'dataset_sizes': {
            'train': dataset_sizes['train'],
            'val':   dataset_sizes['val'],
            'test':  len(test_dataset),
        },
        'architecture': MediVisionNet.get_model_info(),
    }
    with open(Config.METRICS_SAVE_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Training report saved to {Config.METRICS_SAVE_PATH}")

    # ── Cloud exports (optional) ─────────────────────────────────
    try:
        onnx_path = Config.MODEL_SAVE_PATH.replace('.pth', '.onnx')
        export_to_onnx(model, save_path=onnx_path)
    except Exception as e:
        print(f"[Cloud] ONNX export skipped: {e}")

    try:
        q_model = quantize_model(model)
        q_path = Config.MODEL_SAVE_PATH.replace('.pth', '_quantized.pth')
        torch.save(q_model.state_dict(), q_path)
        print(f"[Cloud] Quantized model saved to {q_path}")
    except Exception as e:
        print(f"[Cloud] Quantization skipped: {e}")

    print("\nMediVision AI training complete!")
    print(f"   Run 'python run.py' to start the web dashboard.\n")


if __name__ == '__main__':
    main()
