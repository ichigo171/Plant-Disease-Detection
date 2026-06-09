"""
Plant Disease Detection — Training Pipeline
============================================
GPU-optimized training with mixed precision, early stopping, and checkpointing.
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

import config
from data_loader import create_data_loaders
from models import create_model
from utils import plot_training_history


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch, num_epochs):
    """Train for one epoch with mixed precision and gradient accumulation."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs} [Train]",
                bar_format="{l_bar}{bar:30}{r_bar}")

    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(config.DEVICE, non_blocking=True)
        labels = labels.to(config.DEVICE, non_blocking=True)

        # Mixed precision forward pass
        with autocast(enabled=config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS

        # Backward pass
        scaler.scale(loss).backward()

        # Gradient accumulation
        if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Metrics
        running_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update progress bar
        pbar.set_postfix({
            "loss": f"{running_loss / (batch_idx + 1):.4f}",
            "acc": f"{100.0 * correct / total:.1f}%",
        })

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, epoch, num_epochs):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs} [Val]  ",
                bar_format="{l_bar}{bar:30}{r_bar}")

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(config.DEVICE, non_blocking=True)
        labels = labels.to(config.DEVICE, non_blocking=True)

        with autocast(enabled=config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            "loss": f"{running_loss / (batch_idx + 1):.4f}",
            "acc": f"{100.0 * correct / total:.1f}%",
        })

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def train(model_name: str = "efficientnet"):
    """Full training pipeline."""
    print("\n" + "=" * 60)
    print(f"  🌿 Plant Disease Detection — Training ({model_name})")
    print("=" * 60)
    config.print_config()

    # Data
    train_loader, val_loader, test_loader, class_weights = create_data_loaders()

    # Model
    model = create_model(model_name, pretrained=True)

    # Loss with label smoothing and class weights
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.LABEL_SMOOTHING
    )

    # Optimizer — only train unfrozen parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6
    )

    # Mixed precision scaler
    scaler = GradScaler(enabled=config.USE_AMP)

    # Early stopping
    early_stopping = EarlyStopping(patience=config.EARLY_STOP_PATIENCE)

    # Training history
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }

    best_val_acc = 0.0
    checkpoint_path = config.get_checkpoint_path(model_name)
    start_time = time.time()

    print(f"\n🚀 Starting training for {config.NUM_EPOCHS} epochs...\n")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch, config.NUM_EPOCHS
        )

        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, epoch, config.NUM_EPOCHS
        )

        # Scheduler step
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start

        # Summary
        print(f"\n{'─' * 60}")
        print(f"  Epoch {epoch}/{config.NUM_EPOCHS} — {epoch_time:.1f}s")
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.2f}%")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.2f}%")
        print(f"  LR:    {current_lr:.2e}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": config.CLASS_NAMES,
            }, checkpoint_path)
            print(f"  💾 Saved best model (val_acc={val_acc:.2f}%)")

        # Early stopping
        if early_stopping(val_loss):
            print(f"\n  ⏹️  Early stopping at epoch {epoch} (patience={config.EARLY_STOP_PATIENCE})")
            break

        print(f"{'─' * 60}\n")

    total_time = time.time() - start_time

    # Final summary
    print("\n" + "=" * 60)
    print(f"  ✅ Training Complete — {model_name}")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"  Total Time: {total_time / 60:.1f} minutes")
    print(f"  Checkpoint: {checkpoint_path}")
    print("=" * 60)

    # Plot training curves
    plot_training_history(history, model_name)

    return history, best_val_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Plant Disease Detection Model")
    parser.add_argument(
        "--model", type=str, default="efficientnet",
        choices=config.MODEL_CHOICES,
        help="Model architecture (default: efficientnet)"
    )
    args = parser.parse_args()

    train(args.model)
