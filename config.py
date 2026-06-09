"""
Plant Disease Detection — Central Configuration
================================================
All hyperparameters, paths, and class mappings in one place.
"""

import os
import torch

# ──────────────────────────── Paths ────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Create directories if they don't exist
for d in [CHECKPOINT_DIR, RESULTS_DIR, UPLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────── Device ───────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4 if torch.cuda.is_available() else 0
PIN_MEMORY = torch.cuda.is_available()

# ──────────────────────────── Data ─────────────────────────────
IMG_SIZE = 224          # Input size for EfficientNet / MobileNet
BATCH_SIZE = 32         # Fits RTX 3050 4GB VRAM with mixed precision
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────── Training ─────────────────────────
NUM_EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EARLY_STOP_PATIENCE = 7
GRADIENT_ACCUMULATION_STEPS = 2   # Effective batch = 32 × 2 = 64
USE_AMP = True                     # Mixed precision for RTX 3050

# ──────────────────────────── Classes ──────────────────────────
# Auto-detected from dataset folder structure
CLASS_NAMES = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
]) if os.path.exists(DATASET_DIR) else []

NUM_CLASSES = len(CLASS_NAMES)

# Human-friendly class labels
CLASS_LABELS = {
    name: name.replace("___", " — ").replace("_", " ")
    for name in CLASS_NAMES
}

# ──────────────────────────── Model Names ──────────────────────
MODEL_CHOICES = ["efficientnet", "mobilenet"]

def get_checkpoint_path(model_name: str) -> str:
    """Return the checkpoint file path for a given model."""
    return os.path.join(CHECKPOINT_DIR, f"best_{model_name}.pth")

def print_config():
    """Print current configuration."""
    print("=" * 60)
    print("  Plant Disease Detection — Configuration")
    print("=" * 60)
    print(f"  Device         : {DEVICE}")
    print(f"  Dataset        : {DATASET_DIR}")
    print(f"  Classes        : {NUM_CLASSES}")
    print(f"  Image Size     : {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Batch Size     : {BATCH_SIZE} (effective {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS})")
    print(f"  Epochs         : {NUM_EPOCHS}")
    print(f"  Learning Rate  : {LEARNING_RATE}")
    print(f"  Mixed Precision: {USE_AMP}")
    print(f"  Early Stopping : patience={EARLY_STOP_PATIENCE}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
    print(f"\nClass names ({NUM_CLASSES}):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  [{i:2d}] {CLASS_LABELS[name]}")
