"""
Plant Disease Detection — Utilities
====================================
Plotting, Grad-CAM, and inference helpers.
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import transforms

import config


# ──────────────────────────── Training Plots ───────────────────

def plot_training_history(history: dict, model_name: str):
    """Plot loss and accuracy curves from training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#2ecc71", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "s-", label="Val Loss", color="#e74c3c", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} — Loss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "o-", label="Train Acc", color="#2ecc71", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "s-", label="Val Acc", color="#3498db", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{model_name} — Accuracy Curves")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.RESULTS_DIR, f"{model_name}_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📈 Saved training curves: {path}")


def plot_confusion_matrix(cm, class_names: list, model_name: str):
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(16, 14))

    # Shorten class names for readability
    short_names = [n.replace("___", "\n").replace("_", " ") for n in class_names]

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=short_names, yticklabels=short_names,
        ax=ax, linewidths=0.5,
        annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)

    plt.tight_layout()
    path = os.path.join(config.RESULTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved confusion matrix: {path}")


def plot_class_accuracy(class_acc: dict, model_name: str):
    """Plot per-class accuracy as a horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(12, 10))

    names = list(class_acc.keys())
    accs = list(class_acc.values())
    short_names = [n.replace("___", " — ").replace("_", " ") for n in names]

    colors = ["#2ecc71" if a >= 90 else "#f39c12" if a >= 75 else "#e74c3c" for a in accs]

    bars = ax.barh(short_names, accs, color=colors, edgecolor="white", height=0.7)
    ax.set_xlabel("Accuracy (%)", fontsize=12)
    ax.set_title(f"{model_name} — Per-Class Accuracy", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 105)
    ax.axvline(x=90, color="gray", linestyle="--", alpha=0.5, label="90% threshold")
    ax.legend()

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{acc:.1f}%", va="center", fontsize=8)

    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(config.RESULTS_DIR, f"{model_name}_class_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved class accuracy chart: {path}")


# ──────────────────────────── Inference ────────────────────────

def preprocess_image(image_path: str) -> torch.Tensor:
    """Preprocess a single image for inference."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)  # Add batch dimension


def predict_image(model, image_path: str, top_k: int = 5) -> list:
    """
    Run inference on a single image.

    Returns:
        list of dict: [{class_name, label, confidence}, ...]
    """
    model.eval()
    image_tensor = preprocess_image(image_path).to(config.DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)

    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        class_name = config.CLASS_NAMES[idx.item()]
        results.append({
            "class_name": class_name,
            "label": config.CLASS_LABELS[class_name],
            "confidence": round(prob.item() * 100, 2),
        })

    return results


# ──────────────────────────── Grad-CAM ─────────────────────────

class GradCAM:
    """Gradient-weighted Class Activation Mapping for visualization."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, class_idx=None):
        """Generate Grad-CAM heatmap."""
        self.model.eval()
        output = self.model(image_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward()

        # Pool gradients across spatial dims
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def generate_gradcam(model, image_path: str, model_name: str = "efficientnet"):
    """Generate and save a Grad-CAM overlay for an image."""
    import cv2

    # Get the target layer
    if model_name == "efficientnet":
        target_layer = model.features[-1]
    else:  # mobilenet
        target_layer = model.features[-1]

    grad_cam = GradCAM(model, target_layer)

    # Preprocess
    image_tensor = preprocess_image(image_path).to(config.DEVICE)
    image_tensor.requires_grad = True

    # Generate CAM
    cam = grad_cam.generate(image_tensor)

    # Load original image
    orig = np.array(Image.open(image_path).convert("RGB").resize((config.IMG_SIZE, config.IMG_SIZE)))

    # Resize CAM to image size
    cam_resized = cv2.resize(cam, (config.IMG_SIZE, config.IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Overlay
    overlay = np.uint8(0.6 * orig + 0.4 * heatmap)

    return overlay
