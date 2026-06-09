"""
Plant Disease Detection — Evaluation
=====================================
Test set evaluation with detailed metrics and visualizations.
"""

import argparse
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

import config
from data_loader import create_data_loaders
from models import load_model
from utils import plot_confusion_matrix, plot_class_accuracy


def evaluate(model_name: str = "efficientnet"):
    """Run full evaluation on the test set."""
    print("\n" + "=" * 60)
    print(f"  🔍 Evaluating {model_name} on Test Set")
    print("=" * 60)

    # Data
    _, _, test_loader, _ = create_data_loaders()

    # Load best model
    model = load_model(model_name)
    model.eval()

    all_preds = []
    all_labels = []

    print("\n🧪 Running inference on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(config.DEVICE, non_blocking=True)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    overall_acc = accuracy_score(all_labels, all_preds) * 100
    print(f"\n📊 Overall Test Accuracy: {overall_acc:.2f}%")

    # Classification report
    print(f"\n{'─' * 60}")
    print("Classification Report:")
    print("─" * 60)

    short_names = [n.replace("___", " — ").replace("_", " ") for n in config.CLASS_NAMES]
    report = classification_report(
        all_labels, all_preds,
        target_names=short_names,
        digits=3,
    )
    print(report)

    # Save report to file
    report_path = f"{config.RESULTS_DIR}/{model_name}_classification_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Overall Accuracy: {overall_acc:.2f}%\n\n")
        f.write(report)
    print(f"   📄 Saved report: {report_path}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, config.CLASS_NAMES, model_name)

    # Per-class accuracy
    class_acc = {}
    for i, name in enumerate(config.CLASS_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            acc = (all_preds[mask] == i).mean() * 100
            class_acc[name] = acc

    plot_class_accuracy(class_acc, model_name)

    # Show worst performing classes
    sorted_acc = sorted(class_acc.items(), key=lambda x: x[1])
    print(f"\n⚠️  Weakest Classes:")
    for name, acc in sorted_acc[:5]:
        label = name.replace("___", " — ").replace("_", " ")
        print(f"   {label}: {acc:.1f}%")

    print(f"\n✅ Best Classes:")
    for name, acc in sorted_acc[-5:]:
        label = name.replace("___", " — ").replace("_", " ")
        print(f"   {label}: {acc:.1f}%")

    print(f"\n{'=' * 60}")
    print(f"  Evaluation complete. Results saved to: {config.RESULTS_DIR}")
    print(f"{'=' * 60}\n")

    return overall_acc, class_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Plant Disease Detection Model")
    parser.add_argument(
        "--model", type=str, default="efficientnet",
        choices=config.MODEL_CHOICES,
        help="Model to evaluate (default: efficientnet)"
    )
    args = parser.parse_args()

    evaluate(args.model)
