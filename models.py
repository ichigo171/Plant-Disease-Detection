"""
Plant Disease Detection — Model Architecture
=============================================
EfficientNet-B0 and MobileNetV2 with transfer learning.
"""

import torch
import torch.nn as nn
from torchvision import models

import config


def create_model(model_name: str = "efficientnet", pretrained: bool = True) -> nn.Module:
    """
    Create a model for plant disease classification.

    Args:
        model_name: 'efficientnet' or 'mobilenet'
        pretrained: Whether to use ImageNet pre-trained weights

    Returns:
        nn.Module: The configured model
    """
    if model_name == "efficientnet":
        model = _build_efficientnet(pretrained)
    elif model_name == "mobilenet":
        model = _build_mobilenet(pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from {config.MODEL_CHOICES}")

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🏗️  Model: {model_name}")
    print(f"   Total params:     {total:>10,}")
    print(f"   Trainable params: {trainable:>10,}")
    print(f"   Frozen params:    {total - trainable:>10,}")

    return model.to(config.DEVICE)


def _build_efficientnet(pretrained: bool) -> nn.Module:
    """Build EfficientNet-B0 with custom classifier head."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # Freeze early layers (features 0-5), fine-tune later layers
    for i, child in enumerate(model.features):
        if i < 5:
            for param in child.parameters():
                param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(512, config.NUM_CLASSES),
    )

    return model


def _build_mobilenet(pretrained: bool) -> nn.Module:
    """Build MobileNetV2 with custom classifier head."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # Freeze early layers (features 0-10), fine-tune later layers
    for i, child in enumerate(model.features):
        if i < 10:
            for param in child.parameters():
                param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(512, config.NUM_CLASSES),
    )

    return model


def load_model(model_name: str) -> nn.Module:
    """Load a trained model from checkpoint."""
    checkpoint_path = config.get_checkpoint_path(model_name)
    model = create_model(model_name, pretrained=False)

    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"   ✅ Loaded checkpoint: {checkpoint_path}")
    if "val_acc" in checkpoint:
        print(f"   📊 Val accuracy: {checkpoint['val_acc']:.2f}%")
    if "epoch" in checkpoint:
        print(f"   📅 Epoch: {checkpoint['epoch']}")

    return model


if __name__ == "__main__":
    print("Testing EfficientNet-B0...")
    eff_model = create_model("efficientnet")
    dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE).to(config.DEVICE)
    out = eff_model(dummy)
    print(f"   Output shape: {out.shape}")  # Should be [1, 23]

    print("\nTesting MobileNetV2...")
    mob_model = create_model("mobilenet")
    out = mob_model(dummy)
    print(f"   Output shape: {out.shape}")  # Should be [1, 23]
