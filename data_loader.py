"""
Plant Disease Detection — Data Pipeline
========================================
Handles dataset loading, stratified splitting, and augmentation.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from collections import Counter

import config


class PlantDiseaseDataset(Dataset):
    """Custom dataset for plant disease images organized in class subfolders."""

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []   # (image_path, class_index)
        self.classes = config.CLASS_NAMES

        for class_idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((
                        os.path.join(class_dir, img_name),
                        class_idx
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_labels(self):
        """Return all labels for stratified splitting."""
        return [s[1] for s in self.samples]


# ──────────────────────────── Transforms ───────────────────────

def get_train_transforms():
    """Training transforms with augmentation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.1
        ),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        transforms.RandomErasing(p=0.1),
    ])


def get_val_transforms():
    """Validation/test transforms — no augmentation."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


# ──────────────────────────── Loaders ──────────────────────────

def create_data_loaders():
    """
    Create train, validation, and test DataLoaders with stratified split.

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_weights)
    """
    print("\n📂 Loading dataset...")

    # Load full dataset (transforms applied later via Subset wrappers)
    full_dataset = PlantDiseaseDataset(config.DATASET_DIR)
    labels = full_dataset.get_labels()
    total = len(labels)
    print(f"   Total images: {total}")

    # Class distribution
    dist = Counter(labels)
    print(f"   Classes: {len(dist)}")
    for cls_idx in sorted(dist.keys()):
        name = config.CLASS_NAMES[cls_idx]
        count = dist[cls_idx]
        bar = "█" * (count // 50)
        print(f"   [{cls_idx:2d}] {name:<45s} {count:5d} {bar}")

    # Stratified split: 80% train, 10% val, 10% test
    indices = list(range(total))
    train_idx, temp_idx = train_test_split(
        indices, test_size=(1 - config.TRAIN_RATIO),
        stratify=labels, random_state=config.RANDOM_SEED
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5,
        stratify=temp_labels, random_state=config.RANDOM_SEED
    )

    print(f"\n   Split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    # Compute class weights for imbalanced data
    train_labels = [labels[i] for i in train_idx]
    class_counts = Counter(train_labels)
    total_train = len(train_labels)
    class_weights = torch.tensor([
        total_train / (len(class_counts) * class_counts[i])
        for i in range(config.NUM_CLASSES)
    ], dtype=torch.float32).to(config.DEVICE)

    # Create subset datasets with appropriate transforms
    train_dataset = TransformSubset(full_dataset, train_idx, get_train_transforms())
    val_dataset = TransformSubset(full_dataset, val_idx, get_val_transforms())
    test_dataset = TransformSubset(full_dataset, test_idx, get_val_transforms())

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    print("   ✅ Data loaders ready!\n")
    return train_loader, val_loader, test_loader, class_weights


class TransformSubset(Dataset):
    """Wraps a Subset with a specific transform (train vs val)."""

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path, label = self.dataset.samples[self.indices[idx]]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


if __name__ == "__main__":
    train_loader, val_loader, test_loader, weights = create_data_loaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    # Verify a batch
    images, labels = next(iter(train_loader))
    print(f"\nSample batch: images={images.shape}, labels={labels.shape}")
    print(f"Label range: {labels.min().item()} — {labels.max().item()}")
