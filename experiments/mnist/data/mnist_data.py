"""
MNIST Data Loading and Group Assignment - Simplified PyTorch Version
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


def load_mnist_data(data_dir="data", validation_size=5000, subset_ratio=0.1):
    """Load MNIST data with subset sampling using torchvision."""

    # Create data directory
    os.makedirs(data_dir, exist_ok=True)

    # Define transforms
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),  # MNIST normalization
        ]
    )

    # Load MNIST datasets
    train_dataset = datasets.MNIST(
        data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        data_dir, train=False, download=True, transform=transform
    )

    # Convert to numpy arrays
    train_images = train_dataset.data.numpy().astype(np.float32) / 255.0
    train_labels = train_dataset.targets.numpy()
    test_images = test_dataset.data.numpy().astype(np.float32) / 255.0
    test_labels = test_dataset.targets.numpy()

    # Add channel dimension to images
    train_images = train_images[:, :, :, np.newaxis]  # (N, H, W, 1)
    test_images = test_images[:, :, :, np.newaxis]  # (N, H, W, 1)

    # Split validation set
    val_size = min(validation_size, len(train_images))
    val_images = train_images[:val_size]
    val_labels = train_labels[:val_size]
    train_images = train_images[val_size:]
    train_labels = train_labels[val_size:]

    # Create subset
    if subset_ratio < 1.0:
        np.random.seed(0)
        n_train = int(len(train_images) * subset_ratio)
        idx = np.random.choice(len(train_images), n_train, replace=False)
        train_images = train_images[idx]
        train_labels = train_labels[idx]

    return train_images, train_labels, val_images, val_labels, test_images, test_labels


class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2)  # NHWC -> NCHW
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def assign_groups(train_labels, num_groups=3):
    """Assign groups based on class preferences."""
    np.random.seed(42)

    # Class-group preference matrix (probabilities must sum to 1)
    preferences = np.array(
        [
            [0.7, 0.2, 0.1],  # digit 0
            [0.7, 0.2, 0.1],  # digit 1
            [0.7, 0.2, 0.1],  # digit 2
            [0.1, 0.7, 0.2],  # digit 3
            [0.1, 0.7, 0.2],  # digit 4
            [0.1, 0.7, 0.2],  # digit 5
            [0.1, 0.7, 0.2],  # digit 6
            [0.1, 0.2, 0.7],  # digit 7
            [0.1, 0.2, 0.7],  # digit 8
            [0.1, 0.2, 0.7],  # digit 9
        ]
    )

    # Assign groups
    group_assignments = np.zeros(len(train_labels), dtype=int)
    for i, label in enumerate(train_labels):
        group_assignments[i] = np.random.choice(num_groups, p=preferences[label])

    # Create group masks
    group_masks = {}
    for g in range(num_groups):
        group_masks[g] = group_assignments == g

    print(f"Group sizes: {[np.sum(group_masks[g]) for g in range(num_groups)]}")
    return group_assignments, group_masks


def create_loaders(
    train_images,
    train_labels,
    val_images,
    val_labels,
    test_images,
    test_labels,
    batch_size=500,
):
    """Create PyTorch DataLoaders."""
    train_dataset = MNISTDataset(train_images, train_labels)
    val_dataset = MNISTDataset(val_images, val_labels)
    test_dataset = MNISTDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
