#!/usr/bin/env python3
"""
Simplified Fair CNN Training Script
- Creates class imbalance for digit 0 (minority class)
- Uses single constraint to protect minority class
- Multi-stage training: mini-batch -> full dataset -> fixed dual variables
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
from models.cnn_model import FairCNN

# Hyperparameters
NUM_EPOCHS = 100000
INITIAL_PRIMAL_LEARNING_RATE = 0.001
DUAL_LEARNING_RATE = 0.01
BATCH_SIZE = 500
TOLERANCE_EPSILON = 0.01
DECAY_EPOCHS = [10000, 20000]
MINI_BATCH_TO_FULL_DATASET_EPOCH = 20000
ADAM_TO_SGD_EPOCH = 40000
FIXED_DUAL_EPOCHS = 500000
FIXED_DUAL_LR = 0.000001

# Class imbalance parameters
TARGET_CLASS = 0  # Digit 0 as minority class
REDUCTION_FACTOR = 0.2  # Reduce to 20% of original


def get_learning_rate_multiplier(epoch):
    """Learning rate schedule matching TensorFlow original."""
    if epoch < DECAY_EPOCHS[0]:
        return 1.0
    elif epoch < DECAY_EPOCHS[1]:
        return 0.1
    else:
        return 0.01


def create_class_imbalance(
    train_images, train_labels, target_class=0, reduction_factor=0.2
):
    """Create class imbalance by reducing samples of target_class."""
    print(f"Creating class imbalance for digit {target_class}...")

    # Get indices of target class
    target_indices = np.where(train_labels == target_class)[0]
    other_indices = np.where(train_labels != target_class)[0]

    # Calculate how many samples to keep
    original_count = len(target_indices)
    keep_count = int(original_count * reduction_factor)

    # Randomly select samples to keep
    np.random.seed(42)  # For reproducibility
    selected_indices = np.random.choice(target_indices, size=keep_count, replace=False)

    # Combine with other classes
    final_indices = np.concatenate([selected_indices, other_indices])
    np.random.shuffle(final_indices)

    # Create imbalanced dataset
    imbalanced_images = train_images[final_indices]
    imbalanced_labels = train_labels[final_indices]

    print(f"Original {target_class} samples: {original_count}")
    print(f"Reduced {target_class} samples: {keep_count}")
    print(f"Reduction factor: {keep_count/original_count:.2f}")

    return imbalanced_images, imbalanced_labels


def analyze_class_distribution(labels, title="Class Distribution"):
    """Analyze and print class distribution."""
    print(f"\n{title}:")
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)

    for class_id, count in zip(unique, counts):
        percentage = (count / total) * 100
        print(f"  Class {class_id}: {count} samples ({percentage:.1f}%)")

    # Calculate imbalance ratio
    minority_count = counts[0]  # Assuming class 0 is minority
    majority_count = np.max(counts[1:]) if len(counts) > 1 else minority_count
    imbalance_ratio = majority_count / minority_count
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}")


def load_mnist_data():
    """Load MNIST data."""
    print("Loading MNIST data...")

    # Load data (assuming you have the data files)
    train_images = np.load("data_assignments/train_images_imbalanced.npy")
    train_labels = np.load("data_assignments/train_labels_imbalanced.npy")
    val_images = np.load("data_assignments/val_images.npy")
    val_labels = np.load("data_assignments/val_labels.npy")
    test_images = np.load("data_assignments/test_images.npy")
    test_labels = np.load("data_assignments/test_labels.npy")

    # Convert to tensors
    # Data is already in (N, H, W, C) format, convert to (N, C, H, W)
    train_images = torch.FloatTensor(train_images).permute(
        0, 3, 1, 2
    )  # (N, H, W, C) -> (N, C, H, W)
    train_labels = torch.LongTensor(train_labels)
    val_images = torch.FloatTensor(val_images).permute(0, 3, 1, 2)
    val_labels = torch.LongTensor(val_labels)
    test_images = torch.FloatTensor(test_images).permute(0, 3, 1, 2)
    test_labels = torch.LongTensor(test_labels)

    return (
        train_images,
        train_labels,
        val_images,
        val_labels,
        test_images,
        test_labels,
    )


def create_data_loaders(
    train_images, train_labels, val_images, val_labels, test_images, test_labels
):
    """Create data loaders."""
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


def compute_minority_class_loss(outputs, labels, minority_class=0):
    """Compute loss for minority class only."""
    minority_mask = labels == minority_class
    if minority_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device)

    minority_outputs = outputs[minority_mask]
    minority_labels = labels[minority_mask]
    return F.cross_entropy(minority_outputs, minority_labels)


def train_epoch_minibatch(model, train_loader, optimizer, epoch, lr_multiplier=1.0):
    """Mini-batch training."""
    model.train()
    total_loss = 0
    total_samples = 0
    minority_losses = []
    constraints = []
    dual_vars = []

    for batch_idx, (data, labels) in enumerate(train_loader):
        data, labels = data.to(model.mu_minority.device), labels.to(
            model.mu_minority.device
        )

        # Forward pass
        outputs = model(data)
        classification_loss = F.cross_entropy(outputs, labels)
        minority_loss = compute_minority_class_loss(outputs, labels, TARGET_CLASS)

        # Compute constraint: L_minority - L_avg <= epsilon
        constraint = minority_loss - classification_loss - TOLERANCE_EPSILON

        # Compute Lagrangian loss
        lagrangian_loss = classification_loss + model.mu_minority * constraint

        # Backward pass
        optimizer.zero_grad()
        lagrangian_loss.backward()
        optimizer.step()

        # Update dual variable with learning rate decay
        with torch.no_grad():
            current_dual_lr = DUAL_LEARNING_RATE * lr_multiplier
            model.mu_minority += current_dual_lr * constraint
            model.mu_minority.clamp_(0.0, 10.0)

        # Track metrics
        total_loss += lagrangian_loss.item() * len(data)
        total_samples += len(data)
        minority_losses.append(minority_loss.item())
        constraints.append(constraint.item())
        dual_vars.append(model.mu_minority.item())

    avg_loss = total_loss / total_samples
    avg_minority_loss = np.mean(minority_losses)
    avg_constraint = np.mean(constraints)
    avg_dual_var = np.mean(dual_vars)

    return {
        "train_loss": avg_loss,
        "minority_loss": avg_minority_loss,
        "constraint": avg_constraint,
        "dual_var": avg_dual_var,
    }


def train_epoch_fullbatch(
    model, train_images, train_labels, optimizer, lr_multiplier=1.0
):
    """使用原始数据进行 full batch 训练"""
    model.train()

    # 直接使用原始数据
    data = train_images.to(model.mu_minority.device)
    labels = train_labels.to(model.mu_minority.device)

    outputs = model(data)
    classification_loss = F.cross_entropy(outputs, labels)
    minority_loss = compute_minority_class_loss(outputs, labels, TARGET_CLASS)

    constraint = minority_loss - classification_loss - TOLERANCE_EPSILON
    lagrangian_loss = classification_loss + model.mu_minority * constraint

    optimizer.zero_grad()
    lagrangian_loss.backward()
    optimizer.step()

    # Update dual variable
    with torch.no_grad():
        current_dual_lr = DUAL_LEARNING_RATE * lr_multiplier
        model.mu_minority += current_dual_lr * constraint
        model.mu_minority.clamp_(0.0, 10.0)

    return {
        "train_loss": lagrangian_loss.item(),
        "minority_loss": minority_loss.item(),
        "constraint": constraint.item(),
        "dual_var": model.mu_minority.item(),
    }


def train_with_fixed_dual_variables(
    model, train_images, train_labels, optimizer, num_epochs
):
    """Train with fixed dual variables using full batch."""
    print(f"\nStage 2: Training with fixed dual variables for {num_epochs} epochs...")

    # Fix dual variables
    model.mu_minority.requires_grad_(False)
    print(f"Fixed dual variable: μ = {model.mu_minority.item():.6f}")

    history = []
    for epoch in range(num_epochs):
        # Use full batch training
        model.train()
        data = train_images.to(model.mu_minority.device)
        labels = train_labels.to(model.mu_minority.device)

        outputs = model(data)
        classification_loss = F.cross_entropy(outputs, labels)
        minority_loss = compute_minority_class_loss(outputs, labels, TARGET_CLASS)

        # Compute constraint
        constraint = minority_loss - classification_loss - TOLERANCE_EPSILON

        # Compute Lagrangian loss (dual variable is fixed)
        lagrangian_loss = classification_loss + model.mu_minority * constraint

        # Backward pass
        optimizer.zero_grad()
        lagrangian_loss.backward()
        optimizer.step()

        avg_loss = lagrangian_loss.item()

        if epoch % 1000 == 0:
            print(f"  Epoch {epoch}: Loss = {avg_loss:.6f}")

        history.append(avg_loss)

    return history


def save_checkpoint(model, history, filepath, epochs, fixed_epochs, seed):
    """Save model checkpoint."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "history": history,
        "dual_variables": {"mu_minority": model.mu_minority.item()},
        "config": {
            "num_epochs": epochs,
            "fixed_dual_epochs": fixed_epochs,
            "seed": seed,
            "learning_rate": INITIAL_PRIMAL_LEARNING_RATE,
            "dual_lr": DUAL_LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "tolerance_epsilon": TOLERANCE_EPSILON,
            "target_class": TARGET_CLASS,
            "reduction_factor": REDUCTION_FACTOR,
        },
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to: {filepath}")
    print(f"Saved dual variable: μ = {model.mu_minority.item():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--fixed-dual-epochs", type=int, default=FIXED_DUAL_EPOCHS)
    parser.add_argument(
        "--checkpoint", default="checkpoints/simple_fair_model_checkpoint.pth"
    )
    parser.add_argument(
        "--seed", type=int, help="Optional torch initialization and shuffle seed"
    )
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    else:
        args.seed = torch.initial_seed()
    if args.epochs < 1 or args.fixed_dual_epochs < 0:
        parser.error(
            "Expected at least one training epoch and nonnegative fixed-dual epochs."
        )
    """Main training function."""
    print("=" * 60)
    print("Simplified Fair CNN Training")
    print("=" * 60)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist_data()
    )

    # Analyze class distribution
    analyze_class_distribution(train_labels, "Training Data Class Distribution")

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    )

    # Create model
    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=DUAL_LEARNING_RATE,
        tolerance_epsilon=TOLERANCE_EPSILON,
    ).to(device)

    # Print model info
    print(
        f"\nModel created with {sum(p.numel() for p in model.parameters())} parameters"
    )
    print(f"Initial dual variable: μ = {model.mu_minority.item():.6f}")

    # Print training configuration
    print(f"\nTraining Configuration:")
    print(f"  Target class: {TARGET_CLASS} (minority)")
    print(f"  Reduction factor: {REDUCTION_FACTOR}")
    print(f"  Constraint: L_minority - L_avg ≤ {TOLERANCE_EPSILON}")
    print(f"  Dual learning rate: {DUAL_LEARNING_RATE}")
    print(
        f"  Mini-batch to full dataset switch: epoch {MINI_BATCH_TO_FULL_DATASET_EPOCH}"
    )
    print(f"  Adam to SGD switch: epoch {ADAM_TO_SGD_EPOCH}")
    print(f"  Fixed dual training: {args.fixed_dual_epochs} epochs")

    # Stage 1: Primal-dual training
    print(f"\nStage 1: Primal-dual training for {args.epochs} epochs...")

    # Start with Adam optimizer
    optimizer = optim.Adam(
        model.parameters(), lr=INITIAL_PRIMAL_LEARNING_RATE, weight_decay=0.001
    )

    history = []
    for epoch in range(args.epochs):
        # Adjust learning rate
        lr_multiplier = get_learning_rate_multiplier(epoch)
        current_lr = INITIAL_PRIMAL_LEARNING_RATE * lr_multiplier

        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # Train epoch
        if epoch >= MINI_BATCH_TO_FULL_DATASET_EPOCH:
            # Use full batch training with original data
            results = train_epoch_fullbatch(
                model, train_images, train_labels, optimizer, lr_multiplier
            )
        else:
            # Use mini-batch training
            results = train_epoch_minibatch(
                model, train_loader, optimizer, epoch, lr_multiplier
            )

        # Switch to SGD if needed
        if epoch == ADAM_TO_SGD_EPOCH:
            print(f"Switching to SGD optimizer at epoch {epoch}")
            optimizer = optim.SGD(
                model.parameters(), lr=current_lr, momentum=0.9, weight_decay=0.001
            )

        # Print progress
        if epoch % 100 == 0:
            current_dual_lr = DUAL_LEARNING_RATE * lr_multiplier
            print(f"Epoch {epoch}:")
            print(f"  Train Loss: {results['train_loss']:.6f}")
            print(f"  Minority Loss: {results['minority_loss']:.6f}")
            print(f"  Constraint: {results['constraint']:.6f}")
            print(f"  Dual Variable: μ = {results['dual_var']:.6f}")
            print(f"  Primal LR: {current_lr:.6f}")
            print(f"  Dual LR: {current_dual_lr:.6f}")

        history.append({key: float(value) for key, value in results.items()})

    # Stage 2: Fixed dual variables training
    print(f"\nStage 2: Training with fixed dual variables...")

    # Use SGD for fixed dual training
    optimizer = optim.SGD(
        model.parameters(), lr=FIXED_DUAL_LR, momentum=0.9, weight_decay=0.001
    )

    fixed_dual_history = train_with_fixed_dual_variables(
        model, train_images, train_labels, optimizer, args.fixed_dual_epochs
    )

    # Save checkpoint
    checkpoint_path = args.checkpoint
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    save_checkpoint(
        model,
        history + fixed_dual_history,
        checkpoint_path,
        args.epochs,
        args.fixed_dual_epochs,
        args.seed,
    )

    print(f"\nTraining completed!")
    print(f"Final dual variable: μ = {model.mu_minority.item():.6f}")
    print(f"Checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
