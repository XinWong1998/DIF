#!/usr/bin/env python3
"""
Load Checkpoint Script
- Loads trained model from checkpoint
- Loads data from data_assignments/
- Restores dual variables and training configuration
- Performs evaluation and sanity check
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
from checkpoint_io import load_checkpoint_file

# Hyperparameters (should match training script)
TARGET_CLASS = 0  # Digit 0 as minority class
BATCH_SIZE = 500
TOLERANCE_EPSILON = 0.01


def load_mnist_data():
    """Load MNIST data from data_assignments/."""
    print("Loading MNIST data from data_assignments/...")

    # Load data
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


def load_model_from_checkpoint(checkpoint_path):
    """Load model from checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")

    # Load checkpoint
    checkpoint = load_checkpoint_file(
        checkpoint_path, map_location="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Extract configuration
    config = checkpoint["config"]
    dual_variables = checkpoint["dual_variables"]
    history = checkpoint.get("history", [])

    print(f"Loaded configuration:")
    print(f"  Target class: {config['target_class']}")
    print(f"  Reduction factor: {config['reduction_factor']}")
    print(f"  Tolerance epsilon: {config['tolerance_epsilon']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Dual learning rate: {config['dual_lr']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Training epochs: {config['num_epochs']}")

    print(f"Loaded dual variables:")
    print(f"  μ_minority: {dual_variables['mu_minority']:.6f}")

    # Create model with same architecture
    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=config["dual_lr"],
        tolerance_epsilon=config["tolerance_epsilon"],
    )

    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])

    # Restore dual variables
    model.mu_minority.data = torch.tensor(
        dual_variables["mu_minority"], device=model.mu_minority.device
    )

    print(f"Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Current dual variable: μ = {model.mu_minority.item():.6f}")

    return model, config, dual_variables, history


def evaluate_model(model, test_loader, device):
    """Evaluate model on test set."""
    model.eval()
    total_loss = 0
    total_samples = 0
    correct = 0
    minority_losses = []
    constraints = []

    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)

            outputs = model(data)
            classification_loss = F.cross_entropy(outputs, labels)
            minority_loss = compute_minority_class_loss(outputs, labels, TARGET_CLASS)

            # Compute constraint
            constraint = minority_loss - classification_loss - TOLERANCE_EPSILON

            # Compute Lagrangian loss
            lagrangian_loss = classification_loss + model.mu_minority * constraint

            # Track metrics
            total_loss += lagrangian_loss.item() * len(data)
            total_samples += len(data)
            minority_losses.append(minority_loss.item())
            constraints.append(constraint.item())

            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    avg_minority_loss = np.mean(minority_losses)
    avg_constraint = np.mean(constraints)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "minority_loss": avg_minority_loss,
        "constraint": avg_constraint,
        "dual_var": model.mu_minority.item(),
    }


def sanity_check_convergence(
    model,
    train_images,
    train_labels,
    test_loader,
    device,
    num_epochs=30000,
    target_test_id=2488,
):
    """Perform sanity check by continuing training with fixed dual variables, SGD, and full dataset."""
    print(f"\nPerforming sanity check: continuing training for {num_epochs} epochs...")
    print("  - Fixed dual variables")
    print("  - Using SGD optimizer")
    print("  - Using full dataset training (direct data)")
    print(f"  - Monitoring test sample ID={target_test_id}")

    # Fix dual variables (as in Stage 2)
    model.mu_minority.requires_grad_(False)
    print(f"Fixed dual variable: μ = {model.mu_minority.item():.6f}")

    # Use SGD optimizer with learning rate decay (similar to cnn_findweightsdiffloss_arxiv.py)
    # Initial learning rate: 0.0001, decay epochs: [10000, 20000] -> [0.1, 0.01]
    initial_lr = 0.0001
    optimizer = optim.SGD(
        model.parameters(), lr=initial_lr, momentum=0.9, weight_decay=0.001
    )

    # Learning rate decay scheduler (similar to cnn_findweightsdiffloss_arxiv.py)
    def get_lr_multiplier(epoch):
        if epoch < 10000:
            return 1.0
        elif epoch < 20000:
            return 0.1
        else:
            return 0.01

    # Get the target test sample
    target_sample = None
    target_label = None
    test_id = 0

    print(f"Locating test sample ID={target_test_id}...")
    for data, labels in test_loader:
        for i in range(len(data)):
            if test_id == target_test_id:
                target_sample = data[i : i + 1].to(device)  # Keep batch dimension
                target_label = labels[i : i + 1].to(device)
                print(f"Found target sample: ID={test_id}, Label={target_label.item()}")
                break
            test_id += 1
        if target_sample is not None:
            break

    if target_sample is None:
        print(f"Warning: Test sample ID={target_test_id} not found!")
        return 0.0

    initial_loss = None
    final_loss = None
    target_losses = []

    for epoch in range(num_epochs):
        model.train()

        # Apply learning rate decay
        lr_multiplier = get_lr_multiplier(epoch)
        for param_group in optimizer.param_groups:
            param_group["lr"] = initial_lr * lr_multiplier

        # Direct full batch training using original data
        data = train_images.to(device)
        labels = train_labels.to(device)

        # Forward pass on full dataset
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

        # Evaluate on target test sample
        model.eval()
        with torch.no_grad():
            target_outputs = model(target_sample)
            target_classification_loss = F.cross_entropy(target_outputs, target_label)
            target_minority_loss = compute_minority_class_loss(
                target_outputs, target_label, TARGET_CLASS
            )
            target_constraint = (
                target_minority_loss - target_classification_loss - TOLERANCE_EPSILON
            )
            target_lagrangian_loss = (
                target_classification_loss + model.mu_minority * target_constraint
            )
            target_losses.append(target_lagrangian_loss.item())

        model.train()

        if epoch == 0:
            initial_loss = avg_loss
        if epoch == num_epochs - 1:
            final_loss = avg_loss

    # Check convergence
    loss_change = abs(final_loss - initial_loss)
    target_loss_change = abs(target_losses[-1] - target_losses[0])

    print(f"\nSanity check results:")
    print(f"  Training - Initial loss: {initial_loss:.6f}")
    print(f"  Training - Final loss: {final_loss:.6f}")
    print(f"  Training - Loss change: {loss_change:.6f}")
    print(f"  Test ID={target_test_id} - Initial loss: {target_losses[0]:.6f}")
    print(f"  Test ID={target_test_id} - Final loss: {target_losses[-1]:.6f}")
    print(f"  Test ID={target_test_id} - Loss change: {target_loss_change:.6f}")

    if loss_change < 0.001:
        print("  ✓ Model appears to be converged (training loss change < 0.001)")
    else:
        print("  ⚠ Model may not be fully converged (training loss change >= 0.001)")

    return loss_change


def find_lowest_confidence_samples(model, test_loader, device, num_samples=20):
    """Find samples with lowest confidence."""
    print(f"\nFinding {num_samples} lowest confidence samples...")

    model.eval()
    all_confidences = []
    all_predictions = []
    all_labels = []
    all_data = []
    all_test_ids = []  # Track test IDs

    test_id = 0  # Global test ID counter
    with torch.no_grad():
        for batch_idx, (data, labels) in enumerate(test_loader):
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)

            # Get confidence (max probability)
            probabilities = F.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probabilities, 1)

            # Create test IDs for this batch
            batch_test_ids = list(range(test_id, test_id + len(data)))
            test_id += len(data)

            all_confidences.extend(confidences.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_data.extend(data.cpu().numpy())
            all_test_ids.extend(batch_test_ids)

    # Convert to numpy arrays
    all_confidences = np.array(all_confidences)
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_test_ids = np.array(all_test_ids)

    # Find lowest confidence samples
    lowest_indices = np.argsort(all_confidences)[:num_samples]

    print(f"Lowest confidence samples:")
    for i, idx in enumerate(lowest_indices):
        confidence = all_confidences[idx]
        prediction = all_predictions[idx]
        true_label = all_labels[idx]
        test_id = all_test_ids[idx]
        correct = "✓" if prediction == true_label else "✗"

        print(
            f"  Sample {i+1:2d}: Test ID={test_id:4d}, Confidence={confidence:.4f}, "
            f"Predicted={prediction}, True={true_label} {correct}"
        )

    return lowest_indices, all_confidences[lowest_indices], all_test_ids[lowest_indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="checkpoints/simple_fair_model_checkpoint.pth"
    )
    parser.add_argument(
        "--epochs", type=int, default=10000, help="Full-data sanity check length"
    )
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Exit before any optimizer updates"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    print("=" * 60)
    print("Load Checkpoint and Evaluate Model")
    print("=" * 60)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist_data()
    )

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    )

    # Load model from checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint file not found: {checkpoint_path}")
        raise SystemExit("Please run the training script first.")

    model, config, dual_variables, history = load_model_from_checkpoint(checkpoint_path)
    model = model.to(device)

    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    test_results = evaluate_model(model, test_loader, device)

    print(f"Test Results:")
    print(f"  Loss: {test_results['loss']:.6f}")
    print(f"  Accuracy: {test_results['accuracy']:.4f}")
    print(f"  Minority Loss: {test_results['minority_loss']:.6f}")
    print(f"  Constraint: {test_results['constraint']:.6f}")
    print(f"  Dual Variable: μ = {test_results['dual_var']:.6f}")

    model.eval()
    with torch.no_grad():
        target = test_labels[2488:2489].to(device)
        logits = model(test_images[2488:2489].to(device))
        loss = F.cross_entropy(logits, target).item()
        print(
            f"Test 2488: label={target.item()}, prediction={logits.argmax(1).item()}, loss={loss:.7f}"
        )
    if args.evaluate_only:
        return

    # Sanity check
    loss_change = sanity_check_convergence(
        model,
        train_images,
        train_labels,
        test_loader,
        device,
        num_epochs=args.epochs,
        target_test_id=2488,
    )

    # Find lowest confidence samples
    lowest_indices, lowest_confidences, lowest_test_ids = (
        find_lowest_confidence_samples(model, test_loader, device, num_samples=20)
    )

    print(f"\nSummary:")
    print(f"  Model loaded successfully from checkpoint")
    print(f"  Dual variable restored: μ = {model.mu_minority.item():.6f}")
    print(f"  Test accuracy: {test_results['accuracy']:.4f}")
    print(f"  Constraint violation: {test_results['constraint']:.6f}")
    print(
        f"  Convergence check: {'Converged' if loss_change < 0.001 else 'Not fully converged'}"
    )


if __name__ == "__main__":
    main()
