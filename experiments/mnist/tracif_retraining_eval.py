#!/usr/bin/env python3
"""
Evaluate how removing the most influential TracIF samples affects a target test loss.

Usage example:
    python tracif_retraining_eval.py \
        --checkpoint checkpoints/tracif_fair_model_checkpoint.pth \
        --topk-file tracif_top500.npz \
        --remove-top-k 100 \
        --retrain-epochs 30000 \
        --test-id 2488
"""
# python tracif_retraining_eval.py \
#   --checkpoint checkpoints/tracif_fair_model_checkpoint.pth \
#   --topk-file tracif_top500.npz \
#   --remove-top-k 100 \
#   --retrain-epochs 30000 \
#   --test-id 2488

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from models.cnn_model import FairCNN
from checkpoint_io import load_checkpoint_file


def load_mnist_data():
    train_images = np.load("data_assignments/train_images_imbalanced.npy")
    train_labels = np.load("data_assignments/train_labels_imbalanced.npy")
    val_images = np.load("data_assignments/val_images.npy")
    val_labels = np.load("data_assignments/val_labels.npy")
    test_images = np.load("data_assignments/test_images.npy")
    test_labels = np.load("data_assignments/test_labels.npy")

    train_images = torch.FloatTensor(train_images).permute(0, 3, 1, 2)
    train_labels = torch.LongTensor(train_labels)
    val_images = torch.FloatTensor(val_images).permute(0, 3, 1, 2)
    val_labels = torch.LongTensor(val_labels)
    test_images = torch.FloatTensor(test_images).permute(0, 3, 1, 2)
    test_labels = torch.LongTensor(test_labels)

    return train_images, train_labels, val_images, val_labels, test_images, test_labels


def compute_minority_class_loss(outputs, labels, minority_class):
    minority_mask = labels == minority_class
    if minority_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device)
    minority_outputs = outputs[minority_mask]
    minority_labels = labels[minority_mask]
    return F.cross_entropy(minority_outputs, minority_labels)


def compute_lagrangian_loss(model, outputs, labels, target_class, tolerance_epsilon):
    classification_loss = F.cross_entropy(outputs, labels)
    minority_loss = compute_minority_class_loss(outputs, labels, target_class)
    constraint = minority_loss - classification_loss - tolerance_epsilon
    lagrangian_loss = classification_loss + model.mu_minority * constraint
    return lagrangian_loss, classification_loss, minority_loss, constraint


def load_model_from_checkpoint(checkpoint_path, device, tolerance_epsilon):
    checkpoint = load_checkpoint_file(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    target_class = config.get("target_class", 0)
    tolerance = config.get("tolerance_epsilon", tolerance_epsilon)

    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=config.get("dual_lr", 0.01),
        tolerance_epsilon=tolerance,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if "dual_variables" in checkpoint and "mu_minority" in checkpoint["dual_variables"]:
        model.mu_minority.data = torch.tensor(
            checkpoint["dual_variables"]["mu_minority"], device=device
        )

    return model, target_class, tolerance


def evaluate_test_sample(
    model, test_images, test_labels, test_id, device, target_class, tolerance
):
    model.eval()
    with torch.no_grad():
        sample = test_images[test_id : test_id + 1].to(device)
        label = test_labels[test_id : test_id + 1].to(device)
        outputs = model(sample)
        classification_loss = F.cross_entropy(outputs, label).item()
        minority_loss = compute_minority_class_loss(outputs, label, target_class).item()
        constraint = minority_loss - classification_loss - tolerance
        lagrangian_loss = classification_loss + model.mu_minority.item() * constraint
    return classification_loss, lagrangian_loss


def retrain_after_removal(
    model,
    remaining_images,
    remaining_labels,
    device,
    target_class,
    tolerance,
    num_epochs,
    lr=1e-4,
    momentum=0.9,
):
    retrained_model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=0.0,
        tolerance_epsilon=tolerance,
    ).to(device)

    retrained_model.load_state_dict(model.state_dict())
    retrained_model.mu_minority.data = model.mu_minority.data.clone()
    retrained_model.mu_minority.requires_grad_(False)

    optimizer = torch.optim.SGD(
        retrained_model.parameters(), lr=lr, momentum=momentum, weight_decay=0.001
    )

    retrained_model.train()
    data = remaining_images.to(device)
    labels = remaining_labels.to(device)

    for epoch in range(num_epochs):
        outputs = retrained_model(data)
        lagrangian_loss, classification_loss, minority_loss, constraint = (
            compute_lagrangian_loss(
                retrained_model, outputs, labels, target_class, tolerance
            )
        )
        optimizer.zero_grad()
        lagrangian_loss.backward()
        optimizer.step()

        if epoch % max(1, num_epochs // 6) == 0:
            print(
                f"[Retrain] Epoch {epoch}/{num_epochs}: "
                f"Lagrangian={lagrangian_loss.item():.6f}, "
                f"Class={classification_loss.item():.6f}, "
                f"Constraint={constraint.item():.6f}"
            )

    return retrained_model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate test loss change after removing TracIF top-k samples"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/fair_model_checkpoint_tracif.pth",
        help="Checkpoint path for the trained FairCNN",
    )
    parser.add_argument(
        "--topk-file",
        type=str,
        default="tracif_top500.npz",
        help="NPZ file containing sample_indices (sorted by influence)",
    )
    parser.add_argument(
        "--remove-top-k",
        type=int,
        default=100,
        help="Number of top influence samples to remove",
    )
    parser.add_argument(
        "--retrain-epochs",
        type=int,
        default=30000,
        help="Number of full-batch retraining epochs after removal",
    )
    parser.add_argument(
        "--retrain-lr", type=float, default=1e-4, help="Learning rate for retraining"
    )
    parser.add_argument(
        "--test-id", type=int, default=2488, help="Target test sample ID to evaluate"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    print("=" * 60)
    print("TracIF Top-K Removal Retraining Evaluation")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Top-k file: {args.topk_file}")
    print(f"Removing top-{args.remove_top_k} samples")

    train_images, train_labels, _, _, test_images, test_labels = load_mnist_data()
    model, target_class, tolerance = load_model_from_checkpoint(
        args.checkpoint, device, tolerance_epsilon=0.01
    )

    original_class_loss, original_lagrangian_loss = evaluate_test_sample(
        model, test_images, test_labels, args.test_id, device, target_class, tolerance
    )
    print(f"\nOriginal test sample {args.test_id} losses:")
    print(f"  Classification: {original_class_loss:.6f}")
    print(f"  Lagrangian:     {original_lagrangian_loss:.6f}")

    if not os.path.exists(args.topk_file):
        raise FileNotFoundError(f"Top-k influence file not found: {args.topk_file}")

    tracif_data = np.load(args.topk_file)
    if "sample_indices" not in tracif_data:
        raise KeyError("NPZ file must contain 'sample_indices'")

    sorted_indices = tracif_data["sample_indices"]
    remove_top_k = min(args.remove_top_k, len(sorted_indices))
    remove_indices = sorted_indices[:remove_top_k].astype(int)
    print(f"Removing indices (first 10 shown): {remove_indices[:10]}")

    mask = torch.ones(len(train_images), dtype=bool)
    mask[remove_indices] = False
    remaining_images = train_images[mask]
    remaining_labels = train_labels[mask]
    print(
        f"Remaining training samples: {len(remaining_images)} (removed {remove_top_k})"
    )

    retrained_model = retrain_after_removal(
        model,
        remaining_images,
        remaining_labels,
        device,
        target_class,
        tolerance,
        args.retrain_epochs,
        lr=args.retrain_lr,
    )

    retrained_class_loss, retrained_lagrangian_loss = evaluate_test_sample(
        retrained_model,
        test_images,
        test_labels,
        args.test_id,
        device,
        target_class,
        tolerance,
    )

    print("\nRetrained test sample losses:")
    print(f"  Classification: {retrained_class_loss:.6f}")
    print(f"  Lagrangian:     {retrained_lagrangian_loss:.6f}")

    print("\nLoss changes (retrained - original):")
    print(f"  Classification change: {retrained_class_loss - original_class_loss:.6f}")
    print(
        f"  Lagrangian change:     {retrained_lagrangian_loss - original_lagrangian_loss:.6f}"
    )


if __name__ == "__main__":
    main()
