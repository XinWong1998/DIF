#!/usr/bin/env python3
"""
Data Preparation Script
- Loads MNIST data
- Creates class imbalance for digit 0
- Saves imbalanced data for training
"""

import numpy as np
import os
from data.mnist_data import load_mnist_data


def load_mnist():
    """Load MNIST data from data directory."""
    print("Loading MNIST data from data/ directory...")

    # Check if imbalanced data already exists
    if os.path.exists("data_assignments/train_images_imbalanced.npy"):
        print("Imbalanced data already exists, loading it...")
        train_images = np.load("data_assignments/train_images_imbalanced.npy")
        train_labels = np.load("data_assignments/train_labels_imbalanced.npy")
        val_images = np.load("data_assignments/val_images.npy")
        val_labels = np.load("data_assignments/val_labels.npy")
        test_images = np.load("data_assignments/test_images.npy")
        test_labels = np.load("data_assignments/test_labels.npy")
    else:
        print("Loading original data from data/ directory...")
        # Load original data from data directory
        train_images, train_labels, val_images, val_labels, test_images, test_labels = (
            load_mnist_data(data_dir="data", validation_size=5000, subset_ratio=0.1)
        )

    return (
        train_images,
        train_labels,
        val_images,
        val_labels,
        test_images,
        test_labels,
    )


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


def save_data(
    train_images, train_labels, val_images, val_labels, test_images, test_labels
):
    """Save data to files."""
    print("Saving data...")

    # Create directory if it doesn't exist
    os.makedirs("data_assignments", exist_ok=True)

    # Save imbalanced training data
    np.save("data_assignments/train_images_imbalanced.npy", train_images)
    np.save("data_assignments/train_labels_imbalanced.npy", train_labels)

    # Save validation and test data (unchanged)
    np.save("data_assignments/val_images.npy", val_images)
    np.save("data_assignments/val_labels.npy", val_labels)
    np.save("data_assignments/test_images.npy", test_images)
    np.save("data_assignments/test_labels.npy", test_labels)

    # Save class counts for analysis
    unique, counts = np.unique(train_labels, return_counts=True)
    class_counts = dict(zip(unique, counts))
    np.save("data_assignments/class_counts.npy", class_counts)

    print("Data saved successfully!")


def main():
    """Main function."""
    print("=" * 60)
    print("Preparing Imbalanced Data")
    print("=" * 60)

    # Load data
    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist()
    )

    # Check if data is already imbalanced
    if os.path.exists("data_assignments/train_images_imbalanced.npy"):
        print("Data is already imbalanced. Analyzing current distribution...")
        analyze_class_distribution(train_labels, "Current Imbalanced Training Data")
        print("\nData preparation completed! (Data already exists)")
    else:
        # Analyze original distribution
        analyze_class_distribution(train_labels, "Original Training Data")

        # Create class imbalance
        imbalanced_images, imbalanced_labels = create_class_imbalance(
            train_images, train_labels, target_class=0, reduction_factor=0.2
        )

        # Analyze imbalanced distribution
        analyze_class_distribution(imbalanced_labels, "Imbalanced Training Data")

        # Save data
        save_data(
            imbalanced_images,
            imbalanced_labels,
            val_images,
            val_labels,
            test_images,
            test_labels,
        )

        print("\nData preparation completed!")


if __name__ == "__main__":
    main()
