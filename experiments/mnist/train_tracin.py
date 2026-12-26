#!/usr/bin/env python3
"""
Train FairCNN (same recipe as train.py) while collecting TracIF checkpoints,
then compute TracIF scores for all training samples and save the top-K IDs.
"""

import argparse
import json
import os
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_model import FairCNN
from checkpoint_io import load_checkpoint_file


# --- Default hyperparameters copied from train.py ---
DEFAULT_STAGE1_EPOCHS = 100000
INITIAL_PRIMAL_LEARNING_RATE = 0.001
DUAL_LEARNING_RATE = 0.01
BATCH_SIZE = 500
TOLERANCE_EPSILON = 0.01
DECAY_EPOCHS = [10000, 20000]
MINI_BATCH_TO_FULL_DATASET_EPOCH = 20000
ADAM_TO_SGD_EPOCH = 40000
DEFAULT_FIXED_DUAL_EPOCHS = 50000
FIXED_DUAL_LR = 0.000001
TARGET_CLASS = 0
REDUCTION_FACTOR = 0.2


def freeze_dual_variable(model: FairCNN):
    """
    Ensure the dual variable stays fixed (no gradient / updates), matching the
    retraining procedure used in rank_dif.py.
    """
    if hasattr(model, "mu_minority"):
        model.mu_minority.requires_grad_(False)


def get_learning_rate_multiplier(epoch: int) -> float:
    if epoch < DECAY_EPOCHS[0]:
        return 1.0
    elif epoch < DECAY_EPOCHS[1]:
        return 0.1
    else:
        return 0.01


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


def filter_training_data(train_images, train_labels, remove_indices):
    mask = torch.ones(len(train_images), dtype=torch.bool)
    mask[remove_indices] = False
    return train_images[mask], train_labels[mask]


def load_model_from_checkpoint(checkpoint_path, device):
    checkpoint = load_checkpoint_file(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    target_class = config.get("target_class", TARGET_CLASS)
    tolerance = config.get("tolerance_epsilon", TOLERANCE_EPSILON)

    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
        dual_lr=config.get("dual_lr", DUAL_LEARNING_RATE),
        tolerance_epsilon=tolerance,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    dual = checkpoint.get("dual_variables", {}).get("mu_minority")
    if dual is not None:
        model.mu_minority.data = torch.tensor(dual, device=device)

    freeze_dual_variable(model)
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


def create_data_loaders(
    train_images, train_labels, val_images, val_labels, test_images, test_labels
):
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


def compute_minority_class_loss(outputs, labels, target_class):
    minority_mask = labels == target_class
    if minority_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device)
    minority_outputs = outputs[minority_mask]
    minority_labels = labels[minority_mask]
    return F.cross_entropy(minority_outputs, minority_labels)


def compute_lagrangian_loss(model, outputs, labels, target_class, tolerance):
    classification_loss = F.cross_entropy(outputs, labels)
    minority_loss = compute_minority_class_loss(outputs, labels, target_class)
    constraint = minority_loss - classification_loss - tolerance
    lagrangian_loss = classification_loss + model.mu_minority * constraint
    return lagrangian_loss, minority_loss, constraint, classification_loss


def snapshot_model(model: FairCNN, snapshot_dir: str, tag: str) -> str:
    os.makedirs(snapshot_dir, exist_ok=True)
    path = os.path.join(snapshot_dir, f"snapshot_{tag}.pth")
    torch.save(model.state_dict(), path)
    return path


def gradient_vector(model, loss):
    grads = torch.autograd.grad(
        loss, model.parameters(), retain_graph=False, allow_unused=False
    )
    grad_vec = torch.cat([g.detach().reshape(-1) for g in grads])
    return grad_vec


def compute_sample_gradient(model, data, label):
    outputs = model(data)
    loss = F.cross_entropy(outputs, label)
    grads = torch.autograd.grad(
        loss, model.parameters(), retain_graph=False, allow_unused=False
    )
    return torch.cat([g.reshape(-1) for g in grads])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train FairCNN / retrain after removing TracIF samples"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "retrain_removed"],
        default="train",
        help="train: standard training + TracIF; retrain_removed: remove top-k samples and retrain from scratch",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=int,
        default=5000,
        help="Epoch interval for saving snapshots during Stage 1",
    )
    parser.add_argument(
        "--fixed-snapshot-interval",
        type=int,
        default=50000,
        help="Epoch interval for saving snapshots during Stage 2",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=500,
        help="Number of top influential samples to save",
    )
    parser.add_argument(
        "--checkpoint-output",
        type=str,
        default="checkpoints/fair_model_checkpoint_tracif.pth",
        help="Path to save final checkpoint",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="snapshots_tracif",
        help="Directory to store snapshot weights",
    )
    parser.add_argument(
        "--tracif-output",
        type=str,
        default="tracif_top500.npz",
        help="NPZ file to save top-k TracIF scores",
    )
    parser.add_argument(
        "--topk-input",
        type=str,
        default="tracif_top500.npz",
        help="NPZ file containing precomputed TracIF sample indices (for retraining mode)",
    )
    parser.add_argument(
        "--remove-top-k",
        type=int,
        default=100,
        help="Number of top influence samples to remove when mode=retrain_removed",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default="checkpoints/fair_model_checkpoint_tracif.pth",
        help="Existing checkpoint for baseline loss comparison (mode=retrain_removed)",
    )
    parser.add_argument(
        "--test-id", type=int, default=2488, help="Test sample ID for target point"
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--target-class",
        type=int,
        default=TARGET_CLASS,
        help="Minority/target class label",
    )
    parser.add_argument(
        "--tolerance-epsilon",
        type=float,
        default=TOLERANCE_EPSILON,
        help="Tolerance used in the fairness constraint",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=DEFAULT_STAGE1_EPOCHS,
        help="Number of Stage 1 training epochs",
    )
    parser.add_argument(
        "--max-train-snapshots",
        type=int,
        default=50,
        help="Maximum number of stage-1 snapshots to keep (limits disk usage)",
    )
    parser.add_argument(
        "--max-fixed-snapshots",
        type=int,
        default=20,
        help="Maximum number of stage-2 snapshots to keep",
    )
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="If set, skip the long fixed-dual training stage",
    )
    parser.add_argument(
        "--stage2-only",
        action="store_true",
        help="Skip Stage 1 entirely and only run fixed-dual Stage 2 (requires --init-checkpoint)",
    )
    parser.add_argument(
        "--fixed-dual-epochs",
        type=int,
        default=DEFAULT_FIXED_DUAL_EPOCHS,
        help="Number of epochs for Stage 2 fixed-dual training",
    )
    parser.add_argument(
        "--remove-order",
        type=str,
        choices=["abs", "helpful", "harmful"],
        default="abs",
        help="How to order samples when removing: by |influence|, only helpful (>0), or only harmful (<0)",
    )
    parser.add_argument(
        "--freeze-dual",
        action="store_true",
        help="Freeze dual variable throughout training (no updates to mu_minority)",
    )
    parser.add_argument(
        "--fixed-mu-value",
        type=float,
        default=None,
        help="If provided with --freeze-dual, sets mu_minority to this value before training",
    )
    parser.add_argument(
        "--random-remove",
        action="store_true",
        help="Ignore TracIF rankings and remove random samples as a baseline",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used when --random-remove is enabled",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint to initialize model weights before training",
    )
    parser.add_argument(
        "--result-json", help="Write losses and deletion IDs for retrain_removed"
    )
    return parser.parse_args(argv)


def collect_snapshot_meta(
    step_size: float, stage: str, epoch: int, path: str, meta_list: List[dict]
):
    meta_list.append(
        {
            "path": path,
            "step_size": step_size,
            "stage": stage,
            "epoch": epoch,
        }
    )


def train_with_snapshots(args, model, device, train_images, train_labels, train_loader):
    optimizer = optim.Adam(
        model.parameters(), lr=INITIAL_PRIMAL_LEARNING_RATE, weight_decay=0.001
    )
    snapshot_meta: List[dict] = []

    if args.stage2_only:
        print("Skipping Stage 1 per --stage2-only")
    else:
        print("\nStage 1: Primal-dual training while collecting snapshots ...")
        for epoch in range(args.num_epochs):
            lr_multiplier = get_learning_rate_multiplier(epoch)
            current_lr = INITIAL_PRIMAL_LEARNING_RATE * lr_multiplier
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            if epoch >= MINI_BATCH_TO_FULL_DATASET_EPOCH:
                # full batch
                model.train()
                data = train_images.to(device)
                labels = train_labels.to(device)
                outputs = model(data)
                lagrangian_loss, minority_loss, constraint, classification_loss = (
                    compute_lagrangian_loss(
                        model,
                        outputs,
                        labels,
                        args.target_class,
                        args.tolerance_epsilon,
                    )
                )
                optimizer.zero_grad()
                lagrangian_loss.backward()
                optimizer.step()
            else:
                # mini-batch
                for batch_data, batch_labels in train_loader:
                    batch_data, batch_labels = batch_data.to(device), batch_labels.to(
                        device
                    )
                    outputs = model(batch_data)
                    lagrangian_loss, minority_loss, constraint, classification_loss = (
                        compute_lagrangian_loss(
                            model,
                            outputs,
                            batch_labels,
                            args.target_class,
                            args.tolerance_epsilon,
                        )
                    )
                    optimizer.zero_grad()
                    lagrangian_loss.backward()
                    optimizer.step()

            # update dual variable
            if not args.freeze_dual:
                with torch.no_grad():
                    current_dual_lr = DUAL_LEARNING_RATE * lr_multiplier
                    model.mu_minority += current_dual_lr * constraint
                    model.mu_minority.clamp_(0.0, 10.0)

            if epoch % 100 == 0:
                print(
                    f"[Stage1][Epoch {epoch}] loss={lagrangian_loss.item():.6f} "
                    f"class={classification_loss.item():.6f} "
                    f"minority={minority_loss.item():.6f} "
                    f"constraint={constraint.item():.6f} "
                    f"mu={model.mu_minority.item():.6f} lr={current_lr:.6f}"
                )

            # snapshot logic
            if (epoch % args.snapshot_interval == 0) or (epoch == args.num_epochs - 1):
                if (
                    len([m for m in snapshot_meta if m["stage"] == "stage1"])
                    < args.max_train_snapshots
                ):
                    tag = f"s1_e{epoch:06d}"
                    path = snapshot_model(model, args.snapshot_dir, tag)
                    collect_snapshot_meta(
                        current_lr, "stage1", epoch, path, snapshot_meta
                    )

            if epoch == ADAM_TO_SGD_EPOCH:
                print("Switching optimizer to SGD")
                optimizer = optim.SGD(
                    model.parameters(), lr=current_lr, momentum=0.9, weight_decay=0.001
                )

    # Stage 2 (optional)
    if args.skip_stage2:
        print("Skipping Stage 2 fixed-dual training per --skip-stage2")
        return snapshot_meta

    print("\nStage 2: Fixed dual variables training with snapshots ...")
    optimizer = optim.SGD(
        model.parameters(), lr=FIXED_DUAL_LR, momentum=0.9, weight_decay=0.001
    )
    freeze_dual_variable(model)
    data = train_images.to(device)
    labels = train_labels.to(device)
    for epoch in range(args.fixed_dual_epochs):
        model.train()
        outputs = model(data)
        classification_loss = F.cross_entropy(outputs, labels)
        minority_loss = compute_minority_class_loss(outputs, labels, args.target_class)
        constraint = minority_loss - classification_loss - args.tolerance_epsilon
        lagrangian_loss = classification_loss + model.mu_minority * constraint
        optimizer.zero_grad()
        lagrangian_loss.backward()
        optimizer.step()

        if epoch % 1000 == 0:
            print(f"[Stage2][Epoch {epoch}] loss={lagrangian_loss.item():.6f}")

        if (epoch % args.fixed_snapshot_interval == 0) or (
            epoch == args.fixed_dual_epochs - 1
        ):
            if (
                len([m for m in snapshot_meta if m["stage"] == "stage2"])
                < args.max_fixed_snapshots
            ):
                tag = f"s2_e{epoch:06d}"
                path = snapshot_model(model, args.snapshot_dir, tag)
                collect_snapshot_meta(
                    FIXED_DUAL_LR, "stage2", epoch, path, snapshot_meta
                )

    return snapshot_meta


def compute_tracif_scores(
    model,
    device,
    snapshot_meta: List[dict],
    train_images,
    train_labels,
    test_images,
    test_labels,
    test_id: int,
    top_k: int,
    output_path: str,
):
    if len(snapshot_meta) == 0:
        raise RuntimeError("No snapshots collected; cannot compute TracIF scores.")

    num_train = len(train_images)
    influence_scores = torch.zeros(num_train, dtype=torch.float64)
    test_sample = test_images[test_id : test_id + 1].to(device)
    test_label = test_labels[test_id : test_id + 1].to(device)

    for meta in snapshot_meta:
        print(
            f"\n[TracIF] Processing snapshot {meta['path']} (stage={meta['stage']}, epoch={meta['epoch']})"
        )
        state_dict = torch.load(meta["path"], map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        test_outputs = model(test_sample)
        test_loss = F.cross_entropy(test_outputs, test_label)
        test_grad = gradient_vector(model, test_loss)

        # iterate over train samples in manageable batches
        batch_size = 50  # small to keep autograd manageable
        for start_idx in range(0, num_train, batch_size):
            end_idx = min(start_idx + batch_size, num_train)
            batch_data = train_images[start_idx:end_idx].to(device)
            batch_labels = train_labels[start_idx:end_idx].to(device)

            for local_idx in range(batch_data.size(0)):
                sample_idx = start_idx + local_idx
                sample = batch_data[local_idx : local_idx + 1]
                label = batch_labels[local_idx : local_idx + 1]

                model.zero_grad(set_to_none=True)
                sample_outputs = model(sample)
                sample_loss = F.cross_entropy(sample_outputs, label)
                train_grad = gradient_vector(model, sample_loss)

                step_size = meta.get("step_size", 1.0)
                score = step_size * torch.dot(test_grad, train_grad).item()
                influence_scores[sample_idx] += score

    # convert to numpy
    influence_scores_np = influence_scores.numpy()
    top_k = min(top_k, num_train)
    top_indices = np.argsort(np.abs(influence_scores_np))[-top_k:][::-1]
    top_values = influence_scores_np[top_indices]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(
        output_path,
        sample_indices=top_indices,
        influence_values=top_values,
        all_scores=influence_scores_np,
        snapshot_meta=snapshot_meta,
        top_k=top_k,
        test_id=test_id,
    )
    print(f"\nSaved top-{top_k} TracIF samples to {output_path}")
    print("Top 5 samples:")
    for rank in range(min(5, len(top_indices))):
        idx = top_indices[rank]
        value = top_values[rank]
        print(f"  #{rank+1}: sample {idx} -> TracIF {value:.6f}")


def main():
    args = parse_args()
    if args.stage2_only:
        if not args.init_checkpoint:
            raise ValueError(
                "--stage2-only requires --init-checkpoint to supply starting weights."
            )
        if args.skip_stage2:
            raise ValueError("--stage2-only and --skip-stage2 cannot be used together.")
        if args.num_epochs != 0:
            print(
                "Warning: --stage2-only ignores Stage 1, overriding --num-epochs to 0."
            )
        args.num_epochs = 0
    device = torch.device(args.device)

    print("=" * 60)
    print("FairCNN Training + TracIF Computation")
    print("=" * 60)
    print(f"Using device: {device}")

    train_images, train_labels, val_images, val_labels, test_images, test_labels = (
        load_mnist_data()
    )

    if args.mode == "retrain_removed":
        if args.random_remove:
            rng = np.random.default_rng(args.random_seed)
            num_remove = min(args.remove_top_k, len(train_images))
            remove_indices = rng.choice(
                len(train_images), size=num_remove, replace=False
            )
            print(
                f"Randomly removing {num_remove} samples (seed={args.random_seed}). "
                f"First 10: {remove_indices[:10]}"
            )
        else:
            if not os.path.exists(args.topk_input):
                raise FileNotFoundError(
                    f"Top-k influence file not found: {args.topk_input}"
                )
            topk_data = np.load(args.topk_input)
            if "sample_indices" not in topk_data:
                raise KeyError("NPZ file must contain 'sample_indices'")
            sample_indices = topk_data["sample_indices"].astype(int)
            influence_values = topk_data.get("influence_values")

            # Filter out indices that are out of bounds for the training dataset
            num_train = len(train_images)
            valid_range_mask = (sample_indices >= 0) & (sample_indices < num_train)
            if not np.all(valid_range_mask):
                num_invalid = np.sum(~valid_range_mask)
                print(
                    f"Warning: {num_invalid} sample indices out of range [0, {num_train-1}], filtering..."
                )
                sample_indices = sample_indices[valid_range_mask]
                if influence_values is not None:
                    influence_values = influence_values[valid_range_mask]

            if args.remove_order != "abs" and influence_values is None:
                raise ValueError("Signed removal requires influence_values")
            if influence_values is not None and not np.isfinite(influence_values).all():
                raise ValueError("Non-finite influence values")
            if args.remove_order == "abs":
                ordered_indices = sample_indices
            else:
                if influence_values.shape[0] != sample_indices.shape[0]:
                    raise ValueError(
                        "sample_indices and influence_values must be the same length"
                    )
                valid_mask = (
                    influence_values > 0
                    if args.remove_order == "helpful"
                    else influence_values < 0
                )
                if not np.any(valid_mask):
                    raise ValueError(
                        f"No samples match remove_order='{args.remove_order}'."
                    )
                filtered_indices = sample_indices[valid_mask]
                filtered_values = influence_values[valid_mask]
                if args.remove_order == "helpful":
                    order = np.argsort(filtered_values)[::-1]
                else:  # harmful -> most negative first
                    order = np.argsort(filtered_values)
                ordered_indices = filtered_indices[order]

            remove_indices = ordered_indices[: args.remove_top_k]
            print(
                f"Removing {len(remove_indices)} samples (first 10 shown): {remove_indices[:10]}"
            )
        if (
            args.remove_top_k <= 0
            or len(np.unique(remove_indices)) != args.remove_top_k
        ):
            raise ValueError("Insufficient distinct training IDs for requested removal")
        filtered_images, filtered_labels = filter_training_data(
            train_images, train_labels, remove_indices
        )
        train_loader, _, _ = create_data_loaders(
            filtered_images,
            filtered_labels,
            val_images,
            val_labels,
            test_images,
            test_labels,
        )
    else:
        filtered_images, filtered_labels = train_images, train_labels
        train_loader, _, _ = create_data_loaders(
            train_images, train_labels, val_images, val_labels, test_images, test_labels
        )

    if args.init_checkpoint:
        if not os.path.exists(args.init_checkpoint):
            raise FileNotFoundError(
                f"Initialization checkpoint not found: {args.init_checkpoint}"
            )
        print(f"Initializing model from checkpoint: {args.init_checkpoint}")
        model, ckpt_target_class, ckpt_tolerance = load_model_from_checkpoint(
            args.init_checkpoint, device
        )
        if args.target_class != ckpt_target_class:
            print(
                f"Warning: overriding target_class {args.target_class} -> {ckpt_target_class} from checkpoint"
            )
            args.target_class = ckpt_target_class
        if abs(args.tolerance_epsilon - ckpt_tolerance) > 1e-9:
            print(
                f"Warning: overriding tolerance_epsilon {args.tolerance_epsilon} -> {ckpt_tolerance} from checkpoint"
            )
            args.tolerance_epsilon = ckpt_tolerance
        if not args.freeze_dual:
            print(
                "Freezing dual variable because --init-checkpoint was provided (matching retraining setup)."
            )
            args.freeze_dual = True
    else:
        model = FairCNN(
            input_channels=1,
            num_classes=10,
            hidden1_units=8,
            hidden2_units=8,
            hidden3_units=8,
            weight_decay=0.001,
            dual_lr=DUAL_LEARNING_RATE,
            tolerance_epsilon=args.tolerance_epsilon,
        ).to(device)

    if args.freeze_dual:
        if args.fixed_mu_value is not None:
            model.mu_minority.data.fill_(args.fixed_mu_value)
        freeze_dual_variable(model)

    snapshot_meta = train_with_snapshots(
        args, model, device, filtered_images, filtered_labels, train_loader
    )
    freeze_dual_variable(model)

    os.makedirs(os.path.dirname(args.checkpoint_output) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "dual_variables": {"mu_minority": model.mu_minority.item()},
            "config": {
                "num_epochs": args.num_epochs,
                "learning_rate": INITIAL_PRIMAL_LEARNING_RATE,
                "dual_lr": DUAL_LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "tolerance_epsilon": args.tolerance_epsilon,
                "target_class": args.target_class,
                "reduction_factor": REDUCTION_FACTOR,
                "fixed_dual_epochs": args.fixed_dual_epochs,
                "freeze_dual": args.freeze_dual,
                "fixed_mu_value": (
                    model.mu_minority.item() if args.freeze_dual else None
                ),
            },
            "snapshot_meta": snapshot_meta,
        },
        args.checkpoint_output,
    )
    print(f"Final checkpoint saved to {args.checkpoint_output}")

    if args.mode == "train":
        compute_tracif_scores(
            model=model,
            device=device,
            snapshot_meta=snapshot_meta,
            train_images=train_images,
            train_labels=train_labels,
            test_images=test_images,
            test_labels=test_labels,
            test_id=args.test_id,
            top_k=args.top_k,
            output_path=args.tracif_output,
        )
    else:
        baseline_model, target_class, tolerance = load_model_from_checkpoint(
            args.baseline_checkpoint, device
        )
        baseline_class_loss, baseline_lagrangian_loss = evaluate_test_sample(
            baseline_model,
            test_images,
            test_labels,
            args.test_id,
            device,
            target_class,
            tolerance,
        )
        new_class_loss, new_lagrangian_loss = evaluate_test_sample(
            model,
            test_images,
            test_labels,
            args.test_id,
            device,
            target_class,
            tolerance,
        )
        if args.result_json:
            with open(args.result_json, "w") as stream:
                json.dump(
                    dict(
                        test_id=args.test_id,
                        removed_ids=remove_indices.tolist(),
                        random_seed=args.random_seed if args.random_remove else None,
                        ranking=None if args.random_remove else args.topk_input,
                        epochs=args.fixed_dual_epochs,
                        checkpoint=args.baseline_checkpoint,
                        baseline=baseline_class_loss,
                        retrained=new_class_loss,
                        baseline_lagrangian=baseline_lagrangian_loss,
                        retrained_lagrangian=new_lagrangian_loss,
                    ),
                    stream,
                    indent=2,
                    allow_nan=False,
                )
        print("\nComparison vs baseline checkpoint:")
        print(f"  Baseline classification loss: {baseline_class_loss:.6f}")
        print(f"  New classification loss:       {new_class_loss:.6f}")
        print(
            f"  Change:                       {new_class_loss - baseline_class_loss:.6f}"
        )
        print(f"  Baseline lagrangian loss:     {baseline_lagrangian_loss:.6f}")
        print(f"  New lagrangian loss:          {new_lagrangian_loss:.6f}")
        print(
            f"  Change:                       {new_lagrangian_loss - baseline_lagrangian_loss:.6f}"
        )


if __name__ == "__main__":
    main()
