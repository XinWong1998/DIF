#!/usr/bin/env python3
"""
Compute TRAK-style influence scores for a fixed FairCNN checkpoint.
- Loads checkpoint, freezes mu_minority to the checkpoint value
- Focuses on a candidate subset (e.g., 5000 training samples)
- Uses random projections of per-sample parameter gradients (k dims, T repeats)
- Solves ridge regression in the projected space and returns per-sample scores
"""

# python trak_influence.py   --init-checkpoint checkpoints/simple_fair_model_checkpoint.pth   --device cuda   --test-id 2488   --objective ce   --num-candidates 5000   --trak-k 1024 --trak-T 6 --trak-lambda 1e-3   --output trak_scores_top5000_test2488.npz

import argparse
import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_model import FairCNN
from checkpoint_io import load_checkpoint_file


# Defaults (kept consistent with train_tracin.py where relevant)
BATCH_SIZE = 500
TARGET_CLASS = 0
TOLERANCE_EPSILON = 0.01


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


def freeze_dual_variable(model: FairCNN):
    if hasattr(model, "mu_minority"):
        model.mu_minority.requires_grad_(False)


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device):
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
        dual_lr=config.get("dual_lr", 0.01),
        tolerance_epsilon=tolerance,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    dual = checkpoint.get("dual_variables", {}).get("mu_minority")
    if dual is not None:
        model.mu_minority.data = torch.tensor(dual, device=device)
    freeze_dual_variable(model)
    return model, target_class, tolerance


def compute_minority_class_loss(
    outputs: torch.Tensor, labels: torch.Tensor, target_class: int
) -> torch.Tensor:
    minority_mask = labels == target_class
    if minority_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device)
    minority_outputs = outputs[minority_mask]
    minority_labels = labels[minority_mask]
    return F.cross_entropy(minority_outputs, minority_labels)


def compute_objective_loss(
    model: FairCNN,
    outputs: torch.Tensor,
    labels: torch.Tensor,
    target_class: int,
    tolerance_epsilon: float,
    objective: str,
) -> torch.Tensor:
    if objective == "ce":
        return F.cross_entropy(outputs, labels)
    elif objective == "lagrangian":
        classification_loss = F.cross_entropy(outputs, labels)
        minority_loss = compute_minority_class_loss(outputs, labels, target_class)
        constraint = minority_loss - classification_loss - tolerance_epsilon
        return classification_loss + model.mu_minority * constraint
    elif objective == "logit_true":
        # maximize true-class logit -> use negative for "loss" form
        b = torch.arange(outputs.size(0), device=outputs.device)
        true_logit = outputs[b, labels]
        return -true_logit.mean()
    elif objective == "margin_true":
        # maximize margin: logit_true - max_other; return negative to minimize
        b = torch.arange(outputs.size(0), device=outputs.device)
        true_logit = outputs[b, labels]
        masked = outputs.clone()
        masked[b, labels] = -1e9
        max_other, _ = masked.max(dim=1)
        margin = true_logit - max_other
        return -margin.mean()
    else:
        raise ValueError(f"Unknown objective: {objective}")


def parameters_numel(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def gradient_vector(model: torch.nn.Module, loss: torch.Tensor) -> torch.Tensor:
    grads = torch.autograd.grad(
        loss, model.parameters(), retain_graph=False, allow_unused=False
    )
    return torch.cat([g.detach().reshape(-1) for g in grads])


def build_random_projection(
    P: int, k: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    # Gaussian random matrix; will project gradients to k-dim space (R^T g)
    R = torch.randn(P, k, device=device, dtype=dtype)
    # Optionally normalize columns for numerical stability
    R = R / torch.norm(R, dim=0, keepdim=True).clamp(min=1e-12)
    return R


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute TRAK influence scores on a fixed FairCNN checkpoint"
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        required=True,
        help="Path to FairCNN checkpoint (.pth). mu_minority will be frozen from this checkpoint",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--test-id", type=int, default=2488, help="Target test sample id"
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["ce", "lagrangian", "logit_true", "margin_true"],
        default="ce",
        help="Gradient target: ce|lagrangian|logit_true|margin_true",
    )

    # Candidate selection
    parser.add_argument(
        "--candidates-npz",
        type=str,
        default=None,
        help="NPZ containing 'sample_indices' array for candidate training samples (e.g., 5000 ids)",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=5000,
        help="If --candidates-npz not provided, use the first N training samples as candidates",
    )

    # TRAK hyperparameters
    parser.add_argument(
        "--trak-k", type=int, default=1024, help="Projection dimension k"
    )
    parser.add_argument(
        "--trak-T", type=int, default=6, help="Number of projection repetitions"
    )
    parser.add_argument(
        "--trak-lambda", type=float, default=1e-3, help="Ridge regularization lambda"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for projections"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for candidate forward passes",
    )
    parser.add_argument(
        "--feature-center",
        action="store_true",
        help="Center Phi features column-wise before ridge (zero-mean per dim)",
    )
    parser.add_argument(
        "--normalize-proj",
        action="store_true",
        help="L2-normalize each candidate's projected gradient (row-wise unit norm)",
    )
    parser.add_argument(
        "--use-features",
        action="store_true",
        help="Use penultimate layer features (GAP after h3_a_conv) instead of gradient projections",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="trak_scores_top5000_test2488.npz",
        help="Output NPZ path",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 60)
    print("TRAK influence (random projected gradients + ridge)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.init_checkpoint}")
    print(f"Test sample id: {args.test_id}")
    print(f"Objective: {args.objective}")
    print(f"Projection k={args.trak_k}, T={args.trak_T}, lambda={args.trak_lambda}")

    # Data
    train_images, train_labels, _, _, test_images, test_labels = load_mnist_data()

    # Model
    model, target_class, tolerance = load_model_from_checkpoint(
        args.init_checkpoint, device
    )
    model.eval()
    print(
        f"Loaded model. target_class={target_class}, tolerance_epsilon={float(tolerance):.6f}, "
        f"mu_minority={float(model.mu_minority.item()):.6f}"
    )

    # Candidates
    if args.candidates_npz is not None:
        if not os.path.exists(args.candidates_npz):
            raise FileNotFoundError(f"Candidates NPZ not found: {args.candidates_npz}")
        data_cand = np.load(args.candidates_npz)
        if "sample_indices" not in data_cand:
            raise KeyError("Candidates NPZ must contain 'sample_indices'")
        candidate_indices = data_cand["sample_indices"].astype(int)
        print(
            f"Loaded {len(candidate_indices)} candidate indices from {args.candidates_npz}"
        )
    else:
        n = min(args.num_candidates, len(train_images))
        candidate_indices = np.arange(n, dtype=np.int64)
        print(f"Using first {n} training samples as candidates (no NPZ provided).")

    test_sample = test_images[args.test_id : args.test_id + 1].to(device)
    test_label = test_labels[args.test_id : args.test_id + 1].to(device)
    N = len(candidate_indices)

    if args.use_features:
        print(
            "Using penultimate features (after h3_a_conv + GAP) for influence scoring."
        )

        # Build features for test and candidates
        def extract_penultimate(model: FairCNN, x: torch.Tensor) -> torch.Tensor:
            x = torch.tanh(model.h1_a_conv(x))
            x = torch.tanh(model.h1_c_conv(x))
            x = torch.tanh(model.h2_a_conv(x))
            x = torch.tanh(model.h2_c_conv(x))
            x = torch.tanh(model.h3_a_conv(x))
            x = torch.mean(x, dim=[2, 3])  # GAP -> (B, hidden3_units)
            return x

        with torch.no_grad():
            y_feat = extract_penultimate(model, test_sample).squeeze(0)  # (D,)
            D = y_feat.numel()
            Phi = torch.zeros(N, D, dtype=torch.float32, device=device)
            for start in range(0, N, args.batch_size):
                end = min(start + args.batch_size, N)
                batch_idx = candidate_indices[start:end]
                batch = train_images[batch_idx].to(device)
                feats = extract_penultimate(model, batch)  # (B, D)
                Phi[start:end].copy_(feats)
                print(f"  Candidates {start}..{end-1} features done")

        # Optional preprocessing
        if args.feature_center:
            Phi -= Phi.mean(dim=0, keepdim=True)
            y_feat = y_feat - y_feat.mean()
        if args.normalize_proj:
            row_norm = Phi.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            Phi = Phi / row_norm

        # Ridge in feature space
        lam = args.trak_lambda
        G = torch.matmul(Phi.t(), Phi).to(torch.float64)
        G.view(-1)[:: G.size(0) + 1] += lam
        b = y_feat.to(torch.float64)
        w = torch.linalg.solve(G, b)
        s = torch.matmul(Phi.to(torch.float64), w).cpu().numpy()
        scores = s
    else:
        # Original gradient-projection TRAK
        # Test gradient projection target (y in R^k per T)
        P = parameters_numel(model)
        print(f"Parameter count P={P}")
        scores_accum = torch.zeros(N, dtype=torch.float64)

        # The checkpoint and objective are constant across projections.
        # Cache one gradient per candidate (about 48 MiB for FairCNN).
        def sample_gradient(data, label):
            model.zero_grad(set_to_none=True)
            outputs = model(data.to(device))
            loss = compute_objective_loss(
                model,
                outputs,
                label.to(device),
                target_class,
                float(tolerance),
                args.objective,
            )
            return gradient_vector(model, loss)

        target_gradient = sample_gradient(test_sample, test_label)
        gradients = torch.empty((N, P), dtype=torch.float32, device=device)
        for i, idx in enumerate(candidate_indices):
            gradients[i].copy_(
                sample_gradient(
                    train_images[idx : idx + 1], train_labels[idx : idx + 1]
                )
            )

        for t in range(args.trak_T):
            print(f"\n[TRAK] Projection repeat {t+1}/{args.trak_T}")
            R = build_random_projection(
                P, args.trak_k, device=device, dtype=torch.float32
            )
            y = torch.matmul(target_gradient, R)
            # Keep the original per-example matrix-vector reduction order.
            Phi = torch.stack([torch.matmul(g, R) for g in gradients])

            if args.feature_center:
                Phi -= Phi.mean(dim=0, keepdim=True)
                y = y - y.mean()
            if args.normalize_proj:
                row_norm = Phi.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                Phi = Phi / row_norm

            lam = args.trak_lambda
            G = torch.matmul(Phi.t(), Phi).to(torch.float64)
            G.view(-1)[:: args.trak_k + 1] += lam
            b = y.to(torch.float64)
            w = torch.linalg.solve(G, b)
            s = torch.matmul(Phi.to(torch.float64), w)
            scores_accum += s.cpu()

            del R, Phi, G, b, w, s, y
            torch.cuda.empty_cache() if device.type == "cuda" else None

        scores = (scores_accum / float(args.trak_T)).numpy()

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        candidate_indices=candidate_indices,
        scores=scores,
        params=dict(
            trak_k=args.trak_k,
            trak_T=args.trak_T,
            trak_lambda=args.trak_lambda,
            seed=args.seed,
            objective=args.objective,
            test_id=args.test_id,
            use_features=args.use_features,
            normalize_proj=args.normalize_proj,
            feature_center=args.feature_center,
        ),
    )
    print(f"\nSaved TRAK scores for {N} candidates to {args.output}")
    # Show top 5 by absolute value
    order = np.argsort(np.abs(scores))[::-1]
    print("Top 5 by |score|:")
    for r in range(min(5, len(order))):
        i = order[r]
        print(f"  #{r+1}: sample {candidate_indices[i]} -> score {scores[i]:.6f}")


if __name__ == "__main__":
    main()
