#!/usr/bin/env python3
"""
Compute TRAK influence scores for MNIST FairCNN
(using official `traker` package).

This version:
- Loads FairCNN checkpoint
- Loads MNIST train/test data
- Uses standard CE objective (TRAK default)
- Computes per-training-sample TRAK scores for one test sample
"""

import torch
import numpy as np
from trak import TRAKer
from models.cnn_model import FairCNN
from checkpoint_io import load_checkpoint_file

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# 1. Load MNIST dataset
# ----------------------------
def load_mnist_data():
    train_images = np.load("data_assignments/train_images_imbalanced.npy")
    train_labels = np.load("data_assignments/train_labels_imbalanced.npy")
    test_images = np.load("data_assignments/test_images.npy")
    test_labels = np.load("data_assignments/test_labels.npy")

    # To torch tensors; FairCNN expects (B,1,H,W)
    train_images = torch.FloatTensor(train_images).permute(0, 3, 1, 2)
    train_labels = torch.LongTensor(train_labels)
    test_images = torch.FloatTensor(test_images).permute(0, 3, 1, 2)
    test_labels = torch.LongTensor(test_labels)
    return train_images, train_labels, test_images, test_labels


# ----------------------------
# 2. Load checkpoint & model
# ----------------------------
def load_faircnn_model(checkpoint_path: str, device: torch.device):
    checkpoint = load_checkpoint_file(checkpoint_path, map_location=device)

    model = FairCNN(
        input_channels=1,
        num_classes=10,
        hidden1_units=8,
        hidden2_units=8,
        hidden3_units=8,
        weight_decay=0.001,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["model_state_dict"]


# ----------------------------
# 3. Compute TRAK influence
# ----------------------------
def compute_trak_scores(
    model,
    model_state_dict,
    train_images,
    train_labels,
    test_images,
    test_labels,
    test_id: int,
    batch_size: int = 32,
):
    """
    Compute TRAK score of every training sample
    on a single test sample test_id.
    """

    # TRAK object
    traker = TRAKer(
        model=model,
        task="image_classification",
        train_set_size=len(train_images),
        device=DEVICE,
    )

    MODEL_ID = 0  # Use model ID 0 for the checkpoint
    EXP_NAME = "test_2488"  # Experiment name

    print(f"Step 1: Loading checkpoint (model_id={MODEL_ID})...")
    traker.load_checkpoint(checkpoint=model_state_dict, model_id=MODEL_ID)

    print(f"Step 2: Featurizing {len(train_images)} training samples...")
    # Featurize training samples in batches
    for i in range(0, len(train_images), batch_size):
        end_idx = min(i + batch_size, len(train_images))
        batch_x = train_images[i:end_idx].to(DEVICE)
        batch_y = train_labels[i:end_idx].to(DEVICE)
        traker.featurize(batch=(batch_x, batch_y), num_samples=end_idx - i)

        if (i // batch_size) % 100 == 0:
            print(f"  processed {end_idx} / {len(train_images)}")

    print(f"Step 3: Finalizing features...")
    traker.finalize_features(model_ids=[MODEL_ID])

    print(f"Step 4: Starting scoring checkpoint for test sample {test_id}...")
    traker.start_scoring_checkpoint(
        exp_name=EXP_NAME, checkpoint=model_state_dict, model_id=MODEL_ID, num_targets=1
    )

    print(f"Step 5: Scoring test sample {test_id}...")
    test_x = test_images[test_id : test_id + 1].to(DEVICE)
    test_y = test_labels[test_id : test_id + 1].to(DEVICE)
    traker.score(batch=(test_x, test_y), num_samples=1)

    print(f"Step 6: Finalizing scores...")
    traker.finalize_scores(exp_name=EXP_NAME, model_ids=[MODEL_ID])

    # The scores are saved in the mmap file, but finalize_scores() return value
    # may have incorrect shape info. Read directly from the mmap file.
    import os
    from pathlib import Path

    save_dir = Path(traker.save_dir)
    scores_path = save_dir / "scores" / f"{EXP_NAME}.mmap"

    if scores_path.exists():
        # Read scores from mmap file
        # Convert torch dtype to numpy dtype
        if traker.dtype == torch.float16:
            np_dtype = np.float16
        elif traker.dtype == torch.float32:
            np_dtype = np.float32
        else:
            np_dtype = np.float32  # default

        with scores_path.open("rb") as stream:
            has_header = stream.read(6) == b"\x93NUMPY"
        scores = (
            np.load(scores_path, mmap_mode="r", allow_pickle=False)
            if has_header
            else np.memmap(scores_path, dtype=np_dtype, mode="r")
        )
        scores_array = np.asarray(scores).reshape(-1)
        if (
            scores_array.size != len(train_images)
            or not np.isfinite(scores_array).all()
        ):
            raise ValueError("Expected one finite TRAK score per training image")
        return scores_array
    else:
        raise FileNotFoundError(f"Scores file not found: {scores_path}")


# ----------------------------
# 4. Main
# ----------------------------
def main():
    checkpoint_path = "checkpoints/simple_fair_model_checkpoint.pth"
    TEST_ID = 2488

    train_img, train_lbl, test_img, test_lbl = load_mnist_data()

    model, model_state_dict = load_faircnn_model(checkpoint_path, DEVICE)

    scores = compute_trak_scores(
        model=model,
        model_state_dict=model_state_dict,
        train_images=train_img,
        train_labels=train_lbl,
        test_images=test_img,
        test_labels=test_lbl,
        test_id=TEST_ID,
    )

    print("\n========== TRAK RESULTS ==========")
    print(f"Scores shape: {scores.shape}, dtype: {scores.dtype}")
    print(f"Number of training samples: {len(scores)}")

    order = np.argsort(-np.abs(scores))  # descending |score|

    print("Top 10 most influential samples:")
    top_k = min(10, len(scores))
    for rank in range(top_k):
        idx = order[rank]
        print(f" #{rank+1}: train idx {idx}, score={scores[idx]:.6f}")

    # save for later use
    # Format 1: Original format (all scores)
    np.savez(
        "trak_scores_ce_test2488.npz",
        scores=scores,
        test_id=TEST_ID,
        num_train_samples=len(scores),
    )

    # Format 2: Ranked format for train_tracin.py (remove top-k testing)
    # Sort by absolute value of scores in descending order
    order = np.argsort(np.abs(scores))[::-1]
    ranked_indices = order
    ranked_values = scores[order]

    # Ensure indices are within valid range (0 to len(scores)-1)
    # This is already true since order is from argsort of scores array
    # But let's add a sanity check and filter if needed
    valid_mask = (ranked_indices >= 0) & (ranked_indices < len(scores))
    if not np.all(valid_mask):
        print(f"Warning: Some indices out of range, filtering...")
        ranked_indices = ranked_indices[valid_mask]
        ranked_values = ranked_values[valid_mask]

    np.savez(
        "trak_top_ranked_for_retrain.npz",
        sample_indices=ranked_indices,
        influence_values=ranked_values,
        test_id=TEST_ID,
        num_train_samples=len(scores),
    )

    print("\nSaved to trak_scores_ce_test2488.npz")
    print(
        "Saved ranked format to trak_top_ranked_for_retrain.npz (for train_tracin.py --mode retrain_removed)"
    )


if __name__ == "__main__":
    main()
