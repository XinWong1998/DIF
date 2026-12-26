"""Export numeric MNIST results from saved TensorFlow and PyTorch runs."""

import argparse
import csv
from pathlib import Path

import numpy as np


def write(path, keys, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(keys.split())
        writer.writerows(rows)


def export_scatter(source, out, *, plot=False):
    with np.load(source, allow_pickle=False) as archive:
        ids = archive["indices_to_remove"]
        predicted = archive["predicted_loss_diffs"]
        actual = archive["actual_loss_diffs"]
        if not (ids.shape == predicted.shape == actual.shape and ids.ndim == 1):
            raise ValueError("Expected one prediction and measurement per sample")
        write(
            out / "figure_04.csv",
            "sample_id predicted actual",
            zip(ids, predicted, actual),
        )

    if plot:
        from check_results import plot_scatter

        plot_scatter(predicted.tolist(), actual.tolist(), out)


def export_loo(folder, out):
    with np.load(folder / "DIF_res.npz", allow_pickle=False) as run:
        ids = run["sample_indices"]
        dif = run["predicted_influences"]
        actual = run["actual_classification_changes"]
        target = run["test_id"].item()
    predictions = []
    for suffix in ("", "_0.49"):
        source = folder / f"influence_retraining_comparison_mu0{suffix}.npz"
        with np.load(source, allow_pickle=False) as run:
            if (
                target != run["test_id"].item()
                or not np.array_equal(run["train_indices"], ids)
                or not np.array_equal(run["actual_classification_changes"], actual)
            ):
                raise ValueError(f"Misaligned run: {source}")
            predictions.append(run["predicted_influences_mu0"])
    rows = list(zip(ids, *predictions, dif, actual, strict=True))
    write(out / "mnist_loo.csv", "sample_id mu0_a mu0_b dif actual", rows)
    export_table(out / "mnist_loo.csv", out)


def export_table(source, out):
    """Select the ten reported IDs from archived or freshly computed LOO data."""
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {}
    for row in rows:
        idx = int(row["sample_id"])
        if idx in by_id:
            raise ValueError(f"Duplicate training ID {idx}")
        penalty = (
            float(row["penalty_if"])
            if "penalty_if" in row
            else (float(row["mu0_a"]) + float(row["mu0_b"])) / 2
        )
        by_id[idx] = penalty, float(row["dif"]), float(row["actual"])
    selected = [4221, 215, 1328, 4668, 772, 4473, 4144, 2828, 3505, 1163]
    missing = set(selected) - by_id.keys()
    if missing:
        raise ValueError(
            f"These Table 1 IDs are absent from the supplied ranking: {sorted(missing)}"
        )
    write(
        out / "table_01.csv",
        "sample_id penalty_if dif actual",
        [(i, *(f"{v:.6f}" for v in by_id[i])) for i in selected],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table1", type=Path, help="Build Table 1 from a leave-one-out CSV"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Plot the exported scatter data"
    )
    parser.add_argument("--scatter", type=Path, help="TensorFlow retraining NPZ")
    parser.add_argument(
        "--loo", type=Path, help="Folder with DIF_res and both mu0 NPZ files"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/export",
    )
    args = parser.parse_args()
    if not (args.scatter or args.loo or args.table1):
        parser.error("Provide --scatter, --loo or --table1")
    if args.plot and not args.scatter:
        parser.error("--plot requires --scatter")
    if args.table1:
        export_table(args.table1, args.out)
    if args.scatter:
        export_scatter(args.scatter, args.out, plot=args.plot)
    if args.loo:
        export_loo(args.loo, args.out)
    print(f"Exported to {args.out}")
