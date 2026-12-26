"""Run the original two-stage FairCNN experiments in an isolated output directory."""

import argparse
import json
from pathlib import Path
import shlex
from statistics import mean, stdev
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments" / "mnist"
STAGES = ("prepare", "train", "sanity", "loo", "rank", "remove")
METHODS = ("DIF", "TracIn", "TRAK", "Random")


def commands(stage, checkpoint, train_seed=None, random_seed=42):
    """Yield script arguments. Every stage loads the unchanged baseline separately."""
    base = checkpoint or "checkpoints/simple_fair_model_checkpoint.pth"
    if stage == "prepare":
        yield ["prepare_imbalanced_data.py"]
    elif stage == "train":
        seed = [] if train_seed is None else ["--seed", train_seed]
        yield [
            "train.py",
            "--epochs",
            100000,
            "--fixed-dual-epochs",
            500000,
            "--checkpoint",
            base,
            *seed,
        ]
    elif stage == "evaluate":
        yield ["load_checkpoint.py", "--checkpoint", base, "--evaluate-only"]
    elif stage == "sanity":
        yield ["load_checkpoint.py", "--checkpoint", base, "--epochs", 10000]
    elif stage == "loo":
        yield [
            "rank_dif.py",
            "--checkpoint",
            base,
            "--mode",
            "comparison",
            "--comparison-top-k",
            100,
            "--comparison-epochs",
            30000,
            "--damping",
            0.02,
        ]
        yield ["influence_analysis_IF_mu0.py", "--checkpoint", base]
    fixed = [
        "--init-checkpoint",
        base,
        "--stage2-only",
        "--fixed-dual-epochs",
        50000,
        "--test-id",
        2488,
    ]
    if stage == "rank":
        yield [
            "rank_dif.py",
            "--checkpoint",
            base,
            "--mode",
            "topk",
            "--top-k",
            5000,
            "--damping",
            0.02,
            "--topk-output",
            "DIF.npz",
        ]
        yield [
            "train_tracin.py",
            "--mode",
            "train",
            *fixed,
            "--top-k",
            5000,
            "--tracif-output",
            "TracIn.npz",
            "--snapshot-dir",
            "snapshots/rank",
            "--checkpoint-output",
            "checkpoints/tracin.pth",
        ]
        paths = []
        for seed in (1, 2, 3):
            paths.append(f"trak_margin_true_k512_T8_s{seed}.npz")
            yield [
                "trak_influence.py",
                "--init-checkpoint",
                base,
                "--test-id",
                2488,
                "--objective",
                "margin_true",
                "--feature-center",
                "--normalize-proj",
                "--num-candidates",
                5000,
                "--trak-k",
                512,
                "--trak-T",
                8,
                "--trak-lambda",
                5e-4,
                "--seed",
                seed,
                "--output",
                paths[-1],
            ]
        yield ["rank_trak.py", *paths, "--output", "TRAK.npz"]
    elif stage == "remove":
        for k in (100, 500):
            for method in METHODS:
                name = f"{method}_{k}"
                selection = (
                    ["--random-remove", "--random-seed", random_seed]
                    if method == "Random"
                    else ["--topk-input", f"{method}.npz", "--remove-order", "harmful"]
                )
                yield [
                    "train_tracin.py",
                    "--mode",
                    "retrain_removed",
                    *fixed,
                    "--baseline-checkpoint",
                    base,
                    "--remove-top-k",
                    k,
                    *selection,
                    "--snapshot-dir",
                    f"snapshots/{name}",
                    "--checkpoint-output",
                    f"checkpoints/{name}.pth",
                    "--result-json",
                    f"{name}.json",
                ]


def export_comparison(out):
    import numpy as np
    from export_mnist import write

    with np.load(out / "influence_retraining_comparison.npz") as dif, np.load(
        out / "influence_retraining_comparison_mu0.npz"
    ) as ref:
        ids = dif["sample_indices"]
        if not np.array_equal(ids, ref["train_indices"]):
            raise ValueError("Inconsistent leave-one-out sample order")
        write(
            out / "mnist_loo.csv",
            "sample_id dif penalty_if actual",
            zip(
                ids,
                dif["predicted_influences"],
                ref["predicted_influences_mu0"],
                dif["actual_classification_changes"],
                strict=True,
            ),
        )


def summarize(runs, out):
    from check_results import plot_removals
    from export_mnist import write

    rows = []
    for pct, k in ((2, 100), (10, 500)):
        for method in METHODS:
            reductions = []
            for folder in runs:
                trial = json.loads((folder / f"{method}_{k}.json").read_text())
                if trial["test_id"] != 2488 or len(set(trial["removed_ids"])) != k:
                    raise ValueError(f"Invalid trial in {folder}")
                reductions.append(trial["baseline"] - trial["retrained"])
            rows.append(
                (
                    pct,
                    method,
                    mean(reductions),
                    stdev(reductions) if len(runs) > 1 else None,
                )
            )
    keys = "removed_percent method mean_absolute_reduction std"
    write(out / "figure_05.csv", keys, rows)
    plot_removals([dict(zip(keys.split(), row)) for row in rows], out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("all", *STAGES, "evaluate", "summarize"),
        nargs="?",
        default="all",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "faircnn")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--pretrained",
        action="store_const",
        dest="checkpoint",
        const=SRC / "weights/faircnn.pth",
        help="Use the bundled FairCNN weights",
    )
    weights.add_argument(
        "--checkpoint", type=Path, help="Existing baseline, skips training in all"
    )
    parser.add_argument(
        "--seed", type=int, help="Torch initialization and shuffle seed"
    )
    parser.add_argument(
        "--random-seed", type=int, default=42, help="Random removal only"
    )
    parser.add_argument(
        "--runs", type=Path, nargs="+", help="Trial folders for summarize"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running them"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if args.stage == "summarize":
        if not args.dry_run:
            summarize(args.runs or [out], out)
        return
    if args.checkpoint and args.stage == "train":
        parser.error(
            "--checkpoint specifies an existing model. Use --out to train a new model."
        )
    base = (
        args.checkpoint.resolve()
        if args.checkpoint
        else out / "checkpoints/simple_fair_model_checkpoint.pth"
    )
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if args.stage == "evaluate":
        stages.insert(0, "prepare")
    if args.stage == "all" and (args.checkpoint or base.exists()):
        stages.remove("train")
        print(f"Reusing {base}")
    if args.seed is not None and "train" not in stages:
        parser.error(
            "--seed requires a new training run. Choose a fresh --out directory."
        )
    if "train" in stages and base.exists():
        parser.error(
            f"Checkpoint already exists at {base}. Choose a fresh --out directory."
        )
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if "train" not in stages and args.stage != "prepare" and not base.is_file():
            parser.error(f"Missing checkpoint {base}")
    print(f"Working directory: {out}")
    for stage in stages:
        for script, *options in commands(stage, str(base), args.seed, args.random_seed):
            cmd = [sys.executable, str(SRC / script), *map(str, options)]
            print(shlex.join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=out, check=True)
        if not args.dry_run:
            if stage == "loo":
                export_comparison(out)
            elif stage == "remove":
                summarize([out], out)


if __name__ == "__main__":
    main()
