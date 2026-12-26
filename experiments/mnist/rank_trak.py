"""Convert one or more aligned TRAK runs to the removal script's ranking format."""

import argparse
import numpy as np


def rank(paths, output):
    ids = None
    scores = []
    for path in paths:
        with np.load(path) as run:
            current = run["candidate_indices"].astype(int)
            if ids is None:
                ids = current
            if not np.array_equal(ids, current):
                raise ValueError(f"Different candidate order in {path}")
            score = run["scores"].astype(float)
            if score.shape != ids.shape or not np.isfinite(score).all():
                raise ValueError(f"Invalid scores in {path}")
            scores.append(score)
    mean = np.mean(scores, axis=0)
    order = np.argsort(np.abs(mean))[::-1]
    np.savez(output, sample_indices=ids[order], influence_values=mean[order])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="trak_ranked.npz")
    args = parser.parse_args()
    rank(args.runs, args.output)
