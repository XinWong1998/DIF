"""Check archived results and optionally regenerate the two MNIST plots."""

import argparse
import csv
from pathlib import Path
from statistics import correlation

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


def read(name, expected):
    with (TABLES / f"{name}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rows in {name}")
    return rows


def check():
    scatter = read("figure_04", 100)
    x = [float(row["predicted"]) for row in scatter]
    y = [float(row["actual"]) for row in scatter]
    print(f"Figure 4 (100 points)  r = {correlation(x,y):.6f}")
    records = read("mnist_loo", 100)
    estimates = {}
    for row in records:
        penalty = (float(row["mu0_a"]) + float(row["mu0_b"])) / 2
        estimates[row["sample_id"]] = penalty, float(row["dif"]), float(row["actual"])
    if len(estimates) != 100:
        raise ValueError("Duplicate sample IDs in mnist_loo")
    for row in read("table_01", 10):
        actual = estimates[row["sample_id"]]
        for key, value in zip(("penalty_if", "dif", "actual"), actual):
            if f"{value:.6f}" != row[key]:
                raise ValueError(f"Mismatch for sample {row['sample_id']} in {key}")
    penalty, dif, actual = zip(*estimates.values())
    print("Table 1 verified, all 30 entries match at six decimals.")
    print(
        f"Full PyTorch run  DIF r = {correlation(dif,actual):.6f}, "
        f"averaged baseline r = {correlation(penalty,actual):.6f}"
    )
    bars = read("figure_05", 8)
    if {(r["removed_percent"], r["method"]) for r in bars} != {
        (p, m) for p in ("2", "10") for m in ("DIF", "TracIn", "TRAK", "Random")
    }:
        raise ValueError("Unexpected Figure 5 method or fraction")
    read("table_02", 3)
    read("table_03", 4)
    return x, y, bars


def plot(x, y, bars, out=ROOT / "outputs", *, independent_axes=False):
    plot_scatter(x, y, out, independent_axes=independent_axes)
    plot_removals(bars, out)


def plot_scatter(x, y, out, *, independent_axes=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.scatter(x, y, alpha=0.6, color="steelblue", edgecolors="k")
    bounds = min(x + y), max(x + y)
    if independent_axes:
        # Keep the reference line from expanding the range of measured changes.
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())
        ax.axline((0, 0), slope=1, linestyle="--", color="red", label="y=x")
    else:
        ax.plot(bounds, bounds, "r--", label="y=x")
    ax.set(
        xlabel="Predicted loss differences",
        ylabel="Actual loss differences",
        title="Actual vs Predicted Loss Differences",
    )
    ax.legend()
    fig.savefig(out / "figure_04_mnist.pdf")
    plt.close(fig)


def plot_removals(bars, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")
    for panel, pct in (("a", "2"), ("b", "10")):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        rows = [r for r in bars if str(r["removed_percent"]) == pct]
        for i, (row, color) in enumerate(
            zip(rows, ("#1f77b4", "#4e79a7", "#e07a5f", "#bc8542"))
        ):
            mean, std = float(row["mean_absolute_reduction"]), float(row["std"] or 0)
            ax.errorbar(mean, i, xerr=std, fmt="o", ms=9, capsize=5, color=color)
            ax.annotate(
                (
                    f"{mean:.4f} ± {std:.4f}"
                    if row["std"] not in (None, "")
                    else f"{mean:.4f}"
                ),
                (mean + std, i),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
            )
        ax.set_yticks(range(4), [r["method"] for r in rows])
        ax.set(title=f"Remove {pct}% harmful points", xlabel="Absolute loss reduction")
        ax.invert_yaxis()
        left, right = ax.get_xlim()
        ax.set_xlim(right=right * 1.32 if left >= 0 else right + 0.32 * (right - left))
        ax.margins(y=0.15)
        fig.savefig(out / f"figure_05{panel}_remove_{pct}.pdf")
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    values = check()
    if args.plot:
        plot(*values)
