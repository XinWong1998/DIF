"""Run the CPU examples and write plots to outputs/."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(path):
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=900, kernel_name="python3")
    client.execute(cwd=str(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "example",
        choices=["toy", "regression", "mnist", "all"],
        nargs="?",
        default="all",
    )
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    for name, file in (("toy", "01_toy"), ("regression", "03_regression")):
        if args.example in ("all", name):
            print(f"Running {name}...", flush=True)
            run_notebook(ROOT / "notebooks" / f"{file}.ipynb")
    if args.example in ("all", "mnist"):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_results.py"), "--plot"],
            check=True,
        )
    print(f"Plots saved in {ROOT / 'outputs'}")
