# DIF · Directional Influence Functions

**Constraint-Aware Influence Estimation in Deep Constrained Learning**

Xin Wang, R. Tyrrell Rockafellar, and Xuegang (Jeff) Ban

DIF estimates how a constrained model changes when training examples are removed. The examples below compare the estimate with leave-one-out retraining.

![Toy example showing the loss contours, feasible boundary and parameter changes](docs/toy.png)

## Quick start

Use Python 3.11 or 3.12. From the repository root, run the following commands in a terminal.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

The default command runs on CPU without downloading datasets. It executes the two notebooks, plots the saved MNIST results and writes PDFs to `outputs/`. Run a single example with `python scripts/run.py toy`, `python scripts/run.py regression` or `python scripts/run.py mnist`.

## MNIST with the pretrained FairCNN

Use the [bundled checkpoint](experiments/mnist/weights/faircnn.pth) to evaluate the model on CPU or GPU. The first command below installs the additional dependencies. The second downloads MNIST, prepares the imbalanced split and evaluates the saved model without training.

```bash
python -m pip install -r experiments/mnist/requirements.txt
python scripts/run_mnist.py evaluate --pretrained
```

Expect 96.98% test accuracy and cross-entropy near 2.250712 for test image 2488. See the [MNIST guide](experiments/mnist/README.md) for full training, convergence checks, leave-one-out comparisons, removal experiments and the separate TensorFlow experiment for Figure 4.

## Reproduction guide

| Goal | Starting point |
| --- | --- |
| Recreate all nine PDFs | Run `python scripts/run.py`. Figures 1, 3 and 6 use the notebooks. Figures 4 and 5 use the included CSVs. |
| Recompute Figure 4 | Follow the [TensorFlow instructions](experiments/mnist/README.md#figure-4) for 100 leave-one-out trials. |
| Recompute Figure 5 | Run the [PyTorch stages](experiments/mnist/README.md#reproduce-the-pytorch-experiments) `prepare`, `rank` and `remove`. The included plots show one run per method and deletion size. |
| Rebuild Table 1 | Run `python scripts/export_mnist.py --table1 results/tables/mnist_loo.csv` or [select the rows from a new run](experiments/mnist/README.md#table-1). |
| Inspect Tables 2 and 3 | These tables contain the reported results only. |

The reference MNIST runs used Python 3.12, PyTorch 2.9.1 with torchvision 0.24.1 on an RTX 4090, and TensorFlow 2.16.1 on CPU. Floating-point arithmetic and sample rankings can vary across devices.

## Experiments and results

| Paper | Code and results |
| --- | --- |
| Figure 1 · Toy example | [Notebook](notebooks/01_toy.ipynb) · [Figure](results/figures/figure_01_toy.pdf) |
| Figures 3 and 6 · Linear regression | [Notebook](notebooks/03_regression.ipynb) · [IF](results/figures/figure_03a_if.pdf) · [DIF](results/figures/figure_03b_dif.pdf) · [Section 5.1](results/figures/figure_03b_section_5_1.pdf) · [ρ](results/figures/figure_06a_rho.pdf) · [k](results/figures/figure_06b_k.pdf) |
| Figure 4 and Table 1 · MNIST | [Training guide](experiments/mnist/README.md) · [Scatter plot](results/figures/figure_04_mnist.pdf) · [Table 1](results/tables/table_01.csv) |
| Figure 5 · Counterfactual retraining | [Code](scripts/run_mnist.py) · [2% removal](results/figures/figure_05a_remove_2.pdf) · [10% removal](results/figures/figure_05b_remove_10.pdf) |
| Table 2 · NGSIM PINN | [Table 2](results/tables/table_02.csv) |
| Table 3 · FairFace ResNet-50 | [Table 3](results/tables/table_03.csv) |

To edit the examples interactively, run `jupyter lab notebooks` and execute cells from top to bottom. To verify the saved results with Python alone, run `python scripts/check_results.py`.

The [TensorFlow implementation](experiments/mnist_tf/) includes code adapted from Pang Wei Koh and Percy Liang's influence functions project under its [MIT license](experiments/mnist_tf/LICENSE.md).
