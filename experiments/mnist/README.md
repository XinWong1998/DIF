# MNIST training and attribution

Run from the repository root with Python 3.11 or 3.12. The PyTorch experiments use test image 2488 and the [FairCNN checkpoint](weights/faircnn.pth). It contains the original model state, dual variable and configuration. MNIST downloads on first use.

```bash
python -m pip install -r requirements.txt -r experiments/mnist/requirements.txt
python scripts/run_mnist.py evaluate --pretrained
```

Evaluation runs without optimizer updates. Expect 96.98% accuracy, a multiplier of 0.04040719 and cross-entropy near 2.250712 on image 2488 (label 2, prediction 6).

## Reproduce the PyTorch experiments

Use a GPU for retraining. Preview commands with the first line. The second runs preparation, a convergence check, 100 leave-one-out experiments, ranking and eight group deletions. Even with pretrained weights this requires millions of full-batch updates.

```bash
python scripts/run_mnist.py --pretrained --dry-run
python scripts/run_mnist.py --pretrained
```

To run individual stages, use the commands below. For Figure 5 alone run `prepare`, `rank` and `remove`. Keep the same checkpoint and output directory across stages. Pass `--checkpoint PATH` to use your own baseline.

```bash
python scripts/run_mnist.py prepare
python scripts/run_mnist.py sanity --pretrained
python scripts/run_mnist.py loo --pretrained
python scripts/run_mnist.py rank --pretrained
python scripts/run_mnist.py remove --pretrained --random-seed 42
```

All stages write to `outputs/faircnn/` by default. Choose a fresh `--out` directory per independent trial. Repeating a stage replaces its outputs.

| Stage | Procedure |
| --- | --- |
| prepare | Reserve the first 5,000 examples for validation. Sample 10% of the remaining training set with NumPy seed 0. Retain 20% of digit 0 and shuffle with seed 42. The result has 5,071 images including 107 zeros. |
| sanity | Run 10,000 full-batch SGD updates without deletions, tracking the target and training loss. Check whether the absolute training loss change is below 0.001. Discard these updates. |
| loo | Use Lagrangian Hessian-vector products with damping 0.02 and solver seed 42. Remove each of the 100 highest absolute DIF scores separately and retrain for 30,000 steps starting at learning rate 0.0001. Evaluate the fixed-multiplier baseline on those same IDs with μ = 0.045 and damping 0.06. |
| rank | Save 5,000 ranked examples per method. TracIn uses cross-entropy gradients at fixed-dual snapshots. TRAK centers the projected features and normalizes each row to unit length. It averages signed scores for projection seeds 1, 2 and 3 before ranking, using the negative true-class margin, dimension 512, eight projections per seed and ridge 0.0005. |
| remove | Remove 100 or 500 examples with the most negative scores, or sample uniformly without replacement. Restart each trial from the baseline with the multiplier frozen and run 50,000 full-batch SGD steps at learning rate 0.000001. |

The leave-one-out stage writes the two comparison NPZ files and `mnist_loo.csv`. Each deletion trial saves the removed IDs and both losses in JSON. The Figure 5 CSV and PDFs use baseline minus retrained cross-entropy in loss units. A negative value means loss increased. A single run leaves the standard deviation blank. To compute means and sample standard deviations from multiple completed runs, use the following command.

```bash
python scripts/run_mnist.py summarize --runs outputs/run1 outputs/run2 --out outputs/summary
```

## Train a new baseline

```bash
python scripts/run_mnist.py prepare --out outputs/run1
python scripts/run_mnist.py train --seed 17 --out outputs/run1
```

The example seed controls PyTorch initialization and shuffling. Omit it for automatic seeding. The checkpoint stores the seed. Run the remaining stages with the same `--out` and omit `--pretrained`. Running `python scripts/run_mnist.py --out outputs/run1` reuses an existing baseline or trains one if needed, then runs all comparisons.

Stage 1 uses 100,000 primal–dual epochs, batch size 500, tolerance 0.01 and initial primal and dual rates 0.001 and 0.01. Both rates decay tenfold at epochs 10,000 and 20,000. Training switches to full batches at 20,000 and from Adam to momentum SGD after epoch 40,000. The multiplier stays in [0, 10]. Stage 2 freezes it for 500,000 full-batch SGD updates at learning rate 0.000001, momentum 0.9 and weight decay 0.001.

## Table 1

Rebuild the ten rows from the included 100-example CSV. The archived penalty estimate averages the two columns `mu0_a` and `mu0_b`.

```bash
python scripts/export_mnist.py --table1 results/tables/mnist_loo.csv
```

After running the PyTorch `loo` stage, use the following command to select the same ten training IDs from a new run. It uses the single fixed-multiplier estimate from that run. The command checks that all ten IDs are present.

```bash
python scripts/export_mnist.py --table1 outputs/faircnn/mnist_loo.csv --out outputs/faircnn
```

## Figure 4

The three-group TensorFlow CNN uses test image 7432. In a separate Python 3.11 or 3.12 environment, run the following commands from the repository root. The bundled checkpoint provides the model after one million training steps. Each retraining check uses 30,000 steps. Omit `--pretrained` to start from scratch. For predictions alone, run `python mnist_cg.py --pretrained --predict-only` to write `output/predictions.csv`.

```bash
python -m venv .venv-tf
source .venv-tf/bin/activate
cd experiments/mnist_tf
python -m pip install -r requirements.txt
python mnist_cg.py --pretrained
cd ../..
python scripts/export_mnist.py --scatter experiments/mnist_tf/output/mnist_small_fair_cnn_combined_loss_retraining-100_cg.npz --plot
deactivate
```

The export writes `outputs/export/figure_04.csv` and `outputs/export/figure_04_mnist.pdf` from the new measurements. The reference run used CPU TensorFlow 2.16.1. To force CPU execution on Linux or macOS, prefix the training command with `CUDA_VISIBLE_DEVICES=""`.
