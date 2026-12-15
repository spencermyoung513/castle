# CASTLE

This is the official code for the Concept-ASsisTed LEarning (CASTLE) repository.

This README walks through how you can run an experiment in this repository for a given dataset. Throughout, we will use CIFAR-10 as a running example.

## Prepare the dataset

Before doing anything, we need the data to be downloaded and split into train/val/test splits. For CIFAR10, you can do this with the following command:

```bash
uv run python scripts/download_and_split_cifar10.py
```

You can then generate embeddings for this data (which will be used by all classifiers) via:

```bash
uv run embed --dataset-dir data/cifar-10
```

This will create three files within `data/cifar-10`: `train.hdf5`, `val.hdf5` and `test.hdf5`.
The embed script defaults to using SIGLIP as the image encoder. You can change this as needed through `--encoder`.

## Train a baseline model

```bash
uv run train --config configs/cifar-10/class-name-concepts/linear.yaml
```

This fits a linear classifier on the image embeddings. You can adjust any needed hyperparameters through `method.hparams` in the config.

Each experiment saves two files: `model.ckpt` and `metrics.yaml` at a location determined by the config's directory tree: `runs/cifar-10/class-name-concepts/linear/train/baseline/trial-<n>/`.

CReg and the residual head of PCBM-H use early stopping during training and tuning. By default, training stops after 20 epochs without an increase of more than 0.0001 in validation accuracy, or after 1,000 epochs. Evaluation and saving use the first weights to achieve the highest validation accuracy, even if the improvement was smaller than the threshold.

To override these defaults, set `patience`, `min_delta`, or `num_epochs` under `method.hparams`. Setting `num_epochs` to zero for PCBM-H skips residual training.

## Run hyperparameter tuning

Some models, like CReg, require hyperparameter tuning. You can do this through our `tune` workflow:

```bash
uv run tune --config configs/cifar-10/class-name-concepts/tune/creg.yaml
```

This script tries every combination indicated in the config's `method.search_space` field (while holding `method.hparams` fixed). The candidate with the highest mean validation accuracy wins. Lower mean validation cross-entropy breaks ties. The winner gets automatically trained across five fresh seeds, and results will be found in `runs/cifar-10/class-name-concepts/creg/`:

| Path | Contents |
| --- | --- |
| `tune/initial/results.csv` | One row per candidate and seed |
| `tune/initial/summary.csv` | Ranked candidates with means and standard deviations |
| `tune/initial/best.yaml` | Training config for the winner |
| `train/initial-best/trial-<n>/` | Checkpoint and metrics for each final trial |

All run directories include the `config.yaml` that produced their results.

To resume an interrupted search or final training, repeat the tune command with `--resume`. Completed trials are skipped and unfinished trials restart. For a fresh run or a changed config, choose a new `run_name`.

To explore results while / after a search runs, use our viewing tool:

```bash
uv run sweep-viewer
```

The viewer shows one metric at a time and defaults to validation accuracy.

## Run experiments

To tune, fit and evaluate every configured method for one setting, use the directory name under `configs/`:

```bash
uv run python scripts/run_experiments.py cifar-10-1shot --jobs 2
```

To run 1, 2, 4, 8 and 16 shots in order, followed by the full training set, pick the script for your dataset:

```bash
uv run python scripts/run_cifar10_experiments.py --jobs 2
uv run python scripts/run_cifar100_experiments.py --jobs 2
```

Use `--jobs` or `-j` to limit concurrent searches within each setting (default 1). Add `--dry-run` to preview commands. Each search writes a separate log under `runs/logs/`. The terminal shows tuning progress, best validation accuracy, winner trials, test accuracy (mean ± sample standard deviation), and elapsed time. A boundary warning flags winning values at the minimum or maximum of a search range. If a search fails, the wrapper continues through the remaining settings, lists failed configs, and exits with a nonzero status. Repeat the same command to resume.

## Evaluate on the test set

The experiment scripts pass `--resume-if-exists` and `--evaluate-best` to `uv run tune`. After validation selects the winning configuration for each method, the script evaluates all five final trials and saves `model.test.yaml` beside each checkpoint. With `use_wandb: true`, it also updates `test_acc` and `test_ce` on each trial’s original W&B run if the checkpoint has a `model.wandb` file. Rerunning the script refreshes these results even when training is already complete.

For each frozen checkpoint, evaluation fits a single temperature on validation examples by minimizing cross-entropy over temperatures from 0.001 to 1000. Test `ce_loss` and W&B `test_ce` use the calibrated probabilities. The YAML also records `uncalibrated_ce_loss` and `temperature` (W&B `test_ce_uncalibrated` and `temperature`). Training and tuning metrics remain uncalibrated. Temperature scaling leaves predicted classes and concept alignment unchanged.

To evaluate a checkpoint on the test split of a dataset, try something like:

```bash
for ckpt in runs/cifar-10/class-name-concepts/creg/train/initial-best/trial-*/model.ckpt; do
  uv run evaluate --dataset-dir data/cifar-10 --ckpt "$ckpt"
done
```

Each call will write a `model.test.yaml` alongside the checkpoint.

## Run few-shot experiments

Set `dataset.shots` in a run's config to control the number of training examples included per class. Omitting `shots` uses all training data.

Each trial shuffles examples within each class using its seed and takes the first `shots` examples. With the same seed and embeddings, methods see the same examples and smaller samples are subsets of larger ones. Validation and test splits are held constant.

The configs cover 1, 2, 4, 8 and 16 shots for `linear`, `creg`, `pcbm` and `pcbm-h`.

## Track runs with W&B

To enable wandb tracking, add this top-level setting to your training or tuning YAML file.

```yaml
use_wandb: true
```

For this to work, you need to specify a wandb project and API key in your .env file:

```dotenv
WANDB_PROJECT=castle
WANDB_API_KEY=your-key-here
```

Note that during hyperparameter tuning runs, we do not log to wandb during the grid search (only the winning configuration's five subsequent trials get logged).

In W&B, filter **Job Type** to `winner` for sweep winners or `train` for standalone, one-off training runs. Select a dataset and shot count (`0` means full data), then group by **Group** to compare seeds.

Add `--wandb` to `uv run evaluate` to update the original online run with `test_acc` and `test_ce`. This requires the `model.wandb` file beside the checkpoint.
