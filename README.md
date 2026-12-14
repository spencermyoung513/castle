# castle

## Run directories

Castle derives the output directory from the config and command.

```text
<runs_dir>/<dataset.name>/<concepts.name>/<method.name>/<train|tune>/<run_name>/
```

For example, a training run with `run_name: baseline` and the following concepts saves to `runs/cifar-10/class-name-concepts/creg/train/baseline/` for CREG on CIFAR-10.

```yaml
concepts:
  name: class-name-concepts
  path: data/cifar-10/class-names.txt
```

Each run records its resolved settings in `config.yaml`. Choose a new `run_name` for a fresh run in the same directory, including when changing encoders or hyperparameters. Existing runs are never overwritten by a fresh run.

Training saves final train and validation accuracy and cross-entropy loss to `trial-<n>/metrics.yaml` alongside the model checkpoint. Concept alignment is recorded once under `train`.

## Concept alignment

For classifier weights $W$ and an orthonormal basis $Q$ for the concept span, we report

$$\rho = \frac{\|WQ\|_F^2}{\|W\|_F^2}.$$

This is the fraction of squared weight magnitude in the concept span. A uniformly random $k$-dimensional subspace in $d$ dimensions captures $k/d$ in expectation. Here $k$ is the rank of the concept embeddings. The reported value uses fitted weights, while the theoretical threshold concerns the true weights.

Older runs logged $\sqrt{\rho}$. Square each historical trial before averaging. The tuning viewer and `tune --resume` do this automatically for results without the `alignment_squared` column.

## Linear baseline

Fit scikit-learn's `SGDClassifier` directly on the cached CIFAR-10 image embeddings with

```bash
uv run train --config configs/cifar-10/class-name-concepts/linear.yaml
```

The example uses SigLIP2 embeddings, logistic loss and L2 regularization. Set `encoder` to match the cached embeddings and adjust `method.hparams.alpha` to change regularization strength. The optional `concepts` block enables alignment reporting. The classifier still fits directly on image embeddings. Omit `concepts` to skip text encoding and store the run under `none`.

## W&B training logs

Set `use_wandb: true` in the training YAML to create one W&B run per trial.
Set `WANDB_PROJECT` and, if needed, `WANDB_ENTITY` in your environment or `.env`. Authenticate with `wandb login` or set `WANDB_API_KEY`.

Use `WANDB_MODE=offline` to store runs locally.

## Hyperparameter tuning

To tune CReg on CIFAR-10, run

```bash
uv run tune --config configs/cifar-10/class-name-concepts/tune/creg.yaml
```

Put the hparams you want to hold fixed in `method.hparams` and the ones you want to tune in `method.search_space`. For example,

```yaml
method:
  name: creg
  hparams:
    num_epochs: 20
    lr: 0.01
  search_space:
    lmbda: [0.0001, 0.001, 0.01]
    gamma: [0.01, 0.1, 1, 10, 100, 1000]
```

This trains 18 models per trial. We use the same seeds for each combination of hparams and pick the one with the lowest average validation cross-entropy.

Each fit gets a row in `results.csv`. See `summary.csv` for means and standard deviations across trials. If you interrupt a run, pass `--resume` to pick up where you left off.

Tuning doesn't save checkpoints. To train with the best hparams on five new seeds, run

```bash
uv run train --config runs/cifar-10/class-name-concepts/creg/tune/initial/best.yaml
```

### Viewing sweeps

Run `uv run viewer` from the repository root to explore sweeps under `runs/<dataset>/<concepts>/<method>/tune/<run_name>/`.
Choose two axes and fix any remaining hparams with the dropdowns. Select
**Off** under **Compare with** to show a single metric. Click **Refresh** to
include new trials while tuning. The tables below the heatmaps show the
selected slice, including standard deviations and individual seeds.
