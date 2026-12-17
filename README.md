# CASTLE

This is the official code for the Concept-ASsisTed LEarning (CASTLE) project.

## Prepare the dataset

To download a dataset, split it into train/val/test, and embed the images with SigLIP2 Base, run:

```bash
uv run python scripts/download/<dataset-name>.py
uv run embed --dataset-dir data/<dataset-name>
```

The embeddings will be saved to `data/<dataset-name>/`.

> To see supported datasets, pan through the [download scripts](scripts/download/).

## Train a model

The example configs log to [W&B](#track-runs-with-wb) by default. To train locally, set `use_wandb: false` in your config.

Then, from the terminal, run

```bash
uv run train --config path/to/your/config
```

Checkpointed weights and results will be saved in `runs/dataset/path/to/your/config/trial-k` (note the preservation of nested directories). Here, `k` is a 1-indexed integer indicating which trial's weights/metrics are contained in the specific path (if you specify more than one trial in your config, look for `trial-1`, `trial-2`, and so on).

## Run experiments

We support basic grid search hyperparameter tuning. To set this up, first put together a tuning config like [this file](configs/cifar-10/class-name-concepts/tune/creg.yaml). The search will try out every parameter combination defined by `method.search_space` in the config, with the winner selected by validation accuracy. We then train that optimal configuration on five new seeds. Add `--evaluate-best` to also evaluate these five "winner" trials on the test set. You can control the number of shots per class using `--shots` (pass multiple values to run experiments for various values of k shots), and `--local` turns off WandB logging (this is already automatically disabled for the hparam sweep, but not for the "winner" training runs).

For example:

```bash
uv run tune --config path/to/your/tuning-config --shots 1 --local --evaluate-best
```

To run a hparam sweep for multiple methods / concept sets, pass a directory of configs to `--config` instead of a single file. The command finds YAML files in `tune/` directories under that path, then runs independent hparam tunes for each:

```bash
uv run tune --config configs/cifar-10 --shots 1 2 4 8 16 full \
    --expand-rounds 3 --local --evaluate-best --resume-if-exists
```

Use `--expand-rounds` to limit how many times the search grid can expand when the best hyperparameters lie on a boundary.

Add `--jobs 2` to run two configs at a time within each shot count. Sweep logs go to `runs/logs/`. Use `--dry-run` to preview a sweep or count trials for a single search.

Use `--resume-if-exists` to resume compatible runs and start missing ones. Use `--resume` to require an existing run.

Tuning defaults to `baseline` as the run name for WandB (and when saving the run locally). Set `run_name` in the tuning YAML or pass `--run-name <name-here>` to override it for all methods.

## View results

We have put together a few web apps for inspecting model scores. The first shows how a model fared on the validation split across different hparam combinations:

```bash
uv run sweep-viewer
```

The second compares runs based on their test split performance:

```bash
uv run results-viewer
```

## Using Weights and Biases

To connect any run to Weights and Biases, set `use_wandb: true` in the config, and omit `--local` at the command line.

For this to work, you will need to setup a `.env` file with the following entries:

```dotenv
WANDB_PROJECT=castle
WANDB_API_KEY=your-key-here
```
