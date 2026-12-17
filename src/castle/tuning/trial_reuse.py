from math import isfinite
from pathlib import Path
from shutil import rmtree

import yaml

from castle.configs import TrainConfig, TuneConfig
from castle.metrics import TestMetrics
from castle.results import read_tuning_results


def trial_key(hparams: dict, seed: int) -> tuple:
    return seed, tuple(sorted(hparams.items()))


def reusable_trials(config: TuneConfig) -> dict[tuple, dict]:
    trials = {}
    for name in config.reuse_from:
        source = config.get_run_dir("tune").with_name(name)
        saved = TuneConfig.model_validate(
            yaml.safe_load((source / "config.yaml").read_text())
        )
        # Tracking, grid ranges and trial counts do not affect a single fit.
        fields = {"dataset", "encoder", "concepts", "device", "batch_size"}
        if (
            saved.run_name != name
            or saved.model_dump(include=fields) != config.model_dump(include=fields)
            or saved.method.name != config.method.name
            or saved.method.hparams != config.method.hparams
            or saved.method.search_space.keys() != config.method.search_space.keys()
        ):
            raise ValueError(f"Incompatible tuning source: {source}")
        results = read_tuning_results(source / "results.csv")
        for row in results.iter_rows(named=True):
            hparams = {k: row[k] for k in saved.method.search_space}
            for key, value in saved.method.hparams.items():
                if row[key] != value:
                    raise ValueError(f"Inconsistent {key} in {source}")
                hparams[key] = value
            if not saved.seed <= row["seed"] < saved.seed + saved.num_trials:
                raise ValueError(f"Unexpected seed in {source}")
            if isfinite(row["val_acc"]) and isfinite(row["val_ce"]):
                key = trial_key(hparams, row["seed"])
                trials.setdefault(key, row | {"source_run": name})
    return trials


def _check_metrics(path: Path) -> None:
    results = yaml.safe_load((path / "metrics.yaml").read_text())
    test = TestMetrics.model_validate(
        yaml.safe_load((path / "model.test.yaml").read_text())
    )
    for metrics in (results["train"], results["val"], test.model_dump()):
        if not 0 <= metrics["accuracy"] <= 1 or not isfinite(metrics["ce_loss"]):
            raise ValueError(f"Invalid metrics in {path}")
    if not isfinite(test.uncalibrated_ce_loss) or not 0 < test.temperature < float(
        "inf"
    ):
        raise ValueError(f"Invalid test metrics in {path}")


def remove_previous_winners(config: TuneConfig, best: TrainConfig) -> None:
    # Called only after evaluate_checkpoint has loaded all five checkpoints.
    output = best.get_run_dir("train")
    saved = TrainConfig.model_validate(
        yaml.safe_load((output / "config.yaml").read_text())
    )
    if saved != best or best.num_trials != 5:
        raise ValueError(f"Unexpected replacement config in {output}")
    for trial in range(1, 6):
        path = output / f"trial-{trial}"
        if not (path / "model.ckpt").stat().st_size:
            raise ValueError(f"Empty checkpoint in {path}")
        _check_metrics(path)

    pending = []
    for name in config.reuse_from:
        previous = output.with_name(f"{name}-best")
        if not previous.exists():
            continue
        source = config.get_run_dir("tune").with_name(name)
        old = TrainConfig.model_validate(
            yaml.safe_load((source / "best.yaml").read_text())
        )
        actual = TrainConfig.model_validate(
            yaml.safe_load((previous / "config.yaml").read_text())
        )
        if (
            previous.is_symlink()
            or previous.samefile(output)
            or previous != old.get_run_dir("train")
            or actual != old
        ):
            raise ValueError(f"Unexpected previous winner in {previous}")
        allowed = {"config.yaml"} | {f"trial-{i + 1}" for i in range(old.num_trials)}
        files = {
            "model.ckpt",
            "model.ckpt.type",
            "model.wandb",
            "model.test.yaml",
            "metrics.yaml",
            "wandb",
        }
        for entry in previous.iterdir():
            if entry.name not in allowed or entry.is_symlink():
                raise ValueError(f"Unexpected winner artifact: {entry}")
            if entry.is_dir() and any(f.name not in files for f in entry.iterdir()):
                raise ValueError(f"Unexpected files in {entry}")
        pending.append(previous)

    for previous in pending:
        print(f"Sweep | Removing superseded winner {previous}", flush=True)
        rmtree(previous)
