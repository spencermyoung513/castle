from argparse import ArgumentParser
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean, stdev

import polars as pl
import yaml

from castle.configs import TrainConfig, TuneConfig
from castle.datamodule import EmbeddingDataModule
from castle.evaluate import evaluate_checkpoint
from castle.helpers import filter_annoying_outputs
from castle.results import read_tuning_results
from castle.train import _fit_trial, _prepare, train


def _summarize(results: pl.DataFrame, num_trials: int) -> pl.DataFrame:
    metrics = ["val_ce", "val_acc", "concept_alignment", "fit_seconds"]
    return (
        results.group_by("candidate")
        .agg(
            pl.exclude("candidate", "seed", *metrics).first(),
            pl.col(metrics).mean().name.suffix("_mean"),
            pl.col(metrics).std().name.suffix("_std"),
            (
                (pl.col("seed").n_unique() == num_trials)
                & pl.col("val_ce").is_finite().all()
                & pl.col("val_acc").is_finite().all()
            ).alias("eligible"),
        )
        .sort(
            ["eligible", "val_acc_mean", "val_ce_mean", "candidate"],
            descending=[True, True, False, False],
        )
    )


def _boundaries(space: dict[str, list[int | float]], hparams: dict) -> list[str]:
    bounds = []
    for name, values in space.items():
        if len(values) < 2:
            continue
        value = hparams[name]
        if value == min(values):
            bounds.append(f"{name}={value} (lower bound)")
        elif value == max(values):
            bounds.append(f"{name}={value} (upper bound)")
    return bounds


def tune(
    config: TuneConfig, *, resume: bool = False, evaluate_best: bool = False
) -> None:
    run_dir = config.get_run_dir("tune")
    config_path = run_dir / "config.yaml"
    results_path = run_dir / "results.csv"
    settings = config.model_dump(mode="json")
    if resume:
        saved = TuneConfig.model_validate(yaml.safe_load(config_path.read_text()))
        if saved != config:
            raise ValueError("Cannot resume with a different tuning config.")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(yaml.safe_dump(settings, sort_keys=False))

    rows = read_tuning_results(results_path).to_dicts() if results_path.exists() else []
    completed = {(row["candidate"], row["seed"]) for row in rows}
    space = config.method.search_space
    total = prod(map(len, space.values())) * config.num_trials
    names = sorted(space)
    combinations = product(*(space[name] for name in names))
    prepared = False
    embeddings = None
    candidates: dict[int, TrainConfig] = {}
    for idx, values in enumerate(combinations, start=1):
        hparams = config.method.hparams | dict(zip(names, values))
        candidate = TrainConfig.model_validate(
            settings
            | {
                "run_name": f"{config.run_name}-candidate-{idx}",
                "method": {"name": config.method.name, "hparams": hparams},
            }
        )
        candidates[idx] = candidate
        for trial_idx in range(config.num_trials):
            seed = config.seed + trial_idx
            if (idx, seed) in completed:
                continue
            if not prepared:
                embeddings = _prepare(config)
                prepared = True
            print(f"Candidate {idx}: {hparams}")
            metrics, seconds = _fit_trial(
                candidate, embeddings, trial_idx, run_dir, tuning=True
            )
            rows.append(
                {
                    "candidate": idx,
                    "seed": seed,
                    **hparams,
                    "val_ce": metrics.ce_loss,
                    "val_acc": metrics.accuracy,
                    "concept_alignment": metrics.concept_alignment,
                    "fit_seconds": seconds,
                }
            )
            temporary = results_path.with_suffix(".tmp")
            results = pl.DataFrame(rows, strict=False)
            results.write_csv(temporary)
            temporary.replace(results_path)
            ranked = _summarize(results, config.num_trials)
            progress = f"Sweep | {len(rows)}/{total} tuning trials"
            if ranked["eligible"][0]:
                progress += f" | best val accuracy {ranked['val_acc_mean'][0]:.2%}"
            print(progress, flush=True)

    summary = _summarize(pl.DataFrame(rows, strict=False), config.num_trials)
    summary.write_csv(run_dir / "summary.csv")
    if not summary["eligible"][0]:
        raise ValueError("No candidate completed all trials with finite scores.")
    best = candidates[summary["candidate"][0]]
    best.run_name = f"{config.run_name}-best"
    best.seed += config.num_trials
    best.num_trials = 5
    best_path = run_dir / "best.yaml"
    best_path.write_text(yaml.safe_dump(best.model_dump(mode="json"), sort_keys=False))
    print(f"Saved best config to {best_path}")
    bounds = _boundaries(space, best.method.hparams)
    if bounds:
        print(f"Sweep | Boundary winner | {', '.join(bounds)}", flush=True)
    print(f"Sweep | Winner val accuracy {summary['val_acc_mean'][0]:.2%}", flush=True)
    train(best, resume=resume, concept_embeddings=embeddings, search=config.run_name)

    if evaluate_best:
        datamodule = EmbeddingDataModule(
            root_dir=best.dataset.root_dir,
            batch_size=best.batch_size,
            device=best.device,
            in_memory=best.dataset.in_memory,
        )
        accuracies = []
        for trial in range(1, best.num_trials + 1):
            ckpt = best.get_run_dir("train") / f"trial-{trial}" / "model.ckpt"
            metrics = evaluate_checkpoint(
                ckpt, datamodule, best.device, use_wandb=best.use_wandb
            )
            accuracies.append(metrics.accuracy)
        print(
            f"Sweep | Test accuracy {mean(accuracies):.2%} ± {stdev(accuracies):.2%}",
            flush=True,
        )


def main() -> None:
    filter_annoying_outputs()
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--evaluate-best",
        action="store_true",
        help="Evaluate each final trial on the test split after model selection.",
    )
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument(
        "--resume-if-exists",
        action="store_true",
        help="Resume an existing matching search or start a new one.",
    )
    args = parser.parse_args()
    config = TuneConfig.model_validate(yaml.safe_load(args.config.read_text()))
    existing = args.resume_if_exists and config.get_run_dir("tune").exists()
    tune(config, resume=args.resume or existing, evaluate_best=args.evaluate_best)


if __name__ == "__main__":
    main()
