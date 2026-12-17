from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import polars as pl
import yaml

from castle.configs import ShotCount, TrainConfig, TuneConfig
from castle.datamodule import EmbeddingDataModule
from castle.evaluate import evaluate_checkpoint
from castle.results import read_tuning_results
from castle.training import fit_trial, prepare_experiment, train
from castle.tuning.grid import boundaries, extensions
from castle.tuning.trial_reuse import (
    remove_previous_winners,
    reusable_trials,
    trial_key,
)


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


class Search:
    def __init__(self, config: TuneConfig, resume: bool, dry_run: bool) -> None:
        self.config = config
        self.resume = resume
        self.dry_run = dry_run
        self.cache = reusable_trials(config)
        self.imported = self.missing = 0
        self.path = config.get_run_dir("tune")
        config_path = self.path / "config.yaml"
        self.results_path = self.path / "results.csv"
        if resume:
            previous = yaml.safe_load(config_path.read_text())
            if (
                previous.get("expand_rounds")
                and "gamma" in previous["method"]["search_space"]
            ):
                previous.setdefault("expansion_factors", {"gamma": 10.0})
            if TuneConfig.model_validate(previous) != config:
                raise ValueError("Cannot resume with a different tuning config.")
        elif not dry_run:
            self.path.mkdir(parents=True, exist_ok=False)
            settings = config.model_dump(mode="json")
            config_path.write_text(yaml.safe_dump(settings, sort_keys=False))

        self.rows = []
        if resume and self.results_path.exists():
            self.rows = read_tuning_results(self.results_path).to_dicts()
        self.completed = {(row["candidate"], row["seed"]) for row in self.rows}
        self.space = {k: list(v) for k, v in config.method.search_space.items()}
        self.names = sorted(self.space)
        self.embeddings = None
        self.prepared = False
        self.candidates: dict[tuple, TrainConfig] = {}
        self.history: list[dict] = []
        self.pending = self.grid()
        self.additions: dict[str, float] = {}

    def grid(self) -> list[tuple]:
        return [
            values
            for values in product(*(self.space[k] for k in self.names))
            if values not in self.candidates
        ]

    def trial(self, candidate: TrainConfig, idx: int, trial_idx: int) -> None:
        seed = self.config.seed + trial_idx
        if (idx, seed) in self.completed:
            return
        hparams = candidate.method.hparams
        cached = self.cache.get(trial_key(hparams, seed))
        if cached is not None:
            row = cached | {"candidate": idx}
            self.imported += 1
        elif self.dry_run:
            self.missing += 1
            return
        else:
            if not self.prepared:
                self.embeddings = prepare_experiment(self.config)
                self.prepared = True
            print(f"Candidate {idx}: {hparams}")
            metrics, seconds = fit_trial(
                candidate, self.embeddings, trial_idx, self.path, tuning=True
            )
            row = {
                "candidate": idx,
                "seed": seed,
                **hparams,
                "val_ce": metrics.ce_loss,
                "val_acc": metrics.accuracy,
                "concept_alignment": metrics.concept_alignment,
                "fit_seconds": seconds,
            }
            if self.config.reuse_from:
                row["source_run"] = self.config.run_name
        self.rows.append(row)
        if not self.dry_run:
            temporary = self.results_path.with_suffix(".tmp")
            pl.DataFrame(self.rows, strict=False, infer_schema_length=None).write_csv(
                temporary
            )
            temporary.replace(self.results_path)

    def run_round(self) -> None:
        config = self.config
        total = (len(self.candidates) + len(self.pending)) * config.num_trials
        for values in self.pending:
            idx = len(self.candidates) + 1
            hparams = config.method.hparams | dict(zip(self.names, values))
            candidate = TrainConfig.model_validate(
                config.model_dump(mode="json")
                | {
                    "run_name": f"{config.run_name}-candidate-{idx}",
                    "method": {"name": config.method.name, "hparams": hparams},
                }
            )
            self.candidates[values] = candidate
            for trial_idx in range(config.num_trials):
                self.trial(candidate, idx, trial_idx)
            if not self.dry_run and len(self.rows) <= total:
                print(
                    f"Sweep | {config.method.name.value} {len(self.rows)}/{total} trials",
                    flush=True,
                )

        if self.missing:
            return
        # On resume, replay the decision without looking at later rounds.
        current = pl.DataFrame(self.rows, strict=False, infer_schema_length=None)
        current = current.filter(pl.col("candidate") <= len(self.candidates))
        self.summary = _summarize(current, config.num_trials)
        if not self.summary["eligible"][0]:
            raise ValueError("No candidate completed all trials with finite scores.")
        self.best = list(self.candidates.values())[self.summary["candidate"][0] - 1]
        self.additions = extensions(
            self.space, self.best.method.hparams, config.expansion_factors
        )

    def decide(self, reason: str | None) -> None:
        additions = {} if reason else self.additions
        winner = self.best.method.hparams
        decision = {
            "round": len(self.history),
            "candidates": len(self.candidates),
            "winner": winner,
            "val_acc": self.summary["val_acc_mean"][0],
            "boundaries": boundaries(self.space, winner),
            "added": additions,
            "stop": reason,
        }
        for name, value in additions.items():
            self.space[name].append(value)
        if additions:
            self.pending = self.grid()
        self.history.append(decision)
        if (
            not self.dry_run
            and len(self.rows) <= len(self.candidates) * self.config.num_trials
        ):
            temporary = self.path / "expansion.tmp"
            temporary.write_text(yaml.safe_dump(self.history, sort_keys=False))
            temporary.replace(self.path / "expansion.yaml")
            print(
                f"Sweep | {self.config.method.name.value} | {reason or additions}",
                flush=True,
            )


def run_search(
    search: Search, evaluate_best: bool, cleanup: bool
) -> tuple[int, int, int]:
    config = search.config
    if cleanup and not (evaluate_best and config.reuse_from):
        raise ValueError("Cleanup requires evaluation and explicit source runs")

    for round_idx in range(config.expand_rounds + 1):
        search.run_round()
        if search.missing or not config.expand_rounds:
            break
        reason = None
        if not search.additions:
            reason = "no expandable boundary"
        elif round_idx == config.expand_rounds:
            reason = "round limit"
        search.decide(reason)
        if reason:
            break

    if not search.dry_run:
        fit_winner(search, evaluate_best)
        if cleanup:
            remove_previous_winners(config, search.best)
    return len(search.completed), search.imported, search.missing


def tune(
    config: TuneConfig, *, resume: bool = False, evaluate_best: bool = False
) -> None:
    run_search(Search(config, resume, False), evaluate_best, False)


def fit_winner(search: Search, evaluate_best: bool) -> None:
    run_dir = search.path
    best = search.best
    config = search.config
    summary = search.summary
    summary.write_csv(run_dir / "summary.csv")
    best.run_name = f"{config.run_name}-best"
    best.seed += config.num_trials
    best.num_trials = 5
    best_path = run_dir / "best.yaml"
    best_path.write_text(yaml.safe_dump(best.model_dump(mode="json"), sort_keys=False))
    print(f"Saved best config to {best_path}")
    bounds = boundaries(search.space, best.method.hparams)
    if bounds:
        print(f"Sweep | Boundary winner | {', '.join(bounds)}", flush=True)
    print(f"Sweep | Winner val accuracy {summary['val_acc_mean'][0]:.2%}", flush=True)
    train(
        best,
        resume=search.resume,
        concept_embeddings=search.embeddings,
        search=config.run_name,
    )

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


@dataclass(frozen=True, kw_only=True)
class TuneOptions:
    expand_rounds: int | None = None
    reuse_from: tuple[str, ...] = ()
    reuse_if_present: tuple[str, ...] = ()
    local: bool = False
    dry_run: bool = False
    cleanup: bool = False
    evaluate_best: bool = False
    resume: bool = False
    resume_if_exists: bool = False
    run_name: str | None = None


def execute(
    path: Path, options: TuneOptions, *, shots: ShotCount | None = None
) -> tuple[int, int, int]:
    settings = yaml.safe_load(path.read_text())
    if shots is not None:
        settings["dataset"]["shots"] = None if shots == "full" else shots
    if options.expand_rounds is not None:
        settings["expand_rounds"] = options.expand_rounds
    if options.run_name is not None:
        settings["run_name"] = options.run_name
    if options.local:
        settings["use_wandb"] = False
    config = TuneConfig.model_validate(settings)
    directory = config.get_run_dir("tune")
    if options.reuse_from or options.reuse_if_present:
        settings["reuse_from"] = list(options.reuse_from) + [
            name
            for name in options.reuse_if_present
            if (directory.with_name(name) / "results.csv").is_file()
        ]
        config = TuneConfig.model_validate(settings)
    existing = options.resume_if_exists and directory.exists()
    search = Search(config, options.resume or existing, options.dry_run)
    done, reused, pending = run_search(search, options.evaluate_best, options.cleanup)
    print(f"Sweep | {path} | completed {done}, reusable {reused}, pending {pending}")
    return done, reused, pending
