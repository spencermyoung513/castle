from argparse import ArgumentParser
from decimal import Decimal
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import polars as pl
import yaml

from castle.configs import TrainConfig, TuneConfig
from castle.datamodule import EmbeddingDataModule
from castle.evaluate import evaluate_checkpoint
from castle.helpers import filter_annoying_outputs
from castle.results import read_tuning_results
from castle.reuse import remove_previous_winners, reusable_trials, trial_key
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


def _extensions(
    space: dict[str, list[int | float]],
    winner: dict[str, int | float],
    factors: dict[str, float],
) -> dict[str, float]:
    additions = {}
    for name, factor in factors.items():
        values = space.get(name, [])
        if len(values) < 2:
            continue
        value = winner[name]
        if value == min(values):
            proposal = float(Decimal(str(value)) / Decimal(str(factor)))
        elif value == max(values):
            proposal = float(Decimal(str(value)) * Decimal(str(factor)))
        else:
            continue
        if isfinite(proposal) and proposal > 0 and proposal not in values:
            additions[name] = proposal
    return additions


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
                self.embeddings = _prepare(self.config)
                self.prepared = True
            print(f"Candidate {idx}: {hparams}")
            metrics, seconds = _fit_trial(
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
        self.additions = _extensions(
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
            "boundaries": _boundaries(self.space, winner),
            "added": additions,
            "stop": reason,
        }
        for name, value in additions.items():
            self.space[name].append(value)
        if additions and self.config.matched:
            # One joint step per method keeps the budgets equal even at a corner.
            point = {k: additions.get(k, winner[k]) for k in self.names}
            decision["point"] = point
            self.pending = [tuple(point.values())]
        elif additions:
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


def run_searches(
    searches: list[Search], evaluate_best: bool, cleanup: bool
) -> list[tuple[int, int, int]]:
    if cleanup and not (evaluate_best and all(s.config.reuse_from for s in searches)):
        raise ValueError("Cleanup requires evaluation and explicit source runs")
    first = searches[0].config
    if len(searches) != (2 if first.matched else 1):
        raise ValueError("Matched expansion requires two searches")
    for search in searches:
        config = search.config
        if (
            config.matched != first.matched
            or config.dataset != first.dataset
            or config.concepts != first.concepts
            or config.encoder != first.encoder
            or config.expand_rounds != first.expand_rounds
            or config.num_trials != first.num_trials
            or config.seed != first.seed
            or len(search.pending) != len(searches[0].pending)
        ):
            raise ValueError(
                "Matched searches require equal settings and candidate counts"
            )

    for round_idx in range(first.expand_rounds + 1):
        for search in searches:
            search.run_round()
        if any(search.missing for search in searches) or not first.expand_rounds:
            break
        reason = None
        if not all(search.additions for search in searches):
            reason = "no expandable boundary"
        elif round_idx == first.expand_rounds:
            reason = "round limit"
        for search in searches:
            search.decide(reason)
        if reason:
            break

    if not searches[0].dry_run:
        for search in searches:
            fit_winner(search, evaluate_best)
        if cleanup:
            for search in searches:
                remove_previous_winners(search.config, search.best)
    return [(len(s.completed), s.imported, s.missing) for s in searches]


def tune(
    config: TuneConfig, *, resume: bool = False, evaluate_best: bool = False
) -> None:
    run_searches([Search(config, resume, False)], evaluate_best, False)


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
    bounds = _boundaries(search.space, best.method.hparams)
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


def execute(
    path: Path,
    rounds: int | None,
    sources: list[str],
    optional: list[str],
    local: bool,
    matched: bool,
    dry_run: bool,
    cleanup: bool,
    evaluate: bool,
    resume: bool = False,
    resume_if_exists: bool = True,
) -> list[tuple[int, int, int]]:
    paths = [path]
    if matched:
        if path.stem != "creg":
            raise ValueError("Use a creg config as the first matched method")
        paths.append(path.with_name("pcbm-h.yaml"))
    searches = []
    for current in paths:
        settings = yaml.safe_load(current.read_text())
        if rounds is not None:
            settings["expand_rounds"] = rounds
            if rounds:
                settings["run_name"] += f"-expand-{rounds}"
        if matched:
            settings["matched"] = True
            settings["run_name"] += "-matched"
        if local:
            settings["use_wandb"] = False
        config = TuneConfig.model_validate(settings)
        directory = config.get_run_dir("tune")
        if sources or optional:
            settings["reuse_from"] = sources + [
                name
                for name in optional
                if (directory.with_name(name) / "results.csv").is_file()
            ]
            config = TuneConfig.model_validate(settings)
        existing = resume_if_exists and directory.exists()
        searches.append(Search(config, resume or existing, dry_run))
    reports = run_searches(searches, evaluate, cleanup)
    for current, (done, reused, pending) in zip(paths, reports):
        print(
            f"Sweep | {current} | completed {done}, reusable {reused}, pending {pending}"
        )
    return reports


def main() -> None:
    filter_annoying_outputs()
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--evaluate-best",
        action="store_true",
        help="Evaluate each final trial on the test split after model selection.",
    )
    parser.add_argument(
        "--expand-rounds", type=int, help="Maximum rounds of grid expansion"
    )
    parser.add_argument(
        "--reuse-from", action="append", default=[], help="Source run (repeatable)"
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove verified superseded local winners",
    )
    parser.add_argument("--local", action="store_true", help="Disable W&B logging")
    parser.add_argument(
        "--dry-run", action="store_true", help="Count reused and pending trials"
    )
    parser.add_argument("--matched", action="store_true", help="Pair CREG and PCBM-h")
    parser.add_argument("--reuse-if-present", action="append", default=[])
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument(
        "--resume-if-exists",
        action="store_true",
        help="Resume an existing matching search or start a new one.",
    )
    args = parser.parse_args()
    execute(
        args.config,
        args.expand_rounds,
        args.reuse_from,
        args.reuse_if_present,
        args.local,
        args.matched,
        args.dry_run,
        args.cleanup,
        args.evaluate_best,
        args.resume,
        args.resume_if_exists,
    )


if __name__ == "__main__":
    main()
