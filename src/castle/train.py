from contextlib import nullcontext
from inspect import signature
from pathlib import Path
from time import perf_counter

from tqdm import tqdm
import h5py
import torch
import yaml
import wandb
from dotenv import load_dotenv
from lightning.pytorch.loggers import WandbLogger
from castle.models.linear import SGDModel
from castle.helpers import filter_annoying_outputs
from castle.metrics import EvaluationMetrics
from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule
from castle.enums import SupportedEncoder
from castle.models.encoder import VLMEncoder
from castle.models.registry import MODEL_REGISTRY, save_model
from argparse import ArgumentParser


def _encode_concepts(
    encoder_name: SupportedEncoder,
    concepts_path: Path,
    batch_size: int,
    device: str = "cpu",
) -> torch.Tensor:
    concepts = [x.strip() for x in concepts_path.read_text().splitlines()]
    encoder = VLMEncoder(encoder_name, device=device)
    embeddings = []
    for i in tqdm(range(0, len(concepts), batch_size), desc="Encoding concepts"):
        batch = concepts[i : i + batch_size]
        embeddings.append(encoder.encode_texts(batch))
    return torch.cat(embeddings, dim=0)


def _prepare(config: TrainConfig) -> torch.Tensor | None:
    encoder_name = config.encoder.value
    concept_embeddings = None
    if config.concepts is not None:
        print(f"Encoding concepts with {encoder_name}")
        concept_embeddings = _encode_concepts(
            config.encoder,
            config.concepts.path,
            config.batch_size,
            device=config.device,
        )

    for split in ("train", "val", "test"):
        path = config.dataset.root_dir / f"{split}.hdf5"
        with h5py.File(path, "r") as handle:
            encoder = handle.attrs.get("encoder")
        if isinstance(encoder, bytes):
            encoder = encoder.decode("utf-8", errors="replace")
        if encoder is None:
            raise ValueError(
                f"{path} is missing encoder metadata. "
                "Regenerate the embeddings with `uv run embed "
                f"--dataset-dir {config.dataset.root_dir} "
                f"--encoder {encoder_name}`."
            )
        if not isinstance(encoder, str) or encoder != encoder_name:
            raise ValueError(
                f"{path} has embeddings from encoder {encoder!r}, "
                f"but training is configured to use {encoder_name!r}."
            )

    return concept_embeddings


def _tracking_run(
    config: TrainConfig,
    trial_idx: int,
    run_dir: Path,
    tuning: bool,
    search: str | None,
) -> wandb.Run | nullcontext[None]:
    if tuning or not config.use_wandb:
        return nullcontext()

    load_dotenv()
    seed = config.seed + trial_idx
    method = config.method.name.value
    dataset = config.dataset.name.value
    shots = config.dataset.shots
    source = config.concept_source
    stage = "winner" if search else "train"
    group = run_dir.parent.relative_to(config.runs_dir)
    hparams = signature(MODEL_REGISTRY[config.method.name]).bind_partial(
        **config.method.hparams
    )
    hparams.apply_defaults()
    return wandb.init(
        name=f"{group.parts[0]}-{source}-{method}-{config.run_name}-s{seed}",
        group=group.as_posix(),
        job_type=stage,
        tags=[dataset, f"{shots}shot" if shots else "full", source, method, stage],
        dir=str(run_dir),
        config={
            **config.model_dump(mode="json"),
            **hparams.arguments,
            "dataset_settings": config.dataset.model_dump(mode="json"),
            "dataset": dataset,
            "shots": shots or 0,
            "concepts": source,
            "method": method,
            "search": search,
            "seed": seed,
            "trial": trial_idx + 1,
        },
    )


def _fit_trial(
    config: TrainConfig,
    concept_embeddings: torch.Tensor | None,
    trial_idx: int,
    run_dir: Path,
    *,
    tuning: bool = False,
    search: str | None = None,
) -> tuple[EvaluationMetrics, float]:
    model_class = MODEL_REGISTRY[config.method.name]
    seed = config.seed + trial_idx

    print(f"Starting Trial {trial_idx + 1} (seed: {seed})")
    model = model_class(
        seed=seed,
        concept_embeddings=concept_embeddings,
        device=config.device,
        **config.method.hparams,
    )
    datamodule = EmbeddingDataModule(
        root_dir=config.dataset.root_dir,
        batch_size=config.batch_size,
        device=config.device,
        seed=seed,
        in_memory=config.dataset.in_memory,
        shots=config.dataset.shots,
    )

    with _tracking_run(config, trial_idx, run_dir, tuning, search) as experiment:
        logger = WandbLogger(experiment=experiment) if experiment is not None else None
        print(f"Fitting a {config.method.name.value} model...")
        start = perf_counter()
        model.fit(datamodule, logger=logger)
        seconds = perf_counter() - start

        val_metrics = model.evaluate(datamodule, split="val")
        if experiment is not None:
            experiment.summary["fit_seconds"] = seconds
            experiment.summary["val_ce"] = val_metrics.ce_loss
            experiment.summary["val_acc"] = val_metrics.accuracy
            if val_metrics.concept_alignment is not None:
                experiment.summary["concept_alignment"] = val_metrics.concept_alignment
            if isinstance(model, SGDModel):
                experiment.summary["sklearn/n-iter"] = int(model.classifier.n_iter_)
        if tuning:
            return val_metrics, seconds

        train_metrics = model.evaluate(datamodule, split="train")
        if experiment is not None:
            experiment.summary["train_ce"] = train_metrics.ce_loss
            experiment.summary["train_acc"] = train_metrics.accuracy
        print(f"Validation metrics (Trial {trial_idx + 1}): {val_metrics}")

        save_model(model, run_dir / "model.ckpt")
        reference = run_dir / "model.wandb"
        if experiment is not None and experiment.url:
            reference.write_text(experiment.path)
        else:
            reference.unlink(missing_ok=True)
        metrics_path = run_dir / "metrics.yaml"
        temporary = metrics_path.with_suffix(".tmp")
        temporary.write_text(
            yaml.safe_dump(
                {
                    "train": train_metrics.model_dump(),
                    "val": val_metrics.model_dump(exclude={"concept_alignment"}),
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(metrics_path)
        print(f"Saved model checkpoint to {run_dir / 'model.ckpt'}")
        print(f"Saved final metrics to {metrics_path}")
        return val_metrics, seconds


def train(
    config: TrainConfig,
    *,
    resume: bool = False,
    search: str | None = None,
    concept_embeddings: torch.Tensor | None = None,
) -> None:
    output = config.get_run_dir("train")
    config_path = output / "config.yaml"
    existing = output.exists()
    if existing:
        if not resume:
            raise FileExistsError(
                f"Run already exists: {output}. Choose a new run_name."
            )
        saved = TrainConfig.model_validate(yaml.safe_load(config_path.read_text()))
        if saved != config:
            raise ValueError("Cannot resume with a different training config.")

    pending: dict[int, Path] = {}
    for trial_idx in range(config.num_trials):
        run_dir = output / f"trial-{trial_idx + 1}"
        if (run_dir / "model.ckpt").is_file() and (run_dir / "metrics.yaml").is_file():
            continue
        pending[trial_idx] = run_dir

    if not pending:
        return
    if concept_embeddings is None:
        concept_embeddings = _prepare(config)
    if not existing:
        output.mkdir(parents=True)
        settings = config.model_dump(mode="json")
        config_path.write_text(yaml.safe_dump(settings, sort_keys=False))

    for trial_idx, run_dir in pending.items():
        run_dir.mkdir(exist_ok=resume)
        if search:
            print(
                f"Sweep | Fitting winner {trial_idx + 1}/{config.num_trials}",
                flush=True,
            )
        _fit_trial(config, concept_embeddings, trial_idx, run_dir, search=search)


def main():
    filter_annoying_outputs()
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
