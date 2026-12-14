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
from castle.helpers import filter_annoying_outputs
from castle.metrics import EvaluationMetrics
from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule
from castle.enums import SupportedEncoder
from castle.models.encoder import VLMEncoder
from castle.models.linear import SGDModel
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
    if config.use_wandb:
        load_dotenv()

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


def _fit_trial(
    config: TrainConfig,
    concept_embeddings: torch.Tensor | None,
    trial_idx: int,
    run_dir: Path,
    *,
    tuning: bool = False,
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
    )

    run = nullcontext()
    if config.use_wandb:
        hparams = signature(model_class).bind_partial(**config.method.hparams)
        hparams.apply_defaults()
        run_config = config.model_dump(mode="json")
        run_config["method"]["hparams"] = hparams.arguments
        run_config["seed"] = seed
        run_config["trial"] = trial_idx + 1
        run = wandb.init(
            name=f"{config.run_name}-trial-{trial_idx + 1}",
            group=(run_dir if tuning else run_dir.parent)
            .relative_to(config.runs_dir)
            .as_posix(),
            config=run_config,
            dir=str(run_dir),
        )

    with run as experiment:
        logger = WandbLogger(experiment=experiment) if experiment is not None else None
        print(f"Fitting a {config.method.name.value} model...")
        start = perf_counter()
        model.fit(datamodule, logger=logger)

        seconds = perf_counter() - start
        if experiment is not None:
            experiment.summary["fit-seconds"] = seconds
            if isinstance(model, SGDModel):
                experiment.summary["sklearn/n-iter"] = int(model.classifier.n_iter_)

        val_metrics = model.evaluate(datamodule, split="val")
        if tuning:
            return val_metrics, seconds

        train_metrics = model.evaluate(datamodule, split="train")
        print(f"Validation metrics (Trial {trial_idx + 1}): {val_metrics}")

        save_model(model, run_dir / "model.ckpt")
        metrics_path = run_dir / "metrics.yaml"
        metrics_path.write_text(
            yaml.safe_dump(
                {
                    "train": train_metrics.model_dump(),
                    "val": val_metrics.model_dump(exclude={"concept_alignment"}),
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved model checkpoint to {run_dir / 'model.ckpt'}")
        print(f"Saved final metrics to {metrics_path}")
        return val_metrics, seconds


def train(config: TrainConfig) -> None:
    output = config.get_run_dir("train")
    if output.exists():
        raise FileExistsError(f"Run already exists: {output}. Choose a new run_name.")
    concept_embeddings = _prepare(config)
    output.mkdir(parents=True)
    settings = config.model_dump(mode="json")
    (output / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    for trial_idx in range(config.num_trials):
        run_dir = output / f"trial-{trial_idx + 1}"
        run_dir.mkdir()
        _fit_trial(config, concept_embeddings, trial_idx, run_dir)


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
