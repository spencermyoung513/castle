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
from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule
from castle.enums import SupportedEncoder
from castle.models.encoder import VLMEncoder
from castle.models.pcbm import PostHocConceptBottleneckModel
from castle.models.registry import MODEL_REGISTRY, save_model
from argparse import ArgumentParser

import logging
import warnings
from lightning.pytorch.utilities.warnings import PossibleUserWarning


def _configure_output_filters() -> None:
    warnings.filterwarnings("ignore", category=PossibleUserWarning)
    warnings.filterwarnings(
        "ignore",
        message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
        category=FutureWarning,
        module=r"^lightning\.pytorch\.utilities\._pytree$",
    )
    logging.getLogger("lightning.pytorch.utilities.rank_zero").addFilter(
        lambda record: (
            not record.getMessage().startswith(
                "💡 Tip: For seamless cloud logging and experiment tracking"
            )
        )
    )
    # SigLIP 2's default text config warns before the checkpoint config is loaded.
    siglip2_token_warnings = {
        f"Model config: {token} must be `None` or an integer within the vocabulary "
        f"(between 0 and 31999), got {token_id}. This may result in unexpected behavior."
        for token, token_id in (("bos_token_id", 49406), ("eos_token_id", 49407))
    }
    logging.getLogger("transformers.configuration_utils").addFilter(
        lambda record: record.getMessage() not in siglip2_token_warnings
    )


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


def train(config: TrainConfig):
    if config.use_wandb:
        load_dotenv()

    encoder_name = config.encoder.value
    print(f"Encoding concepts with {encoder_name}")
    concept_embeddings = _encode_concepts(
        config.encoder, config.concepts_path, config.batch_size, device=config.device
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

    model_class = MODEL_REGISTRY[config.method.name]
    for trial_idx in range(config.num_trials):
        run_dir = config.runs_dir / config.run_name / f"trial-{trial_idx + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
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
                group=config.run_name,
                config=run_config,
                dir=str(run_dir),
            )

        with run as experiment:
            logger = (
                WandbLogger(experiment=experiment) if experiment is not None else None
            )
            print(f"Fitting a {config.method.name.value} model...")
            start = perf_counter()
            model.fit(datamodule, logger=logger)

            if experiment is not None:
                experiment.summary["fit-seconds"] = perf_counter() - start
                if isinstance(model, PostHocConceptBottleneckModel):
                    experiment.summary["sklearn/n-iter"] = int(model.classifier.n_iter_)

            print("Finished fitting. Computing final train and validation metrics...")
            train_metrics = model.evaluate(datamodule, split="train")
            val_metrics = model.evaluate(datamodule, split="val")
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


def main():
    _configure_output_filters()
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
