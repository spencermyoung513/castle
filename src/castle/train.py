from argparse import ArgumentParser
from argparse import Namespace
import os
import lightning as L
from dotenv import load_dotenv
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger

from castle.configs import TrainingConfig
from castle.datamodule import EmbeddingDataModule
from castle.classifiers import (
    ConceptRegularizedLinearClassifier,
    LinearClassifier,
    PostHocCBMClassifier,
)
from castle.encoder import VLMEncoder
from castle.helpers import fix_random_seed, get_ckpt_callbacks, load_concept_texts


def _embed_concepts(config: TrainingConfig) -> torch.Tensor | None:
    if config.model.concepts is None:
        return None
    texts = load_concept_texts(config.model.concepts)
    encoder = VLMEncoder(config.model.encoder, device=config.run.device)
    embeddings = encoder.encode_texts(texts).detach().cpu()
    del encoder
    return embeddings


def _require_wandb() -> tuple[str, str]:
    wandb_project = os.getenv("WANDB_PROJECT")
    wandb_entity = os.getenv("WANDB_ENTITY")
    wandb_api_key = os.getenv("WANDB_API_KEY")
    if not wandb_project or not wandb_entity or not wandb_api_key:
        raise ValueError(
            "WANDB_PROJECT, WANDB_ENTITY, and WANDB_API_KEY must be set in the local environment."
        )
    return wandb_project, wandb_entity


def _wandb_logger(config: TrainingConfig, project: str, entity: str) -> WandbLogger:
    return WandbLogger(
        name=config.run.name,
        project=project,
        entity=entity,
        config=config.model_dump(mode="json"),
    )


def _uses_concept_regularization(config: TrainingConfig) -> bool:
    return (
        config.model.concepts is not None
        and config.model.classifier_type != "post-hoc-cbm"
    )


def _train_concept_regularized(
    config: TrainingConfig,
    datamodule: EmbeddingDataModule,
    concept_embeddings: torch.Tensor,
    logger: WandbLogger,
    trial: int,
) -> None:
    assert datamodule.embed_dim is not None
    assert datamodule.num_classes is not None
    model = ConceptRegularizedLinearClassifier(
        embed_dim=datamodule.embed_dim,
        concept_embeddings=concept_embeddings,
        num_classes=datamodule.num_classes,
        device=config.run.device,
        learning_rate=config.optimizer.learning_rate,
        lmbda=config.optimizer.lmbda,
        gamma=config.optimizer.gamma,
        warmup_ratio=config.optimizer.warmup_ratio,
    )
    ckpt_dir = config.run.ckpt_dir / config.run.name / f"version_{trial}"
    callbacks = [
        *get_ckpt_callbacks(ckpt_dir),
        LearningRateMonitor(logging_interval="step"),
    ]
    trainer = L.Trainer(
        accelerator=config.run.device,
        min_epochs=config.optimizer.num_epochs,
        max_epochs=config.optimizer.num_epochs,
        log_every_n_steps=5,
        check_val_every_n_epoch=1,
        enable_model_summary=False,
        callbacks=callbacks,
        logger=logger,
        precision=config.run.precision,
    )
    trainer.fit(model=model, datamodule=datamodule)


def _train_sklearn(
    config: TrainingConfig,
    datamodule: EmbeddingDataModule,
    concept_embeddings: torch.Tensor | None,
    logger: WandbLogger,
    trial: int,
) -> None:
    train_x, train_y = datamodule.load_split("train")
    val_x, val_y = datamodule.load_split("val")
    # Config ``lmbda`` is sklearn's penalty coefficient. Config ``alpha`` is the
    # elastic-net mixing ratio used by the post-hoc CBM.
    if config.model.classifier_type == "post-hoc-cbm":
        if concept_embeddings is None:
            raise ValueError("post-hoc CBM requires concept embeddings")
        model = PostHocCBMClassifier(
            concept_embeddings,
            alpha=config.optimizer.lmbda,
            l1_ratio=config.optimizer.alpha,
            seed=trial,
        )
    else:
        model = LinearClassifier(alpha=config.optimizer.lmbda, seed=trial)
    model.fit(train_x, train_y)

    train_acc = float(np.mean(model.predict(train_x) == train_y))
    val_acc = float(np.mean(model.predict(val_x) == val_y))
    path = config.run.ckpt_dir / config.run.name / f"version_{trial}" / "model.joblib"
    model.save(path)
    logger.log_metrics({"train/acc": train_acc, "val/acc": val_acc})
    logger.experiment.finish()
    print(
        f"{config.run.name} version_{trial}: "
        f"train_acc={train_acc * 100:.2f}%  val_acc={val_acc * 100:.2f}%  "
        f"saved {path}",
        flush=True,
    )


def train(config: TrainingConfig):
    load_dotenv(override=True)
    wandb_project, wandb_entity = _require_wandb()

    datamodule = EmbeddingDataModule(
        encoder_name=config.model.encoder,
        batch_size=config.optimizer.batch_size,
        device=config.run.device,
        data_dir=config.data.data_dir,
        cache_dir=config.data.cache_dir,
        val_ratio=config.data.val_ratio,
        k_shots=config.data.k_shots,
    )
    datamodule.setup()
    assert datamodule.embed_dim is not None
    assert datamodule.num_classes is not None

    concept_embeddings = _embed_concepts(config)
    if concept_embeddings is not None:
        if concept_embeddings.shape[-1] != datamodule.embed_dim:
            raise ValueError(
                f"Concept embed dim {concept_embeddings.shape[-1]} != "
                f"data embed dim {datamodule.embed_dim}"
            )

    for trial in range(config.run.num_trials):
        fix_random_seed(trial)
        logger = _wandb_logger(config, wandb_project, wandb_entity)
        if _uses_concept_regularization(config):
            assert concept_embeddings is not None
            _train_concept_regularized(
                config, datamodule, concept_embeddings, logger, trial
            )
        else:
            _train_sklearn(config, datamodule, concept_embeddings, logger, trial)


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainingConfig(**config))


if __name__ == "__main__":
    main()
