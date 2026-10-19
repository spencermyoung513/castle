from argparse import ArgumentParser
from argparse import Namespace
import os
import lightning as L
from dotenv import load_dotenv
import yaml
from lightning.pytorch.loggers import WandbLogger

from castle.configs import TrainingConfig
from castle.datamodule import EmbeddingDataModule
from castle.classifier import LinearClassifier
from castle.helpers import fix_random_seed, get_ckpt_callbacks


def main(config: TrainingConfig):
    load_dotenv(override=True)

    wandb_project = os.getenv("WANDB_PROJECT")
    wandb_entity = os.getenv("WANDB_ENTITY")
    wandb_api_key = os.getenv("WANDB_API_KEY")

    if not wandb_project or not wandb_entity or not wandb_api_key:
        raise ValueError(
            "WANDB_PROJECT, WANDB_ENTITY, and WANDB_API_KEY must be set in the local environment."
        )

    datamodule = EmbeddingDataModule(
        dataset=config.dataset,
        encoder_name=config.model.encoder,
        batch_size=config.optimizer.batch_size,
        device=config.run.device,
        data_dir=config.data.data_dir,
        cache_dir=config.data.cache_dir,
        val_ratio=config.data.val_ratio,
    )
    datamodule.setup()
    assert datamodule.embed_dim is not None
    assert datamodule.num_classes is not None

    for i in range(config.run.num_trials):
        fix_random_seed(i)

        # TODO: Support MLP classifier, concept regularization, etc.
        model = LinearClassifier(
            input_dim=datamodule.embed_dim,
            num_classes=datamodule.num_classes,
            device=config.run.device,
            learning_rate=config.optimizer.learning_rate,
            lmbda=config.optimizer.lmbda,
            warmup_ratio=config.optimizer.warmup_ratio,
        )
        logger = WandbLogger(
            name=config.run.name,
            project=wandb_project,
            entity=wandb_entity,
        )
        ckpt_dir = config.run.ckpt_dir / config.run.name / f"version_{i}"
        callbacks = get_ckpt_callbacks(ckpt_dir)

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


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    main(TrainingConfig(**config))
