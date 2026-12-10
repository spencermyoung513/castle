import yaml
from castle.configs import TrainConfig
from castle.datamodule import EmbeddingDataModule
from castle.models.registry import MODEL_REGISTRY
from argparse import ArgumentParser


def train(config: TrainConfig):
    model_class = MODEL_REGISTRY[config.method.name]
    for trial_idx in range(config.num_trials):
        run_dir = config.runs_dir / config.run_name / f"trial-{trial_idx + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed = config.seed + trial_idx
        model = model_class(**config.method.hparams)
        datamodule = EmbeddingDataModule(
            root_dir=config.dataset.root_dir,
            batch_size=config.batch_size,
            device=config.device,
            num_workers=config.num_workers,
            seed=seed,
        )
        model.fit(datamodule)
        metrics = model.validate(datamodule)
        print(f"Trial {trial_idx} metrics: {metrics}")
        model.save(run_dir / "model.ckpt")


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
