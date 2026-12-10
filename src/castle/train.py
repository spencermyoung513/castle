import yaml
import torch
from castle.configs import TrainConfig
from castle.models.registry import MODEL_REGISTRY
from argparse import ArgumentParser


def train(config: TrainConfig):
    model_class = MODEL_REGISTRY[config.method.name]
    model = model_class(**config.method.hparams)
    model.fit(torch.zeros(1, 1), torch.zeros(1, 1))
    pass


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
