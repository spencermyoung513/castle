from argparse import ArgumentParser

import yaml

from castle.configs import TrainConfig
from castle.helpers import filter_annoying_outputs
from castle.training import train


def main() -> None:
    filter_annoying_outputs()
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    train(TrainConfig(**config))


if __name__ == "__main__":
    main()
