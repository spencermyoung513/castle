from __future__ import annotations

from pathlib import Path
from typing import Literal
from re import sub
from pydantic import BaseModel, field_validator

from castle.encoder import SupportedEncoder


def to_snake_case(string: str) -> str:
    return "_".join(
        sub(
            "([A-Z][a-z]+)", r" \1", sub("([A-Z]+)", r" \1", string.replace("-", " "))
        ).split()
    ).lower()


class RunConfig(BaseModel):
    name: str
    log_dir: Path = Path("logs")
    ckpt_dir: Path = Path("ckpt")
    num_trials: int = 1
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    precision: Literal["bf16-mixed", "fp16", "fp32"] = "bf16-mixed"

    @field_validator("name")
    def cast_to_snake_case(cls, v: str) -> str:
        return to_snake_case(v)


class OptimizerConfig(BaseModel):
    batch_size: int = 64
    num_epochs: int = 50
    lmbda: float = 0.01
    learning_rate: float = 1e-3
    warmup_ratio: float = 0.05


class ModelConfig(BaseModel):
    encoder: SupportedEncoder = "google/siglip2-base-patch16-224"
    concepts: Path | None = None
    classifier_type: Literal["linear", "mlp"] = "linear"


class DataConfig(BaseModel):
    data_dir: Path = Path("data")
    cache_dir: Path = Path("cache")
    val_ratio: float = 0.1


class TrainingConfig(BaseModel):
    run: RunConfig
    optimizer: OptimizerConfig
    model: ModelConfig
    data: DataConfig = DataConfig()
    dataset: Literal["cifar10", "cifar100"] = "cifar10"
