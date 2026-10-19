from __future__ import annotations

from pathlib import Path
from typing import Literal
from re import sub
from pydantic import BaseModel, field_validator

from castle.encoder import SupportedEncoder


def to_kebab_case(string: str) -> str:
    return "-".join(
        sub(
            "([A-Z][a-z]+)",
            r" \1",
            sub("([A-Z]+)", r" \1", string.replace("-", " ").replace("_", " ")),
        ).split()
    ).lower()


class RunConfig(BaseModel):
    name: str
    ckpt_dir: Path = Path("ckpt")
    num_trials: int = 1
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    precision: Literal["bf16-mixed", "fp16", "fp32"] = "bf16-mixed"

    @field_validator("name")
    def cast_to_kebab_case(cls, v: str) -> str:
        return to_kebab_case(v)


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
    data_dir: Path = Path("data/cifar10")
    cache_dir: Path = Path("cache")
    val_ratio: float = 0.1

    @field_validator("data_dir")
    def validate_dataset_dir(cls, v: Path) -> Path:
        if v.name not in ("cifar10", "cifar100"):
            raise ValueError(
                f"data_dir name must be 'cifar10' or 'cifar100', got {v.name!r}"
            )
        return v


class TrainingConfig(BaseModel):
    run: RunConfig
    optimizer: OptimizerConfig
    model: ModelConfig
    data: DataConfig = DataConfig()
