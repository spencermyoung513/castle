from __future__ import annotations

from pathlib import Path
from typing import Literal
from typing_extensions import Self
from re import sub
from pydantic import BaseModel, field_validator, model_validator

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
    precision: Literal["bf16-mixed", "32-true"] = "32-true"

    @field_validator("name")
    def cast_to_kebab_case(cls, v: str) -> str:
        return to_kebab_case(v)


class OptimizerConfig(BaseModel):
    batch_size: int = 64
    num_epochs: int = 50
    lmbda: float = 0.01
    learning_rate: float = 1e-3
    warmup_ratio: float = 0.05
    # Only used if doing concept subspace regularization.
    gamma: float = 1.0
    # Only used if training post-hoc CBM.
    alpha: float = 0.99


class ModelConfig(BaseModel):
    encoder: SupportedEncoder = "google/siglip2-base-patch16-224"
    concepts: Path | None = None
    classifier_type: Literal["linear", "post-hoc-cbm"] = "linear"

    @field_validator("concepts")
    def validate_concepts_path(cls, v: Path | None) -> Path | None:
        if v is not None and not v.is_file():
            raise ValueError(f"concepts file not found: {v}")
        return v

    @model_validator(mode="after")
    def validate_pcbm_gets_concept_embeddings(self) -> Self:
        if self.classifier_type == "post-hoc-cbm" and self.concepts is None:
            raise ValueError(
                "concepts are not specified but classifier_type is 'post-hoc-cbm', which is not allowed"
            )
        return self


class DataConfig(BaseModel):
    data_dir: Path = Path("data/cifar10")
    cache_dir: Path = Path("cache")
    val_ratio: float = 0.1
    k_shots: int | None = None

    @field_validator("k_shots")
    def validate_k_shots(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError(f"If specified, k_shots must be >= 1, got {v}")
        return v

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
