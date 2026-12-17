from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from castle.enums import SupportedConceptModel, SupportedDataset, SupportedEncoder


class MethodConfig(BaseModel):
    name: SupportedConceptModel
    hparams: dict


ShotCount = int | Literal["full"]


def parse_shots(value: str) -> ShotCount:
    if value == "full":
        return "full"
    if not value.isdecimal() or int(value) < 1:
        raise ValueError("Expected a positive shot count or full")
    return int(value)


class DatasetConfig(BaseModel):
    name: SupportedDataset
    root_dir: Path
    in_memory: bool = False
    shots: int | None = Field(
        default=None, gt=0, strict=True, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_embeddings_exist(self):
        root_dir = self.root_dir
        required_files = ["train.hdf5", "val.hdf5", "test.hdf5"]
        for file_name in required_files:
            if not (root_dir / file_name).exists():
                raise ValueError(f"Missing required embedding file: {file_name}")
        return self


class ConceptsConfig(BaseModel):
    name: str
    path: Path

    @model_validator(mode="after")
    def validate_concepts(self) -> "ConceptsConfig":
        if self.name == "none":
            raise ValueError("none is reserved for runs without concepts")
        if self.path.suffix != ".txt":
            raise ValueError("concepts.path must be a .txt file")
        return self


class TrainConfig(BaseModel):
    run_name: str
    dataset: DatasetConfig
    concepts: ConceptsConfig | None = None
    encoder: SupportedEncoder
    method: MethodConfig
    runs_dir: Path = Path("runs")
    seed: int = 1998
    num_trials: int = 1
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    batch_size: int = 1
    use_wandb: bool = False

    @model_validator(mode="after")
    def validate_run(self) -> "TrainConfig":
        if self.concepts is None and self.method.name != SupportedConceptModel.LINEAR:
            raise ValueError("concepts are required for this method")
        for name in (self.run_name, self.concept_source):
            if not name.strip() or name == ".." or Path(name).name != name:
                raise ValueError(f"Expected a single directory name, got {name!r}")
        return self

    @property
    def concept_source(self) -> str:
        return self.concepts.name if self.concepts else "none"

    def get_run_dir(self, stage: Literal["train", "tune"]) -> Path:
        dataset = self.dataset.name.value
        if self.dataset.shots is not None:
            dataset += f"-{self.dataset.shots}shot"
        return (
            self.runs_dir
            / dataset
            / self.concept_source
            / self.method.name.value
            / stage
            / self.run_name
        )


class TuneMethodConfig(MethodConfig):
    search_space: dict[str, list[int | float]]


class TuneConfig(TrainConfig):
    run_name: str = "baseline"
    method: TuneMethodConfig
    reuse_from: list[str] = Field(default_factory=list)
    expand_rounds: int = Field(default=0, ge=0)
    expansion_factors: dict[str, Annotated[float, Field(gt=1, allow_inf_nan=False)]] = (
        Field(default_factory=dict)
    )

    @model_validator(mode="after")
    def validate_search_space(self) -> "TuneConfig":
        from inspect import signature

        from castle.models.registry import MODEL_REGISTRY

        for name in self.reuse_from:
            if (
                not name.strip()
                or name == ".."
                or Path(name).name != name
                or name == self.run_name
            ):
                raise ValueError(f"Invalid source run: {name}")
        space = self.method.search_space
        if not space or self.num_trials < 1:
            raise ValueError("Tuning requires a search space and at least one trial.")
        defaults = {"alpha": 10.0, "l2_penalty": 10.0, "lmbda": 10.0, "gamma": 2.0}
        for name in self.expansion_factors:
            if name not in defaults or name not in space:
                raise ValueError(f"Cannot expand {name} in this search space")
        for name, values in space.items():
            if name in defaults:
                self.expansion_factors.setdefault(name, defaults[name])
            if not values or len(values) != len(set(values)):
                raise ValueError(
                    f"Expected a nonempty list of unique values for {name}"
                )
            if name in self.method.hparams:
                raise ValueError(f"{name} is both fixed and tuned")
        try:
            signature(MODEL_REGISTRY[self.method.name]).bind(
                seed=self.seed,
                device=self.device,
                concept_embeddings=None,
                **self.method.hparams,
                **space,
            )
        except TypeError as error:
            raise ValueError(str(error)) from error
        return self
