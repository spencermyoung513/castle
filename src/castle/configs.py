from pathlib import Path
from typing import Literal
from pydantic import BaseModel, model_validator

from castle.enums import SupportedDataset, SupportedEncoder, SupportedConceptModel


class MethodConfig(BaseModel):
    name: SupportedConceptModel
    hparams: dict


class DatasetConfig(BaseModel):
    name: SupportedDataset
    root_dir: Path

    @model_validator(mode="after")
    def validate_embeddings_exist(self):
        root_dir = self.root_dir
        required_files = ["train.hdf5", "val.hdf5", "test.hdf5"]
        for file_name in required_files:
            if not (root_dir / file_name).exists():
                raise ValueError(f"Missing required embedding file: {file_name}")
        return self


class TrainConfig(BaseModel):
    run_name: str
    dataset: DatasetConfig
    concepts_path: Path
    encoder: SupportedEncoder
    method: MethodConfig
    runs_dir: Path = Path("runs")
    seed: int = 1998
    num_trials: int = 1
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    precision: Literal["16", "32"] = "32"
    batch_size: int = 1
    num_workers: int = 0

    @model_validator(mode="after")
    def validate_concepts_path(self):
        concepts_path = self.concepts_path
        if concepts_path.suffix != ".txt":
            raise ValueError("concepts_path must be a .txt file")
        return self
