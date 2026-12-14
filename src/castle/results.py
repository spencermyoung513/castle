from pathlib import Path

import polars as pl


def read_tuning_results(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, schema_overrides={"concept_alignment": pl.Float64})
