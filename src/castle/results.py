from pathlib import Path

import polars as pl


def read_tuning_results(path: Path) -> pl.DataFrame:
    results = pl.read_csv(path, schema_overrides={"concept_alignment": pl.Float64})
    if "alignment_squared" in results.columns:
        return results.drop("alignment_squared")
    # Legacy trials stored the norm ratio. Convert before computing summary stats.
    return results.with_columns(pl.col("concept_alignment").pow(2))
