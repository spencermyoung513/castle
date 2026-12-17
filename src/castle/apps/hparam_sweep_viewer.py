import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import streamlit as st
import yaml
from matplotlib.figure import Figure

from castle.results import read_tuning_results

METRICS = {
    "val_acc": "Validation accuracy ↑",
    "concept_alignment": "Concept alignment (ρ)",
    "val_ce": "Validation cross-entropy ↓",
    "fit_seconds": "Fit time (s) ↓",
}


def summary(
    space: dict[str, list], results: pl.DataFrame, history: list[dict] | None = None
) -> pl.DataFrame:
    # Match candidate numbering in tune, including trials that haven't started.
    names = sorted(space)
    axes = {name: list(space[name]) for name in names}
    candidates = dict.fromkeys(product(*axes.values()))
    for decision in history or []:
        if "point" in decision:
            candidates[tuple(decision["point"][k] for k in names)] = None
            continue
        if not decision["added"]:
            continue
        for name, value in decision["added"].items():
            axes[name].append(value)
        candidates.update(dict.fromkeys(product(*axes.values())))
    grid = pl.DataFrame(
        list(candidates),
        schema=names,
        infer_schema_length=None,
        orient="row",
        strict=False,
    ).with_row_index("candidate", offset=1)
    stats = results.group_by("candidate").agg(
        pl.col("seed").n_unique().alias("trials"),
        pl.col(*METRICS).mean().name.suffix("_mean"),
        pl.col(*METRICS).std().name.suffix("_std"),
    )
    return grid.join(stats, on="candidate", how="left").with_columns(
        pl.col("trials").fill_null(0)
    )


def heatmap(
    data: pl.DataFrame,
    space: dict[str, list],
    x: str,
    y: str | None,
    metric: str,
    trials: int,
) -> Figure:
    xs = space[x]
    ys = space[y] if y is not None else [None]
    cells = {
        (row[x], row[y] if y is not None else None): row for row in data.to_dicts()
    }
    values = np.array(
        [[cells.get((a, b), {}).get(metric + "_mean") for a in xs] for b in ys],
        dtype=float,
    )
    fig = Figure(
        figsize=(max(6, len(xs) * 1.1 + 2), max(3, len(ys) * 0.7 + 1)),
        layout="constrained",
    )
    ax = fig.subplots()
    cmap = "viridis_r" if metric in ("val_ce", "fit_seconds") else "viridis"
    ax.set_facecolor("#eef1f5")
    image = ax.imshow(values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xs)), labels=xs)
    if y is None:
        ax.set_yticks([])
    else:
        ax.set_yticks(range(len(ys)), labels=ys)
    ax.set(xlabel=x, ylabel=y)
    fig.colorbar(image, ax=ax, shrink=0.9)
    for i, b in enumerate(ys):
        for j, a in enumerate(xs):
            value = values[i][j]
            count = cells.get((a, b), {}).get("trials", 0)
            label, color = "—", "#566070"
            if np.isfinite(value):
                places = max(0, 7 - len(f"{value:.0f}"))
                label = f"{value:z.{places}f}"
                if places:
                    label = label.rstrip("0").rstrip(".")
                if len(label) > 8 or (label == "0" and value != 0):
                    label = f"{value:.1e}"
                r, g, blue, _ = image.to_rgba(value)
                color = (
                    "black" if 0.299 * r + 0.587 * g + 0.114 * blue > 0.5 else "white"
                )
            if 0 < count < trials:
                label += f"\n({count}/{trials})"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    return fig


def find_sweeps(root: Path) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    for path in sorted(root.glob("*/*/*/tune/*/config.yaml")):
        dataset, source, model, _, name = path.parent.relative_to(root).parts
        models = runs.setdefault(dataset, {}).setdefault(source, {})
        models.setdefault(model, {})[name] = path.parent
    return runs


def view() -> None:
    st.set_page_config(page_title="Castle · Sweeps", layout="wide")
    title, refresh = st.columns([5, 1])
    title.title("Sweep explorer")
    refresh.button("Refresh")
    runs = find_sweeps(Path("runs"))
    if not runs:
        st.info("No sweeps found in runs/.")
        return

    left, concepts, middle, right = st.columns(4)
    dataset = left.selectbox("Dataset", list(runs))
    source = concepts.selectbox("Concepts", list(runs[dataset]))
    models = runs[dataset][source]
    model = middle.selectbox("Model", list(models))
    run = right.selectbox("Run", list(models[model]))
    run_dir = models[model][run]
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    space = config["method"]["search_space"]
    trials = config["num_trials"]
    path = run_dir / "results.csv"
    if not path.exists():
        st.info("Waiting for the first trial. Click Refresh to check again.")
        return
    results = read_tuning_results(path)
    expansion = run_dir / "expansion.yaml"
    history = yaml.safe_load(expansion.read_text()) if expansion.exists() else []
    data = summary(space, results, history)
    if history:
        space = {name: sorted(data[name].unique()) for name in space}
    total = data.height * trials
    st.progress(
        results.height / total, text=f"{results.height} of {total} trials completed"
    )

    if len(space) >= 2:
        left, right = st.columns(2)
        x = left.selectbox("X axis", list(reversed(space)))
        y = right.selectbox("Y axis", [name for name in space if name != x])
        for name in space:
            if name not in (x, y):
                value = st.selectbox(name, space[name])
                data = data.filter(pl.col(name) == value)
    elif space:
        x = next(iter(space))
        y = None

    if space:
        metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
        st.pyplot(heatmap(data, space, x, y, metric, trials))
        st.caption(
            "Cells show trial means. Partial cells include the trial count. A dash indicates missing data."
        )

    with st.expander("Individual trials"):
        st.dataframe(
            results.join(data.select("candidate"), on="candidate", how="semi"),
            hide_index=True,
        )


def launch(path: str) -> None:
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            path,
            "--server.address=localhost",
            "--browser.gatherUsageStats=false",
        ],
    )


def main() -> None:
    launch(__file__)


if __name__ == "__main__":
    view()
