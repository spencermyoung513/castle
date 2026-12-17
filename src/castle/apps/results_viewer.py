import csv
import re
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import streamlit as st
import yaml

from castle.apps.hparam_sweep_viewer import launch

METHODS = {"linear": "Linear", "pcbm": "PCBM", "pcbm-h": "PCBM-H", "creg": "CReg"}
COLORS = ["#79869e", "#d78622", "#5661d6", "#00977d"]
METRICS = {
    "accuracy": "Test accuracy",
    "concept_alignment": "Concept alignment",
    "ce_loss": "Calibrated test cross-entropy",
    "uncalibrated_ce_loss": "Uncalibrated test cross-entropy",
}


def find_results(root: Path) -> dict[str, dict[str, dict[int, dict[str, Path]]]]:
    results: dict[str, dict[str, dict[int, dict[str, Path]]]] = {}
    for path in sorted(root.glob("*/*/linear/train/*-best")):
        folder = path.parents[2]
        if not all(
            (folder / method / "train" / path.name).is_dir() for method in METHODS
        ):
            continue
        run_name = path.name.removesuffix("-best")
        datasets = results.setdefault(run_name, {})
        dataset, _, shots = re.fullmatch(
            r"(.+?)(-(\d+)shot)?", folder.parent.name
        ).groups()
        datasets.setdefault(dataset, {}).setdefault(int(shots or 0), {})[
            folder.name
        ] = folder
    return results


def read_winners(folder: Path, run_name: str) -> list[dict[str, str]]:
    rows = []
    for method, label in METHODS.items():
        search = folder / method / "tune" / run_name
        config = yaml.safe_load((search / "config.yaml").read_text())
        best = yaml.safe_load((search / "best.yaml").read_text())
        params = best["method"]["hparams"]
        tuned = config["method"]["search_space"]
        with (search / "summary.csv").open(newline="") as file:
            # The tuner ranks eligible candidates by accuracy, then cross-entropy.
            winner = next(csv.DictReader(file), None)
        if not winner or any(float(winner[k]) != v for k, v in params.items()):
            raise ValueError(f"Missing or inconsistent validation results for {label}")
        rows.append(
            {
                "Method": label,
                "Validation accuracy": f"{float(winner['val_acc_mean']):.2%}",
                "Selected hyperparameters": ", ".join(
                    f"{k}={params[k]}" for k in tuned
                ),
                "Fixed hyperparameters": ", ".join(
                    f"{k}={v}" for k, v in params.items() if k not in tuned
                )
                or "—",
            }
        )
    return rows


def read_trials(folder: Path, run_name: str, metric: str) -> pl.DataFrame:
    trials = []
    seeds = set()
    for method, label in METHODS.items():
        run = folder / method / "train" / f"{run_name}-best"
        config = yaml.safe_load((run / "config.yaml").read_text())
        seeds.add(config["seed"])
        if config["num_trials"] != 5 or len(seeds) != 1:
            raise ValueError("Expected five matching final seeds for all four methods.")
        for i in range(5):
            path = run / f"trial-{i + 1}" / "model.test.yaml"
            value = float(yaml.safe_load(path.read_text())[metric])
            if not np.isfinite(value):
                raise ValueError(f"Invalid {metric} in {path}")
            trials.append({"method": label, "seed": config["seed"] + i, "value": value})
    return pl.DataFrame(trials)


def boxplot(data: pl.DataFrame, metric: str) -> alt.LayerChart:
    methods = list(METHODS.values())
    fmt = ".2%" if metric in ("accuracy", "concept_alignment") else ".4f"
    x = alt.X(
        "method:N",
        sort=methods,
        title=None,
        axis=alt.Axis(labelAngle=0, labelPadding=12),
    )
    y = alt.Y(
        field="value",
        type="quantitative",
        title=METRICS[metric],
        scale=alt.Scale(zero=False),
        axis=alt.Axis(format=fmt, tickCount=7, titlePadding=14),
    )
    color = alt.Color(
        "method:N", legend=None, scale=alt.Scale(domain=methods, range=COLORS)
    )
    # Keep the five-number summary and the points in one dataset on every rerun.
    value = pl.col("value")
    data = data.with_columns(
        minimum=value.min().over("method"),
        q1=value.quantile(0.25).over("method"),
        median=value.median().over("method"),
        q3=value.quantile(0.75).over("method"),
        maximum=value.max().over("method"),
    )
    base = alt.Chart(data).encode(x=x, color=color)
    summary = base.transform_filter(alt.datum.seed == data["seed"].min())
    whiskers = summary.mark_rule().encode(y=y.copy().field("minimum"), y2="maximum:Q")
    caps = [
        summary.mark_tick(orient="horizontal", size=22, thickness=1.5).encode(
            y=y.copy().field(field)
        )
        for field in ("minimum", "maximum")
    ]
    boxes = summary.mark_bar(size=64, opacity=0.35).encode(
        y=y.copy().field("q1"), y2="q3:Q"
    )
    median = summary.mark_tick(orient="horizontal", size=64, thickness=2).encode(
        y=y.copy().field("median"), color=alt.value("#536178")
    )
    points = base.encode(
        y=y,
        tooltip=[
            alt.Tooltip("method:N", title="Method"),
            alt.Tooltip("seed:O", title="Seed"),
            alt.Tooltip("value:Q", title=METRICS[metric], format=fmt),
        ],
    )
    # Fixed pixel offsets keep the points centered on the box at any chart width.
    dots = [
        points.transform_filter(alt.datum.seed == seed).mark_circle(
            xOffset=(i - 2) * 10, size=75, opacity=1, stroke="white", strokeWidth=1
        )
        for i, seed in enumerate(data["seed"].unique().sort())
    ]
    return (
        alt.layer(whiskers, *caps, boxes, median, *dots)
        .properties(height=350)
        .configure_view(stroke=None)
    )


def view() -> None:
    st.set_page_config(page_title="Castle · Results", layout="wide")
    st.title("Method comparison")
    runs = find_results(Path("runs"))
    if not runs:
        st.info("No runs with winners for all methods found in runs/.")
        return

    names = sorted(runs, key=lambda name: (name != "baseline", name))
    run_name = st.selectbox("Run", names)
    datasets = runs[run_name]
    left, middle, right, metric_column = st.columns([1, 0.8, 1.3, 1.4])
    dataset = left.selectbox("Dataset", list(datasets), format_func=str.upper)
    sizes = datasets[dataset]
    shots = middle.selectbox(
        "Shots per class",
        sorted(sizes, key=lambda n: n or float("inf")),
        format_func=lambda n: str(n) if n else "Full",
    )
    sources = sizes[shots]
    source = right.selectbox("Concept set", list(sources))
    metric = metric_column.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    try:
        data = read_trials(sources[source], run_name, metric)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        st.warning(f"Cannot compare all 20 trials. {error}")
        return

    with st.container(border=True):
        st.altair_chart(
            boxplot(data, metric),
            width="stretch",
            key=f"{run_name}/{dataset}/{shots}/{source}/{metric}",
        )
        st.caption(
            "Each dot is one final seed. Hover for its value. Boxes span the middle 50%, "
            "the line marks the median, and whiskers show the minimum and maximum."
        )
    with st.expander("Validation-selected hyperparameters"):
        st.caption(
            "Each row shows the validation winner used for all five final trials."
        )
        try:
            st.table(read_winners(sources[source], run_name))
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            st.warning(f"Cannot load validation winners. {error}")

    fmt = ".2%" if metric in ("accuracy", "concept_alignment") else ".4f"
    seeds = data["seed"].unique().sort()
    table = data.pivot(on="seed", index="method", values="value", maintain_order=True)
    summary = data.group_by("method", maintain_order=True).agg(
        pl.col("value").mean().alias("Mean"),
        pl.col("value").std().alias("SD"),
    )
    table = summary.join(table, on="method", maintain_order="left").rename(
        {"method": "Method", **{str(s): f"Seed {s}" for s in seeds}}
    )
    st.subheader("Final trials")
    st.caption(
        "Hyperparameters selected on validation data. SD is the sample standard deviation."
    )
    st.table(
        {
            c: [format(v, fmt) for v in table[c]]
            if c != "Method"
            else table[c].to_list()
            for c in table.columns
        }
    )


def main() -> None:
    launch(__file__)


if __name__ == "__main__":
    view()
