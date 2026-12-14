import shlex
import subprocess
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp


_ROOT = Path(__file__).resolve().parents[1]


def _command(config: Path) -> list[str]:
    return [
        "uv",
        "run",
        "tune",
        "--config",
        str(config),
        "--resume-if-exists",
        "--evaluate-best",
    ]


def _run_search(config: Path, log_dir: Path) -> bool:
    log = log_dir / f"{config.parents[1].name}-{config.name}.log"
    print(f"Starting {config} ({log})", flush=True)
    with log.open("w") as output:
        result = subprocess.run(
            _command(config), cwd=_ROOT, stdout=output, stderr=subprocess.STDOUT
        )
    if result.returncode:
        print(f"Failed {config} (see {log})", file=sys.stderr)
        return False
    print(f"Finished {config}", flush=True)
    return True


def run_experiments(dataset: str, jobs: int = 1, dry_run: bool = False) -> None:
    if not dataset or "/" in dataset or dataset in (".", ".."):
        raise SystemExit(f"Invalid dataset name: {dataset!r}")

    directory = _ROOT / "configs" / dataset
    configs = sorted(
        path.relative_to(_ROOT) for path in directory.glob("*/tune/*.yaml")
    )
    if not configs:
        raise SystemExit(f"No tuning configs found under configs/{dataset}/*/tune/")

    print(f"Found {len(configs)} searches for {dataset} (up to {jobs} at a time)")
    if dry_run:
        for config in configs:
            print(shlex.join(_command(config)))
        return

    logs = _ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_dir = Path(mkdtemp(prefix=f"{dataset}.", dir=logs))
    print(f"Logs: {log_dir}")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        searches = [pool.submit(_run_search, config, log_dir) for config in configs]
    if not all(search.result() for search in searches):
        raise SystemExit(1)


def main(dataset: str | None = None, shots: tuple[int, ...] = ()) -> None:
    parser = ArgumentParser(
        description="Tune, fit and evaluate all configured methods."
    )
    if dataset is None:
        parser.add_argument(
            "dataset", help="Config directory name, e.g. cifar-10-1shot"
        )
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Concurrent searches")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands and exit"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs requires a positive integer")

    if dataset is None:
        dataset = args.dataset
    for k in shots:
        run_experiments(f"{dataset}-{k}shot", args.jobs, args.dry_run)
    run_experiments(dataset, args.jobs, args.dry_run)


if __name__ == "__main__":
    main()
