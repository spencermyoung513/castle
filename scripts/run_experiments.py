import shlex
import subprocess
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter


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
    label = f"{config.parents[2].name}/{config.parents[1].name}/{config.stem}"
    log = log_dir / (label.replace("/", "-") + ".log")
    print(f"Starting {label}", flush=True)
    with (
        log.open("w", buffering=1) as output,
        subprocess.Popen(
            _command(config),
            cwd=_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process,
    ):
        assert process.stdout is not None
        for line in process.stdout:
            output.write(line)
            if line.startswith("Sweep | "):
                print(f"{label} | {line.removeprefix('Sweep | ').strip()}", flush=True)
    if process.returncode:
        print(f"Failed {label} (see {log})", file=sys.stderr)
        return False
    return True


def _configs(dataset: str) -> list[Path]:
    if not dataset or "/" in dataset or dataset in (".", ".."):
        raise SystemExit(f"Invalid dataset name: {dataset!r}")

    directory = _ROOT / "configs" / dataset
    configs = sorted(
        path.relative_to(_ROOT) for path in directory.glob("*/tune/*.yaml")
    )
    if not configs:
        raise SystemExit(f"No tuning configs found under configs/{dataset}/*/tune/")

    return configs


def run_experiments(
    dataset: str, jobs: int = 1, dry_run: bool = False, shots: tuple[int, ...] = ()
) -> None:
    groups = [_configs(f"{dataset}-{k}shot") for k in shots] + [_configs(dataset)]
    total = sum(map(len, groups))
    print(f"Found {total} searches for {dataset} (up to {jobs} at a time)")
    if dry_run:
        for configs in groups:
            for config in configs:
                print(shlex.join(_command(config)))
        return

    logs = _ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_dir = Path(mkdtemp(prefix=f"{dataset}.", dir=logs))
    print(f"Logs: {log_dir}", flush=True)
    start = perf_counter()
    failed = []
    completed = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for configs in groups:
            searches = {
                pool.submit(_run_search, config, log_dir): config for config in configs
            }
            for search in as_completed(searches):
                config = searches[search]
                try:
                    success = search.result()
                except Exception as error:
                    print(f"Failed {config} ({error})", file=sys.stderr)
                    success = False
                if not success:
                    failed.append(config)
                completed += 1
                minutes, seconds = divmod(int(perf_counter() - start), 60)
                print(
                    f"{completed}/{total} searches finished | {len(failed)} failed"
                    f" | elapsed {minutes}m {seconds:02d}s",
                    flush=True,
                )
    if failed:
        print(
            f"{total - len(failed)}/{total} searches succeeded. Failed searches:",
            file=sys.stderr,
        )
        for config in failed:
            print(f"  {config}", file=sys.stderr)
        print("Rerun the same command to resume.", file=sys.stderr)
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
    run_experiments(dataset, args.jobs, args.dry_run, shots)


if __name__ == "__main__":
    main()
