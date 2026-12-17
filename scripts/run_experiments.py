import shlex
import subprocess
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from castle.enums import SupportedDataset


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


def _run_search(config: Path, log_dir: Path, extra: list[str]) -> bool:
    label = f"{config.parents[2].name}/{config.parents[1].name}/{config.stem}"
    log = log_dir / (label.replace("/", "-") + ".log")
    print(f"Starting {label}", flush=True)
    with (
        log.open("w", buffering=1) as output,
        subprocess.Popen(
            _command(config) + extra,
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
    dataset: str,
    jobs: int = 1,
    dry_run: bool = False,
    shots: tuple[int, ...] = (),
    expand_rounds: int = 0,
    sources: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
    matched: bool = False,
    cleanup: bool = False,
    local: bool = False,
    include_full: bool = True,
) -> None:
    if expand_rounds < 0:
        raise ValueError("--expand-rounds must be nonnegative")
    extra = ["--expand-rounds", str(expand_rounds)] if expand_rounds else []
    groups = [_configs(f"{dataset}-{k}shot") for k in shots]
    if include_full:
        groups.append(_configs(dataset))
    for name in sources:
        extra.extend(["--reuse-from", name])
    for name in optional:
        extra.extend(["--reuse-if-present", name])
    if cleanup:
        extra.append("--cleanup")
    if local:
        extra.append("--local")
    if matched:
        groups = [[p for p in group if p.stem != "pcbm-h"] for group in groups]

    def flags(path: Path) -> list[str]:
        return extra + (["--matched"] if matched and path.stem == "creg" else [])

    total = sum(map(len, groups))
    print(f"Found {total} jobs for {dataset} (up to {jobs} at a time)")
    if dry_run:
        totals = [0, 0, 0]
        for configs in groups:
            for config in configs:
                print(shlex.join(_command(config) + flags(config)))
                if sources or optional or matched:
                    from castle.tune import execute

                    reports = execute(
                        config,
                        expand_rounds or None,
                        list(sources),
                        list(optional),
                        local,
                        "--matched" in flags(config),
                        True,
                        cleanup,
                        True,
                    )
                    for report in reports:
                        totals = [x + y for x, y in zip(totals, report)]
        if sources or optional or matched:
            print(f"Completed {totals[0]}, reusable {totals[1]}, pending {totals[2]}")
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
                pool.submit(_run_search, config, log_dir, flags(config)): config
                for config in configs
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


def main() -> None:
    parser = ArgumentParser(
        description="Tune, fit and evaluate all configured methods."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "config_dir", nargs="?", help="Single setting, e.g. cifar-10-1shot"
    )
    target.add_argument(
        "--dataset",
        choices=[dataset.value for dataset in SupportedDataset],
        help="Run all shot counts, then the full split",
    )
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Concurrent searches")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands and exit"
    )
    parser.add_argument(
        "--expand-rounds", type=int, default=0, help="Maximum rounds of grid expansion"
    )
    parser.add_argument("--reuse-from", action="append", default=[])
    parser.add_argument("--reuse-if-present", action="append", default=[])
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs requires a positive integer")

    dataset = SupportedDataset(args.dataset) if args.dataset else None
    run_experiments(
        dataset.value if dataset else args.config_dir,
        jobs=args.jobs,
        dry_run=args.dry_run,
        shots=(1, 2, 4, 8, 16) if dataset else (),
        expand_rounds=args.expand_rounds,
        sources=tuple(args.reuse_from),
        optional=tuple(args.reuse_if_present),
        matched=args.matched,
        cleanup=args.cleanup,
        local=args.local,
    )


if __name__ == "__main__":
    main()
