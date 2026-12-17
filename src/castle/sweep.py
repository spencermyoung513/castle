import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from castle.configs import ShotCount


_ROOT = Path.cwd()


def _command(config: Path) -> list[str]:
    return [sys.executable, "-m", "castle.tune", "--config", str(config)]


def _label(config: Path, shots: ShotCount | None) -> str:
    path = config.relative_to(_ROOT) if config.is_relative_to(_ROOT) else config
    return str(path) if shots is None else f"{path} --shots {shots}"


def _run_search(
    config: Path, log_dir: Path, extra: list[str], index: int, shots: ShotCount | None
) -> bool:
    label = _label(config, shots)
    log = log_dir / f"{index}-{config.stem}.log"
    print(f"Starting {label}", flush=True)
    with (
        log.open("w", buffering=1) as output,
        subprocess.Popen(
            _command(config) + extra,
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


def _configs(path: Path) -> list[Path]:
    if path.is_file() and path.suffix in (".yaml", ".yml"):
        return [path.resolve()]
    configs = sorted(
        file.resolve()
        for file in path.rglob("*")
        if file.parent.name == "tune"
        and file.suffix in (".yaml", ".yml")
        and file.is_file()
    )
    if not configs:
        raise SystemExit(f"No tuning configs found at {path}")
    return configs


def run_sweep(
    path: Path,
    jobs: int = 1,
    dry_run: bool = False,
    shots: tuple[ShotCount, ...] = (),
    expand_rounds: int | None = None,
    sources: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
    cleanup: bool = False,
    local: bool = False,
    run_name: str | None = None,
    evaluate: bool = False,
    resume: bool = False,
    resume_if_exists: bool = False,
) -> None:
    extra = []
    if expand_rounds is not None:
        extra.extend(["--expand-rounds", str(expand_rounds)])
    if evaluate:
        extra.append("--evaluate-best")
    if resume:
        extra.append("--resume")
    if resume_if_exists:
        extra.append("--resume-if-exists")
    configs = _configs(path)
    groups = shots or (None,)
    if run_name is not None:
        extra.extend(["--run-name", run_name])
    for name in sources:
        extra.extend(["--reuse-from", name])
    for name in optional:
        extra.extend(["--reuse-if-present", name])
    if cleanup:
        extra.append("--cleanup")
    if local:
        extra.append("--local")

    def flags(count: ShotCount | None) -> list[str]:
        return extra if count is None else extra + ["--shots", str(count)]

    total = len(configs) * len(groups)
    noun = "job" if total == 1 else "jobs"
    print(f"Found {total} {noun} for {path} (up to {jobs} at a time)")
    if dry_run:
        totals = [0, 0, 0]
        for count in groups:
            for config in configs:
                print(
                    shlex.join(
                        ["uv", "run", "tune", "--config", str(config)] + flags(count)
                    )
                )
                if sources or optional:
                    from castle.tune import execute

                    report = execute(
                        config,
                        expand_rounds,
                        list(sources),
                        list(optional),
                        local,
                        True,
                        cleanup,
                        evaluate,
                        resume,
                        resume_if_exists,
                        run_name=run_name,
                        shots=count,
                    )
                    totals = [x + y for x, y in zip(totals, report)]
        if sources or optional:
            print(f"Completed {totals[0]}, reusable {totals[1]}, pending {totals[2]}")
        return

    logs = _ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_dir = Path(mkdtemp(prefix=f"{path.stem}.", dir=logs))
    print(f"Logs: {log_dir}", flush=True)
    start = perf_counter()
    failed = []
    completed = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for count in groups:
            searches = {
                pool.submit(
                    _run_search, config, log_dir, flags(count), i, count
                ): config
                for i, config in enumerate(configs, start=completed + 1)
            }
            for search in as_completed(searches):
                config = searches[search]
                try:
                    success = search.result()
                except Exception as error:
                    print(f"Failed {config} ({error})", file=sys.stderr)
                    success = False
                if not success:
                    failed.append(_label(config, count))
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
        print("Use --resume-if-exists to retry the sweep.", file=sys.stderr)
        raise SystemExit(1)
