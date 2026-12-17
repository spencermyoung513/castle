from argparse import ArgumentParser
from pathlib import Path

from castle.configs import parse_shots
from castle.helpers import filter_annoying_outputs
from castle.tuning.search import TuneOptions, execute
from castle.tuning.sweep import run_sweep


def main() -> None:
    filter_annoying_outputs()
    parser = ArgumentParser(description="Tune a single model or run a sweep.")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Concurrent searches")
    parser.add_argument(
        "--shots", type=parse_shots, nargs="+", help="Examples per class or full"
    )
    parser.add_argument("--run-name", help="Override the tuning run name")
    parser.add_argument(
        "--config", type=Path, required=True, help="Tuning YAML or directory"
    )
    parser.add_argument(
        "--evaluate-best",
        action="store_true",
        help="Evaluate each final trial on the test split after model selection.",
    )
    parser.add_argument(
        "--expand-rounds", type=int, help="Maximum rounds of grid expansion"
    )
    parser.add_argument(
        "--reuse-from", action="append", default=[], help="Source run (repeatable)"
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove verified superseded local winners",
    )
    parser.add_argument("--local", action="store_true", help="Disable W&B logging")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview a sweep or count trials for a single search",
    )
    parser.add_argument("--reuse-if-present", action="append", default=[])
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument(
        "--resume-if-exists",
        action="store_true",
        help="Resume an existing matching search or start a new one.",
    )
    args = parser.parse_args()
    shots = tuple(args.shots or ())
    if args.jobs < 1:
        parser.error("--jobs requires a positive integer")
    if args.expand_rounds is not None and args.expand_rounds < 0:
        parser.error("--expand-rounds must be nonnegative")
    if len(set(shots)) != len(shots):
        parser.error("Specify each shot count only once")
    options = TuneOptions(
        expand_rounds=args.expand_rounds,
        reuse_from=tuple(args.reuse_from),
        reuse_if_present=tuple(args.reuse_if_present),
        local=args.local,
        dry_run=args.dry_run,
        cleanup=args.cleanup,
        evaluate_best=args.evaluate_best,
        resume=args.resume,
        resume_if_exists=args.resume_if_exists,
        run_name=args.run_name,
    )
    if not args.config.is_file() or len(shots) > 1:
        run_sweep(args.config, options, jobs=args.jobs, shots=shots)
    else:
        execute(args.config, options, shots=shots[0] if shots else None)


if __name__ == "__main__":
    main()
