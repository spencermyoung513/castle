import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from castle import sweep, tune


class RunnerTests(TestCase):
    def test_directory_sweep(self) -> None:
        output = StringIO()
        args = [
            "runner",
            "--config",
            "configs/cifar-10",
            "--dry-run",
            "--shots",
            "1",
            "2",
            "4",
            "8",
            "16",
            "full",
        ]
        with patch.object(sys, "argv", args), redirect_stdout(output):
            tune.main()
        commands = output.getvalue().splitlines()[1:]
        self.assertEqual(len(set(commands)), 48)
        for count in args[-6:]:
            self.assertEqual(sum(c.endswith(f"--shots {count}") for c in commands), 8)

    def test_single_config(self) -> None:
        config = Path("configs/cifar-10/class-name-concepts/tune/creg.yaml")
        args = ["tune", "--config", str(config), "--dry-run"]
        with patch.object(sys, "argv", args), patch.object(tune, "execute") as execute:
            tune.main()
        self.assertEqual(execute.call_args.args[0], config)
        self.assertIsNone(execute.call_args.kwargs["shots"])

    def test_single_file_sweep(self) -> None:
        path = "configs/cifar-10/class-name-concepts/tune/creg.yaml"
        args = [
            "tune",
            "--config",
            path,
            "--dry-run",
            "--shots",
            "2",
            "full",
            "--evaluate-best",
            "--resume-if-exists",
            "--local",
            "--expand-rounds",
            "0",
        ]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as output:
            tune.main()
        commands = output.getvalue().splitlines()[1:]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertIn("--evaluate-best", command)
            self.assertIn("--resume-if-exists", command)
            self.assertIn("--expand-rounds 0", command)
            self.assertIn("--local", command)

    def test_invalid_shots(self) -> None:
        for value in ("0", "-2", "half"):
            args = ["runner", "--config", "configs", "--shots", value]
            with (
                patch.object(sys, "argv", args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                tune.main()

    def test_continue_after_failure(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "configs/sample/concepts/tune/creg.yaml"
            path.parent.mkdir(parents=True)
            path.touch()
            (path.parents[1] / "train.yaml").touch()

            def command(config: Path) -> list[str]:
                return [
                    sys.executable,
                    "-c",
                    "import sys; print('details'); print('Sweep | progress'); "
                    "sys.exit(int(sys.argv[-1] == '1'))",
                ]

            output = StringIO()
            with (
                patch.object(sweep, "_ROOT", root),
                patch.object(sweep, "_command", command),
                redirect_stdout(output),
                redirect_stderr(output),
                self.assertRaises(SystemExit) as error,
            ):
                sweep.run_sweep(root / "configs", shots=(1, "full"))
            self.assertEqual(error.exception.code, 1)
            self.assertIn("creg.yaml --shots full | progress", output.getvalue())
            self.assertIn("2/2 searches finished | 1 failed", output.getvalue())
            self.assertIn("creg.yaml --shots 1", output.getvalue())
            self.assertNotIn("details", output.getvalue())
            logs = list(root.glob("runs/logs/*/*.log"))
            self.assertEqual(len(logs), 2)
            for log in logs:
                self.assertIn("details", log.read_text())
