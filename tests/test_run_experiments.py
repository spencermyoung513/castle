import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

from scripts import run_experiments as runner


class RunnerTests(TestCase):
    def test_dataset_cli(self) -> None:
        for dataset in ("cifar-10", "cifar-100", "cub-200-2011", "food-101"):
            with (
                self.subTest(dataset=dataset),
                patch.object(
                    sys, "argv", ["runner", "--dataset", dataset, "--dry-run"]
                ),
                patch.object(runner, "_configs", return_value=[]) as configs,
                redirect_stdout(StringIO()),
            ):
                runner.main()
                expected = [call(f"{dataset}-{k}shot") for k in (1, 2, 4, 8, 16)]
                expected.append(call(dataset))
                self.assertEqual(configs.call_args_list, expected)

    def test_single_setting_cli(self) -> None:
        with (
            patch.object(sys, "argv", ["runner", "cifar-10", "--dry-run"]),
            patch.object(runner, "_configs", return_value=[]) as configs,
            redirect_stdout(StringIO()),
        ):
            runner.main()
        configs.assert_called_once_with("cifar-10")

    def test_few_shot_only(self) -> None:
        with (
            patch.object(runner, "_configs", return_value=[]) as configs,
            redirect_stdout(StringIO()),
        ):
            runner.run_experiments(
                "sample", shots=(1,), include_full=False, dry_run=True
            )
        configs.assert_called_once_with("sample-1shot")

    def test_continue_after_failure(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in ("sample-1shot", "sample"):
                path = root / "configs" / dataset / "concepts/tune/creg.yaml"
                path.parent.mkdir(parents=True)
                path.touch()

            def command(config: Path) -> list[str]:
                status = int("sample-1shot" in config.parts)
                return [
                    sys.executable,
                    "-c",
                    f"print('details'); print('Sweep | progress'); exit({status})",
                ]

            output = StringIO()
            with (
                patch.object(runner, "_ROOT", root),
                patch.object(runner, "_command", command),
                redirect_stdout(output),
                redirect_stderr(output),
                self.assertRaises(SystemExit) as error,
            ):
                runner.run_experiments("sample", shots=(1,))
            self.assertEqual(error.exception.code, 1)
            self.assertIn("sample/concepts/creg | progress", output.getvalue())
            self.assertIn("2/2 searches finished | 1 failed", output.getvalue())
            self.assertIn("sample-1shot/concepts/tune/creg.yaml", output.getvalue())
            self.assertNotIn("details", output.getvalue())
            logs = list(root.glob("runs/logs/*/*.log"))
            self.assertEqual(len(logs), 2)
            for log in logs:
                self.assertIn("details", log.read_text())
