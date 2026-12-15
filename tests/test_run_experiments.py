import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import run_experiments as runner


class RunnerTests(TestCase):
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
