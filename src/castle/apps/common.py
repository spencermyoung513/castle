import os
import sys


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
