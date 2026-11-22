"""Run every scripts/run_*_check.py as a subprocess and require exit code 0.

Each check script prints its own detailed results and exits with 1 when any
check fails, so a failing test points to the script whose output to read.
No test calls a model: the scripts replace every model call with simulated
replies, and here the API key settings are also set to the placeholders from
.streamlit/secrets.toml.example, which src/llm.py treats as "no key" (the
environment is read before secrets.toml), so a real key is never used.

Run all checks with `pytest`, or only the quick ones with `pytest -m "not slow"`.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
TIMEOUT_SECONDS = 900

# The placeholders in .streamlit/secrets.toml.example (src/llm.py PLACEHOLDER_KEYS).
NO_KEYS = {"GEMINI_API_KEY": "your-gemini-key-here", "ANTHROPIC_API_KEY": "your-anthropic-key-here"}

# Checks that take more than about 30 seconds (measured on the full data set).
SLOW = {"app", "grounding", "profile", "report"}
QUICK = {"evaluation", "fit", "goals", "llm"}

# The goals check recounts goals from the raw events, which are not in the repository
# (data/raw/ is in .gitignore). It is skipped on a fresh clone until they are downloaded.
RAW_EVENTS = PROJECT_ROOT / "data" / "raw" / "events.parquet"
NEEDS_RAW_EVENTS = {"goals"}
RAW_DATA_REASON = "needs the raw StatsBomb data: run python src/data_loader.py"


def check_names() -> list[str]:
    """Return the name of every check script, e.g. "fit" for scripts/run_fit_check.py."""
    return sorted(path.name.removeprefix("run_").removesuffix("_check.py") for path in SCRIPTS.glob("run_*_check.py"))


def check_param(name: str):
    """Return the test parameter for a check, marked slow and/or skipped without the raw data."""
    marks = []
    if name in SLOW:
        marks.append(pytest.mark.slow)
    if name in NEEDS_RAW_EVENTS:
        marks.append(pytest.mark.skipif(not RAW_EVENTS.exists(), reason=RAW_DATA_REASON))
    return pytest.param(name, marks=marks)


def test_every_check_script_is_listed():
    """A new check script must be added to SLOW or QUICK, so it is never silently skipped."""
    assert set(check_names()) == SLOW | QUICK
    assert not SLOW & QUICK


@pytest.mark.parametrize("name", [check_param(name) for name in check_names()])
def test_check_script_passes(name):
    """Run scripts/run_<name>_check.py from the project root and require exit code 0."""
    env = {**os.environ, **NO_KEYS}
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / f"run_{name}_check.py")],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-40:])
    assert result.returncode == 0, f"run_{name}_check.py exited with {result.returncode}:\n{tail}"
