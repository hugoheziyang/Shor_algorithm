"""Plot P0-Pi and cumulative single-flip recovery losses at one fixed t."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.measurement_error.slope_cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli("position_loss")
