"""Plot fixed-base Kitaev/standard mean measurement-bitflip loss ratio Q(t)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.measurement_error.slope_cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli("average_loss_ratio")
