"""Compare standard and Kitaev under independent per-site control Pauli noise."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.control_error.probability_cli import run_cli  # noqa: E402


def main():
    run_cli()


if __name__ == "__main__":
    main()
