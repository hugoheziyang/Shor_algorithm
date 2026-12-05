"""Compare Gaussian angle errors with their equivalent Z/CZ trajectories."""
# ruff: noqa: E402

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.coherent_error.plot_order_recovery_success_vs_gaussian_angle_error import (
    build_argument_parser,
)  # noqa: E402
from graphs.coherent_error.rotation_cli import baseline_main  # noqa: E402


def main():
    parser = build_argument_parser()
    parser.description = "Compare physical Gaussian angle noise and equivalent Z/CZ noise using full-distribution trajectories."
    parser.set_defaults(
        backend="trajectory", noise_representation="compare", trials=10000
    )
    baseline_main(parser.parse_args(), parser=parser)


if __name__ == "__main__":
    main()
