"""Plot S_Standard(t), S_Kitaev(t) and their ratio without finite differences."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.coherent_error.rotation_cli import slopes_main  # noqa: E402


if __name__ == "__main__":
    slopes_main()
