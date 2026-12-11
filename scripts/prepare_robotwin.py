"""Prepare an existing set of RoboTwin PiPER clean ZIPs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from myvla.datasets.prepare_robotwin import main

if __name__ == "__main__":
    main()
