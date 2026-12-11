"""Command-line entry point for myVLA evaluate."""
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myvla.evaluation.evaluate import main


if __name__ == "__main__":
    main()
