"""Repack stopped MT50 training data and migrate its checkpoint without changing samples."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from myvla.datasets.repack_lerobot import repack

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--journal", required=True)
    args = parser.parse_args()
    repack(args.checkpoint, args.output_checkpoint, args.journal)
