"""在 Spark 的 FR3 Python 环境中运行 myVLA 客户端。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-url", required=True, help="策略机的 HTTP 服务地址")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--mode", choices=("preview", "rollout"), default="preview")
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--hardware", type=Path, default=ROOT / "configs/fr3/hardware.json")
    parser.add_argument("--mapping", type=Path, default=ROOT / "configs/fr3/mapping.json")
    args = parser.parse_args()
    if not args.instruction.strip() or args.chunks < 1:
        parser.error("请输入任务指令并设置正数 chunks")
    sys.path.insert(0, str(ROOT / "src"))
    from myvla.fr3 import run
    run(args, ROOT / "outputs/eval/real/fr3")


if __name__ == "__main__":
    main()
