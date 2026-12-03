"""Train (or resume) the G1 stair policy with FastTD3.

  python training/train.py --profile cpu --run-name run1 --minutes 120
  python training/train.py --profile cpu --run-name run1 --minutes 120 --resume checkpoints/run1/latest.pt

--minutes is the budget for THIS session; training is never declared successful
by time or reward. Use evaluation/evaluate.py for success rates.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fast_td3.trainer import Trainer  # noqa: E402
from environments.g1_stairs_env import load_env_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--max-iterations", type=int)
    ap.add_argument("--resume", help="checkpoint .pt to continue from")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override training config values")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "configurations/training_config.yaml").read_text())["profiles"][args.profile]
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"unknown training config key: {key}")
        cfg[key] = yaml.safe_load(value)
    Trainer(cfg, load_env_config(), args.run_name, ROOT, args.resume).train(args.minutes, args.max_iterations)


if __name__ == "__main__":
    main()
