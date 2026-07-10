import os

# cuBLAS requires this setting before CUDA is initialized when deterministic
# algorithms are enabled.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse

from test import test, test_full
from training import train_kenet, train_m2p, train_stage1, train_stage2
from utils.config import build_runtime_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/wv3.yaml")
    parser.add_argument("--mode", type=str, choices=["train", "test"], default="train")
    parser.add_argument("--stage", type=str, choices=["stage1", "stage2", "kenet", "m2p"], default="stage2")
    parser.add_argument("--test-type", type=str, choices=["reduce", "full"], default=None)
    args = parser.parse_args()

    stage = args.stage if args.mode == "train" else "stage2"
    cfg = build_runtime_config(args.config, mode=args.mode, stage=stage, test_type=args.test_type)

    if args.mode == "train":
        trainers = {
            "stage1": train_stage1,
            "stage2": train_stage2,
            "kenet": train_kenet,
            "m2p": train_m2p,
        }
        trainers[args.stage](cfg)
        return
    (test_full if cfg.test == "full" else test)(cfg)


if __name__ == "__main__":
    main()
