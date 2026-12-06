# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Train both DiffPS stages from an NPZ dataset."""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

from diffps.data import load_dataset
from diffps.diffusion import DiffPSTrainer, load_config
from diffps.layers import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="artifacts/paper")
    parser.add_argument("--stage1-epochs", type=int)
    parser.add_argument("--stage2-epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    set_global_seed(config["seed"])
    condition, auxiliary, target = load_dataset(args.data, config["image_size"])
    trainer = DiffPSTrainer(config)
    trainer.train_regression(condition, auxiliary, target, args.stage1_epochs)
    trainer.train_diffusion(condition, auxiliary, target,
                            args.stage2_epochs, args.steps_per_epoch)
    trainer.save_weights(args.output)
    print(f"Saved weights to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
