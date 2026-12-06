# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate DiffPS predictions from a documented NPZ input."""

import argparse
from pathlib import Path
import numpy as np

from diffps.data import load_dataset
from diffps.diffusion import DiffPSTrainer, load_config
from diffps.layers import set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--ensemble-size", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    set_global_seed(config["seed"])
    condition, auxiliary, target = load_dataset(args.data, config["image_size"])
    trainer = DiffPSTrainer(config)
    trainer.load_weights(args.weights)
    predictions = []
    batch_size = config["batch_size"]
    for start in range(0, len(target), batch_size):
        predictions.append(trainer.sample_ensemble(
            condition[start:start + batch_size], auxiliary[start:start + batch_size],
            steps=args.steps, ensemble_size=args.ensemble_size).numpy())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, prediction=np.concatenate(predictions), target=target)
    print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    main()
