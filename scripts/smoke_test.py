# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the complete public software path on synthetic data."""

from pathlib import Path
import json
import numpy as np

from diffps.data import load_dataset, make_synthetic
from diffps.diffusion import DiffPSTrainer, load_config
from diffps.layers import set_global_seed
from diffps.metrics import evaluate


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / "examples" / "synthetic_data.npz"
    if not data_path.exists():
        make_synthetic(data_path)
    config = load_config(root / "configs" / "smoke.json")
    set_global_seed(config["seed"])
    condition, auxiliary, target = load_dataset(data_path, config["image_size"])
    trainer = DiffPSTrainer(config)
    trainer.train_regression(condition, auxiliary, target, epochs=1)
    trainer.train_diffusion(condition, auxiliary, target, epochs=1, steps=1)
    prediction = trainer.sample(condition[:2], auxiliary[:2], steps=2).numpy()
    metrics = evaluate(prediction, target[:2])

    artifacts = root / "artifacts" / "smoke"
    artifacts.mkdir(parents=True, exist_ok=True)
    trainer.save_weights(artifacts)
    np.savez_compressed(artifacts / "predictions.npz",
                        prediction=prediction, target=target[:2])
    (artifacts / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    assert prediction.shape == target[:2].shape
    assert np.isfinite(prediction).all()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
