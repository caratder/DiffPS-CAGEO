# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Evaluate a prediction archive and write machine-readable JSON."""

import argparse
import json
from pathlib import Path
import numpy as np

from diffps.metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--normalization")
    args = parser.parse_args()
    archive = np.load(args.input, allow_pickle=False)
    prediction = archive["prediction"]
    target = archive["target"]
    if args.normalization:
        limits = json.loads(Path(args.normalization).read_text(encoding="utf-8"))["target"]
        scale = limits["max"] - limits["min"]
        prediction = prediction * scale + limits["min"]
        target = target * scale + limits["min"]
    metrics = evaluate(prediction, target)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
