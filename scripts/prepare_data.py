# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build scalable normalized DiffPS arrays from aligned NumPy fields."""

import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf


def _load(path):
    return np.load(path, mmap_mode="r")


def _range(array):
    return {"min": float(np.min(array)), "max": float(np.max(array))}


def _normalize(values, limits):
    scale = max(limits["max"] - limits["min"], 1e-12)
    return (np.asarray(values, np.float32) - limits["min"]) / scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low-wind", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--u10", required=True)
    parser.add_argument("--v10", required=True)
    parser.add_argument("--roughness", required=True)
    parser.add_argument("--terrain", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fit-normalization", action="store_true")
    parser.add_argument("--normalization")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()

    low = _load(args.low_wind)
    target = _load(args.target)
    u10 = _load(args.u10)
    v10 = _load(args.v10)
    roughness = _load(args.roughness)
    terrain = _load(args.terrain)
    dynamic = [low, target, u10, v10, roughness]
    if len({array.shape[0] for array in dynamic}) != 1:
        raise ValueError("All time-varying arrays must have the same length.")
    if args.fit_normalization == bool(args.normalization):
        raise ValueError("Choose exactly one of --fit-normalization or --normalization.")

    if args.fit_normalization:
        limits = {"condition": _range(low), "target": _range(target),
                  "u10": _range(u10), "v10": _range(v10),
                  "roughness": _range(roughness), "terrain": _range(terrain)}
    else:
        limits = json.loads(Path(args.normalization).read_text(encoding="utf-8"))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sample_count = low.shape[0] - 3
    if sample_count < 1:
        raise ValueError("At least four consecutive time steps are required.")
    image_size = args.image_size
    condition_out = np.lib.format.open_memmap(
        output / "condition.npy", mode="w+", dtype="float32",
        shape=(sample_count, image_size, image_size, 4))
    auxiliary_out = np.lib.format.open_memmap(
        output / "auxiliary.npy", mode="w+", dtype="float32",
        shape=(sample_count, image_size, image_size, 4))
    target_out = np.lib.format.open_memmap(
        output / "target.npy", mode="w+", dtype="float32",
        shape=(sample_count, image_size, image_size, 1))

    terrain_norm = _normalize(terrain, limits["terrain"])
    terrain_resized = tf.image.resize(
        terrain_norm[..., None], (image_size, image_size), method="bilinear").numpy()[..., 0]
    for start in range(0, sample_count, args.chunk_size):
        stop = min(start + args.chunk_size, sample_count)
        target_indices = np.arange(start, stop) + 2
        frame_indices = target_indices[:, None] + np.array([-2, -1, 0, 1])[None, :]
        wind = _normalize(low[frame_indices], limits["condition"])
        wind = wind.reshape(-1, *wind.shape[2:], 1)
        wind = tf.image.resize(wind, (image_size, image_size), method="bilinear").numpy()
        condition_out[start:stop] = wind.reshape(stop - start, 4, image_size,
                                                  image_size).transpose(0, 2, 3, 1)
        aux_channels = []
        for array, key in ((u10, "u10"), (v10, "v10"),
                           (roughness, "roughness")):
            values = _normalize(array[target_indices], limits[key])[..., None]
            aux_channels.append(tf.image.resize(
                values, (image_size, image_size), method="bilinear").numpy()[..., 0])
        aux_channels.append(np.broadcast_to(
            terrain_resized, (stop - start, image_size, image_size)))
        auxiliary_out[start:stop] = np.stack(aux_channels, axis=-1)
        targets = _normalize(target[target_indices], limits["target"])[..., None]
        target_out[start:stop] = tf.image.resize(
            targets, (image_size, image_size), method="bilinear").numpy()
        print(f"prepared {stop}/{sample_count}")

    for array in (condition_out, auxiliary_out, target_out):
        array.flush()
    (output / "normalization.json").write_text(
        json.dumps(limits, indent=2, sort_keys=True), encoding="utf-8")
    metadata = {
        "sample_count": sample_count,
        "condition_offsets_hours": [-6, -3, 0, 3],
        "target_offset_hours": 0,
        "auxiliary_order": ["u10", "v10", "roughness", "terrain"],
        "normalization_fitted_here": args.fit_normalization,
        "source_files": {key: Path(value).name for key, value in vars(args).items()
                         if key in {"low_wind", "target", "u10", "v10",
                                    "roughness", "terrain"}},
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote processed dataset to {output.resolve()}")


if __name__ == "__main__":
    main()
