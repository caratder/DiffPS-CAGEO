# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Input schema, validation, and deterministic synthetic data generation."""

from __future__ import annotations

from pathlib import Path
import numpy as np


REQUIRED_KEYS = ("condition", "auxiliary", "target")


def load_dataset(path, image_size=None):
    """Load a public NPZ dataset and validate its documented tensor schema."""
    source = Path(path)
    if source.is_dir():
        missing = [key for key in REQUIRED_KEYS
                   if not (source / f"{key}.npy").exists()]
        if missing:
            raise ValueError(f"Dataset directory is missing arrays: {missing}")
        arrays = tuple(np.load(source / f"{key}.npy", mmap_mode="r")
                       for key in REQUIRED_KEYS)
    else:
        archive = np.load(source, allow_pickle=False)
        missing = [key for key in REQUIRED_KEYS if key not in archive]
        if missing:
            raise ValueError(f"Dataset is missing required arrays: {missing}")
        arrays = tuple(np.asarray(archive[key], dtype=np.float32)
                       for key in REQUIRED_KEYS)
    condition, auxiliary, target = arrays
    if not all(array.ndim == 4 for array in arrays):
        raise ValueError("All arrays must have shape [sample, height, width, channel].")
    if not (condition.shape[0] == auxiliary.shape[0] == target.shape[0]):
        raise ValueError("All arrays must contain the same number of samples.")
    if image_size and any(array.shape[1:3] != (image_size, image_size) for array in arrays):
        raise ValueError(f"All spatial dimensions must equal {image_size} x {image_size}.")
    return condition, auxiliary, target


def make_synthetic(path, samples=8, image_size=32, seed=42):
    """Create a small non-scientific dataset with realistic tensor interfaces."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1.0, 1.0, image_size, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")
    conditions, auxiliaries, targets = [], [], []
    for sample in range(samples):
        phase = sample * 0.31
        frames = []
        for step in range(4):
            field = (0.45 + 0.18 * np.sin(2.5 * grid_x + phase + step * 0.12)
                     + 0.12 * np.cos(2.0 * grid_y - phase))
            frames.append(field)
        condition = np.stack(frames, axis=-1)
        auxiliary = np.stack([
            0.5 + 0.3 * grid_x,
            0.5 + 0.3 * grid_y,
            np.sqrt(grid_x ** 2 + grid_y ** 2) / np.sqrt(2.0),
            0.5 + 0.25 * np.sin(5.0 * grid_x) * np.cos(4.0 * grid_y),
        ], axis=-1)
        detail = 0.04 * np.sin(12.0 * grid_x + phase) * np.cos(10.0 * grid_y)
        noise = rng.normal(0.0, 0.005, (image_size, image_size))
        target = np.clip(condition[..., -1] + detail + noise, 0.0, 1.0)[..., None]
        conditions.append(condition)
        auxiliaries.append(auxiliary)
        targets.append(target)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        condition=np.asarray(conditions, np.float32),
        auxiliary=np.asarray(auxiliaries, np.float32),
        target=np.asarray(targets, np.float32),
        note=np.asarray("Synthetic software test only; not scientific evidence."))
    return output
