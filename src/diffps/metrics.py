# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Evaluation metrics used for the manuscript tables and spectral analysis."""

from __future__ import annotations

import numpy as np


def _as_samples(values):
    values = np.asarray(values, np.float64)
    if values.ndim == 4 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 3:
        raise ValueError("Expected an array with shape [N,H,W] or [N,H,W,1].")
    return values


def _radial_spectrum(field):
    """Return azimuthally averaged power for integer radial wavenumbers."""
    field = np.asarray(field, np.float64)
    height, width = field.shape
    spectrum = np.fft.fftshift(np.fft.fft2(field))
    power = np.abs(spectrum) ** 2
    y = np.arange(height) - height // 2
    x = np.arange(width) - width // 2
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    wavenumbers = np.arange(1, min(height // 2, width // 2))
    radial_power = np.zeros(wavenumbers.size, np.float64)
    for index, k in enumerate(wavenumbers):
        mask = (radius >= k - 0.5) & (radius < k + 0.5)
        if np.any(mask):
            radial_power[index] = np.mean(power[mask])
    return wavenumbers, radial_power


def _spectral_slope(wavenumbers, power, minimum=3, maximum=None):
    maximum = wavenumbers[-1] if maximum is None else maximum
    valid = ((wavenumbers >= minimum) & (wavenumbers <= maximum)
             & (power > 0))
    if np.count_nonzero(valid) < 2:
        return 0.0
    return float(np.polyfit(
        np.log10(wavenumbers[valid]), np.log10(power[valid]), 1)[0])


def _global_ssim(prediction, target):
    """Compute the normalized global SSIM used by the study evaluation code."""
    lower = min(float(prediction.min()), float(target.min()))
    upper = max(float(prediction.max()), float(target.max()))
    scale = upper - lower
    if scale < 1e-10:
        return 1.0
    pred = (prediction - lower) / scale
    true = (target - lower) / scale
    mean_pred = np.mean(pred)
    mean_true = np.mean(true)
    std_pred = np.std(pred)
    std_true = np.std(true)
    covariance = np.mean((pred - mean_pred) * (true - mean_true))
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = ((2 * mean_pred * mean_true + c1)
                 * (2 * covariance + c2))
    denominator = ((mean_pred ** 2 + mean_true ** 2 + c1)
                   * (std_pred ** 2 + std_true ** 2 + c2))
    return float(numerator / (denominator + 1e-10))


def _high_frequency_rmse(prediction, target, fraction=0.5):
    height, width = prediction.shape
    pred_fft = np.fft.fftshift(np.fft.fft2(prediction))
    true_fft = np.fft.fftshift(np.fft.fft2(target))
    y = np.arange(height) - height // 2
    x = np.arange(width) - width // 2
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    threshold = min(height // 2, width // 2) * (1.0 - fraction)
    mask = radius >= threshold
    difference = np.fft.ifft2(np.fft.ifftshift(
        (pred_fft - true_fft) * mask)).real
    return float(np.sqrt(np.mean(difference ** 2)))


def _band_energy_recovery(prediction, target, number_of_bands=4):
    """Return predicted-to-target power ratios in equal radial bands."""
    pred_field = np.mean(prediction, axis=0)
    true_field = np.mean(target, axis=0)
    height, width = pred_field.shape
    pred_power = np.abs(np.fft.fftshift(np.fft.fft2(pred_field))) ** 2
    true_power = np.abs(np.fft.fftshift(np.fft.fft2(true_field))) ** 2
    y = np.arange(height) - height // 2
    x = np.arange(width) - width // 2
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    edges = np.linspace(0, min(height // 2, width // 2), number_of_bands + 1)
    labels = ["low", "mid_low", "mid_high", "high"]
    ratios = {}
    for index in range(number_of_bands):
        mask = (radius >= edges[index]) & (radius < edges[index + 1])
        pred_energy = np.mean(pred_power[mask])
        true_energy = np.mean(true_power[mask])
        label = labels[index] if number_of_bands == 4 else f"band_{index}"
        ratios[label] = float(pred_energy / (true_energy + 1e-10))
    return ratios


def evaluate(prediction, target):
    """Compute the spatial, distributional, and spectral study metrics."""
    prediction = _as_samples(prediction)
    target = _as_samples(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")
    error = prediction - target
    mse = float(np.mean(error ** 2))
    if float(target.min()) >= 0.0 and float(target.max()) <= 1.0:
        data_range = 1.0
    else:
        data_range = max(float(target.max() - target.min()), 1e-12)
    pred_std = float(np.std(prediction))
    true_std = float(np.std(target))
    if pred_std < 1e-12 or true_std < 1e-12:
        pcc = 0.0
    else:
        pcc = float(np.corrcoef(prediction.ravel(), target.ravel())[0, 1])

    pred_spectra = []
    true_spectra = []
    hf_errors = []
    for pred_sample, true_sample in zip(prediction, target):
        k, pred_power = _radial_spectrum(pred_sample)
        _, true_power = _radial_spectrum(true_sample)
        pred_spectra.append(pred_power)
        true_spectra.append(true_power)
        hf_errors.append(_high_frequency_rmse(pred_sample, true_sample))
    mean_pred_power = np.mean(pred_spectra, axis=0)
    mean_true_power = np.mean(true_spectra, axis=0)
    pred_slope = _spectral_slope(k, mean_pred_power)
    true_slope = _spectral_slope(k, mean_true_power)

    lower = min(float(prediction.min()), float(target.min()))
    upper = max(float(prediction.max()), float(target.max()))
    if upper - lower < 1e-12:
        pdf_overlap = 1.0
    else:
        edges = np.linspace(lower, upper, 101)
        pred_hist, _ = np.histogram(prediction, bins=edges, density=True)
        true_hist, _ = np.histogram(target, bins=edges, density=True)
        pdf_overlap = float(np.sum(
            np.minimum(pred_hist, true_hist) * np.diff(edges)))

    return {
        "band_energy_recovery": _band_energy_recovery(prediction, target),
        "hf_rmse": float(np.mean(hf_errors)),
        "mae": float(np.mean(np.abs(error))),
        "pcc": pcc,
        "pdf_overlap": pdf_overlap,
        "psnr": float(20.0 * np.log10(data_range / np.sqrt(max(mse, 1e-12)))),
        "rmse": float(np.sqrt(mse)),
        "spectral_slope": pred_slope,
        "spectral_slope_absolute_error": abs(pred_slope - true_slope),
        "spectral_slope_target": true_slope,
        "ssim": _global_ssim(prediction, target),
    }
