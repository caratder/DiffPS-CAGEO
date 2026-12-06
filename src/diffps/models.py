# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Network builders for the two stages of DiffPS."""

from __future__ import annotations

import math
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .layers import BoundaryHighFrequencyCorrection, SpecFNO, SpectrumAwareAttention


def _sinusoidal_embedding(noise_variance, dimensions=64, maximum_frequency=1000.0):
    frequencies = tf.exp(tf.linspace(
        tf.math.log(1.0), tf.math.log(maximum_frequency), dimensions // 2))
    angular = 2.0 * math.pi * frequencies
    embedding = noise_variance * angular[None, None, None, :]
    return tf.concat([tf.sin(embedding), tf.cos(embedding)], axis=-1)


def _residual_block(inputs, width, use_saca):
    residual = inputs
    if inputs.shape[-1] != width:
        residual = layers.Conv2D(width, 1)(residual)
    x = layers.BatchNormalization(center=False, scale=False)(inputs)
    x = layers.Conv2D(width, 3, padding="same", activation="swish")(x)
    x = layers.Conv2D(width, 3, padding="same")(x)
    if use_saca:
        x = SpectrumAwareAttention(width)(x)
    return layers.Add()([x, residual])


def build_regression_unet(image_size, input_channels, output_channels,
                          widths=(64, 128, 256, 512), block_depth=2):
    """Build the deterministic conditional-mean U-Net."""
    inputs = keras.Input((image_size, image_size, input_channels), name="conditioning")
    x = layers.Conv2D(widths[0], 3, padding="same")(inputs)
    skips = []
    for width in widths[:-1]:
        for _ in range(block_depth):
            x = _residual_block(x, width, use_saca=False)
        skips.append(x)
        x = layers.AveragePooling2D(2)(x)
    for _ in range(block_depth):
        x = _residual_block(x, widths[-1], use_saca=False)
    for width, skip in zip(reversed(widths[:-1]), reversed(skips)):
        x = layers.UpSampling2D(2, interpolation="bilinear")(x)
        x = layers.Concatenate()([x, skip])
        for _ in range(block_depth):
            x = _residual_block(x, width, use_saca=False)
    outputs = layers.Conv2D(
        output_channels, 1, kernel_initializer="zeros", name="conditional_mean")(x)
    return keras.Model(inputs, outputs, name="DiffPSRegressionUNet")


def build_denoiser(image_size, condition_channels, output_channels,
                   widths=(64, 128, 256, 512), block_depth=2,
                   low_modes=(16, 12, 8, 4), radial_bins=8, patch_size=4):
    """Build the residual denoiser containing SpecFNO, BHC, and SACA."""
    noisy = keras.Input(
        (image_size, image_size, condition_channels + output_channels),
        name="condition_and_noisy_residual")
    noise_variance = keras.Input((1, 1, 1), name="noise_variance")
    embedding = layers.Lambda(_sinusoidal_embedding)(noise_variance)
    embedding = layers.UpSampling2D(image_size, interpolation="nearest")(embedding)

    x = layers.Conv2D(widths[0], 3, padding="same")(noisy)
    x = layers.Concatenate()([x, embedding])
    skips = []
    for level, width in enumerate(widths[:-1]):
        for _ in range(block_depth):
            x = _residual_block(x, width, use_saca=True)
        x = SpecFNO(width, low_modes[level], radial_bins, name=f"specfno_{level}")(x)
        skips.append(x)
        x = layers.AveragePooling2D(2)(x)
    for _ in range(block_depth):
        x = _residual_block(x, widths[-1], use_saca=True)
    x = SpecFNO(widths[-1], low_modes[-1], radial_bins, name="specfno_bottleneck")(x)
    for level, (width, skip) in enumerate(zip(reversed(widths[:-1]), reversed(skips))):
        x = layers.UpSampling2D(2, interpolation="bilinear")(x)
        x = layers.Concatenate()([x, skip])
        for _ in range(block_depth):
            x = _residual_block(x, width, use_saca=True)
        x = BoundaryHighFrequencyCorrection(
            width, patch_size=patch_size, name=f"bhc_{level}")(x)
    outputs = layers.Conv2D(
        output_channels, 1, kernel_initializer="zeros", name="predicted_noise")(x)
    return keras.Model([noisy, noise_variance], outputs, name="DiffPSDenoiser")
