# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spectral and spatial modules used by DiffPS."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="diffps")
class SpecFNO(layers.Layer):
    """Full-band spectral modulation used on encoder features.

    Low modes receive per-channel complex weights. All remaining modes are
    retained and modulated by per-channel gains over logarithmic radial bins.
    """

    def __init__(self, channels: int, low_modes: int = 16,
                 radial_bins: int = 8, k_min: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.low_modes = int(low_modes)
        self.radial_bins = int(radial_bins)
        self.k_min = float(k_min)

    def build(self, input_shape):
        shape = (self.channels, self.low_modes, self.low_modes)
        self.low_real = self.add_weight(
            "low_real", shape=shape,
            initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.low_imag = self.add_weight(
            "low_imag", shape=shape,
            initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.radial_gain = self.add_weight(
            "radial_gain", shape=(self.channels, self.radial_bins),
            initializer=keras.initializers.Constant(1.1))
        self.mix_logit = self.add_weight(
            "mix_logit", shape=(1,), initializer="zeros")
        super().build(input_shape)

    def _radial_bins(self, height, frequency_width):
        kx = tf.cast(tf.range(height), tf.float32)
        ky = tf.cast(tf.range(frequency_width), tf.float32)
        kx = tf.minimum(kx, tf.cast(height, tf.float32) - kx)
        grid_x, grid_y = tf.meshgrid(kx, ky, indexing="ij")
        radius = tf.sqrt(grid_x ** 2 + grid_y ** 2)
        full_width = 2 * (frequency_width - 1)
        max_radius = tf.cast(tf.minimum(height, full_width), tf.float32) / 2.0
        numerator = tf.math.log(tf.maximum(radius, self.k_min))
        numerator -= tf.math.log(tf.constant(self.k_min, tf.float32))
        denominator = tf.math.log(max_radius + 1e-8)
        index = tf.cast(
            numerator / (denominator + 1e-8) * (self.radial_bins - 1),
            tf.int32)
        return tf.clip_by_value(index, 0, self.radial_bins - 1)

    def call(self, inputs):
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        modes = self.low_modes
        spectrum = tf.signal.rfft2d(tf.transpose(inputs, [0, 3, 1, 2]))
        frequency_width = tf.shape(spectrum)[3]

        low = spectrum[:, :, :modes, :modes]
        low_real = tf.math.real(low)
        low_imag = tf.math.imag(low)
        weight_real = self.low_real[None, ...]
        weight_imag = self.low_imag[None, ...]
        low = tf.complex(
            low_real * weight_real - low_imag * weight_imag,
            low_real * weight_imag + low_imag * weight_real)
        pad_h = height - modes
        pad_w = frequency_width - modes
        low = tf.pad(low, [[0, 0], [0, 0], [0, pad_h], [0, pad_w]])

        low_mask = tf.pad(
            tf.ones((modes, modes), tf.complex64),
            [[0, pad_h], [0, pad_w]])
        high = spectrum * (1.0 - low_mask[None, None, ...])
        bins = self._radial_bins(height, frequency_width)
        gains = tf.gather(self.radial_gain, bins, axis=1)
        gains = tf.abs(gains)[None, ...]
        high = tf.complex(tf.math.real(high) * gains,
                          tf.math.imag(high) * gains)

        reconstructed = tf.signal.irfft2d(
            low + high, fft_length=tf.stack([height, width]))
        reconstructed = tf.transpose(reconstructed, [0, 2, 3, 1])
        mix = tf.sigmoid(self.mix_logit)
        return inputs + mix * (reconstructed - inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels, "low_modes": self.low_modes,
                       "radial_bins": self.radial_bins,
                       "k_min": self.k_min})
        return config


@keras.utils.register_keras_serializable(package="diffps")
class BoundaryHighFrequencyCorrection(layers.Layer):
    """Patch-wise decomposition into local mean and high-frequency residual."""

    def __init__(self, channels: int, patch_size: int = 4,
                 low_gain: float = 1.0, high_gain: float = 1.3, **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.patch_size = int(patch_size)
        self.low_gain = float(low_gain)
        self.high_gain = float(high_gain)

    def build(self, input_shape):
        self.lambda_low = self.add_weight(
            "lambda_low", shape=(self.channels,),
            initializer=keras.initializers.Constant(self.low_gain))
        self.lambda_high = self.add_weight(
            "lambda_high", shape=(self.channels,),
            initializer=keras.initializers.Constant(self.high_gain))
        super().build(input_shape)

    def call(self, inputs):
        batch = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        p = self.patch_size
        pad_h = tf.math.mod(p - tf.math.mod(height, p), p)
        pad_w = tf.math.mod(p - tf.math.mod(width, p), p)
        padded = tf.pad(inputs, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]])
        hp = height + pad_h
        wp = width + pad_w
        patches = tf.reshape(
            padded, [batch, hp // p, p, wp // p, p, self.channels])
        local_mean = tf.reduce_mean(patches, axis=[2, 4], keepdims=True)
        high_frequency = patches - local_mean
        low_gain = tf.reshape(self.lambda_low, [1, 1, 1, 1, 1, -1])
        high_gain = tf.reshape(self.lambda_high, [1, 1, 1, 1, 1, -1])
        output = low_gain * local_mean + high_gain * high_frequency
        output = tf.reshape(output, [batch, hp, wp, self.channels])
        return output[:, :height, :width, :]

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels, "patch_size": self.patch_size,
                       "low_gain": self.low_gain, "high_gain": self.high_gain})
        return config


@keras.utils.register_keras_serializable(package="diffps")
class SpectrumAwareAttention(layers.Layer):
    """CBAM-style attention augmented with a high-frequency energy ratio."""

    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.reduction = int(reduction)
        hidden = max(self.channels // self.reduction, 4)
        self.mlp_1 = layers.Dense(hidden, activation="relu")
        self.mlp_2 = layers.Dense(self.channels)
        self.spatial_conv = layers.Conv2D(1, 7, padding="same")

    def call(self, inputs):
        average = tf.reduce_mean(inputs, axis=[1, 2])
        maximum = tf.reduce_max(inputs, axis=[1, 2])
        spectrum = tf.signal.rfft2d(tf.transpose(inputs, [0, 3, 1, 2]))
        energy = tf.math.real(spectrum * tf.math.conj(spectrum))
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        frequency_width = tf.shape(energy)[3]
        kx = tf.range(height)
        kx = tf.minimum(kx, height - kx)
        ky = tf.range(frequency_width)
        low_mask = ((kx[:, None] < height // 4)
                    & (ky[None, :] < width // 4))
        is_nyquist = tf.logical_and(
            tf.equal(tf.math.mod(width, 2), 0), tf.equal(ky, width // 2))
        one_sided_weight = tf.where(
            tf.logical_or(tf.equal(ky, 0), is_nyquist), 1.0, 2.0)
        weighted_energy = energy * one_sided_weight[None, None, None, :]
        low = tf.reduce_sum(
            weighted_energy * tf.cast(low_mask[None, None, ...], tf.float32),
            axis=[2, 3])
        total = tf.reduce_sum(weighted_energy, axis=[2, 3]) + 1e-8
        high_ratio = 1.0 - low / total
        descriptor = tf.concat([average, maximum, high_ratio], axis=-1)
        channel_weights = tf.sigmoid(self.mlp_2(self.mlp_1(descriptor)))
        output = inputs * channel_weights[:, None, None, :]
        spatial = tf.concat([
            tf.reduce_mean(output, axis=-1, keepdims=True),
            tf.reduce_max(output, axis=-1, keepdims=True)], axis=-1)
        return output * tf.sigmoid(self.spatial_conv(spatial))

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels, "reduction": self.reduction})
        return config


def radial_power_spectrum(values, bins: int = 8, k_min: float = 1.0):
    """Return the azimuthally averaged power in logarithmic radial bins."""
    shape = tf.shape(values)
    height, width = shape[1], shape[2]
    spectrum = tf.signal.rfft2d(tf.transpose(values, [0, 3, 1, 2]))
    power = tf.reduce_mean(
        tf.math.real(spectrum * tf.math.conj(spectrum)), axis=1)
    kx = tf.cast(tf.range(height), tf.float32)
    frequency_width = tf.shape(power)[2]
    ky = tf.cast(tf.range(frequency_width), tf.float32)
    kx = tf.minimum(kx, tf.cast(height, tf.float32) - kx)
    grid_x, grid_y = tf.meshgrid(kx, ky, indexing="ij")
    radius = tf.sqrt(grid_x ** 2 + grid_y ** 2)
    maximum = tf.cast(tf.minimum(height, width), tf.float32) / 2.0
    low_log = tf.math.log(tf.constant(k_min, tf.float32))
    high_log = tf.math.log(maximum)
    outputs = []
    for index in range(bins):
        lower = tf.exp(low_log + index / bins * (high_log - low_log))
        upper = tf.exp(low_log + (index + 1) / bins * (high_log - low_log))
        mask = tf.cast((radius >= lower) & (radius < upper), tf.float32)
        count = tf.reduce_sum(mask) + 1e-8
        outputs.append(tf.reduce_sum(power * mask[None, ...], axis=[1, 2]) / count)
    return tf.stack(outputs, axis=1)


def spectral_power_loss(target, prediction, bins: int = 8):
    """Mean squared log-power difference over radial wavenumber bins."""
    true_power = radial_power_spectrum(target, bins=bins)
    pred_power = radial_power_spectrum(prediction, bins=bins)
    return tf.reduce_mean((tf.math.log(pred_power + 1e-8)
                           - tf.math.log(true_power + 1e-8)) ** 2)


def set_global_seed(seed: int):
    """Set NumPy and TensorFlow seeds used by public scripts."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
