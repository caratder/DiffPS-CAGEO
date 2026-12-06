# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two-stage training and deterministic DDIM-style inference."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .layers import spectral_power_loss
from .models import build_denoiser, build_regression_unet


def load_config(path):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


class DiffPSTrainer:
    """Own the regression model, residual denoiser, EMA model, and samplers."""

    def __init__(self, config):
        self.config = dict(config)
        c = self.config
        regression_channels = c["input_frames"] + c["auxiliary_channels"]
        condition_channels = regression_channels + c["output_channels"]
        self.regression = build_regression_unet(
            c["image_size"], regression_channels, c["output_channels"],
            c["widths"], c["block_depth"])
        self.denoiser = build_denoiser(
            c["image_size"], condition_channels, c["output_channels"],
            c["widths"], c["block_depth"], c["low_modes"],
            c["radial_bins"], c["patch_size"])
        self.ema_denoiser = keras.models.clone_model(self.denoiser)
        self.ema_denoiser.set_weights(self.denoiser.get_weights())
        self.optimizer = keras.optimizers.experimental.AdamW(
            learning_rate=c["stage2_learning_rate"],
            weight_decay=c["weight_decay"])
        self.regression_optimizer = keras.optimizers.experimental.AdamW(
            learning_rate=c["stage1_learning_rate"],
            weight_decay=c["weight_decay"])

    def _schedule(self, diffusion_time):
        start = tf.acos(tf.cast(self.config["max_signal_rate"], tf.float32))
        end = tf.acos(tf.cast(self.config["min_signal_rate"], tf.float32))
        angle = start + diffusion_time * (end - start)
        return tf.sin(angle), tf.cos(angle)

    @tf.function
    def train_regression_step(self, condition, auxiliary, target):
        with tf.GradientTape() as tape:
            prediction = self.regression(
                tf.concat([condition, auxiliary], axis=-1), training=True)
            loss = tf.reduce_mean((prediction - target) ** 2)
        gradients = tape.gradient(loss, self.regression.trainable_weights)
        self.regression_optimizer.apply_gradients(
            zip(gradients, self.regression.trainable_weights))
        return loss

    def train_regression(self, condition, auxiliary, target, epochs=None, steps=None):
        epochs = epochs or self.config["stage1_epochs"]
        steps = steps or self.config["stage1_steps_per_epoch"]
        batch_size = self.config["batch_size"]
        rng = np.random.default_rng(self.config["seed"])
        history = []
        for epoch in range(epochs):
            losses = []
            for _ in range(steps):
                index = rng.integers(0, len(target), size=batch_size)
                loss = self.train_regression_step(
                    tf.convert_to_tensor(condition[index]),
                    tf.convert_to_tensor(auxiliary[index]),
                    tf.convert_to_tensor(target[index]))
                losses.append(float(loss.numpy()))
            mean_loss = float(np.mean(losses))
            history.append(mean_loss)
            print(f"stage1_epoch={epoch + 1} mse={mean_loss:.6f}")
        return history

    @tf.function
    def train_diffusion_step(self, condition, auxiliary, target):
        mean = tf.stop_gradient(self.regression(
            tf.concat([condition, auxiliary], axis=-1), training=False))
        residual = target - mean
        batch = tf.shape(target)[0]
        noise = tf.random.normal(tf.shape(residual))
        diffusion_time = tf.random.uniform((batch, 1, 1, 1))
        noise_rate, signal_rate = self._schedule(diffusion_time)
        noisy_residual = signal_rate * residual + noise_rate * noise
        joint_condition = tf.concat([condition, auxiliary, mean], axis=-1)
        model_input = tf.concat([joint_condition, noisy_residual], axis=-1)
        with tf.GradientTape() as tape:
            predicted_noise = self.denoiser(
                [model_input, noise_rate ** 2], training=True)
            predicted_residual = (noisy_residual - noise_rate * predicted_noise) \
                / tf.maximum(signal_rate, 1e-5)
            noise_loss = tf.reduce_mean((noise - predicted_noise) ** 2)
            spectrum_loss = spectral_power_loss(
                residual, predicted_residual, bins=self.config["radial_bins"])
            total = noise_loss + self.config["spectral_loss_weight"] * spectrum_loss
        gradients = tape.gradient(total, self.denoiser.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.denoiser.trainable_weights))
        decay = tf.cast(self.config["ema_decay"], tf.float32)
        for weight, ema_weight in zip(self.denoiser.weights, self.ema_denoiser.weights):
            ema_weight.assign(decay * ema_weight + (1.0 - decay) * weight)
        return total, noise_loss, spectrum_loss

    def train_diffusion(self, condition, auxiliary, target, epochs=None, steps=None):
        epochs = epochs or self.config["stage2_epochs"]
        steps = steps or self.config["steps_per_epoch"]
        batch_size = self.config["batch_size"]
        rng = np.random.default_rng(self.config["seed"])
        history = []
        for epoch in range(epochs):
            totals = []
            for _ in range(steps):
                index = rng.integers(0, len(target), size=batch_size)
                values = self.train_diffusion_step(
                    tf.convert_to_tensor(condition[index]),
                    tf.convert_to_tensor(auxiliary[index]),
                    tf.convert_to_tensor(target[index]))
                totals.append([float(value.numpy()) for value in values])
            mean_values = np.mean(totals, axis=0)
            history.append(mean_values.tolist())
            print(f"epoch={epoch + 1} total={mean_values[0]:.6f} "
                  f"noise={mean_values[1]:.6f} spectral={mean_values[2]:.6f}")
        return history

    def sample(self, condition, auxiliary, steps=None, seed=None):
        steps = steps or self.config["diffusion_steps"]
        seed = self.config["seed"] if seed is None else seed
        tf.keras.utils.set_random_seed(seed)
        mean = self.regression(tf.concat([condition, auxiliary], axis=-1), training=False)
        joint_condition = tf.concat([condition, auxiliary, mean], axis=-1)
        residual = tf.random.normal(tf.shape(mean), seed=seed)
        batch = tf.shape(mean)[0]
        for step in range(steps):
            time = tf.ones((batch, 1, 1, 1)) * (1.0 - step / steps)
            noise_rate, signal_rate = self._schedule(time)
            model_input = tf.concat([joint_condition, residual], axis=-1)
            predicted_noise = self.ema_denoiser(
                [model_input, noise_rate ** 2], training=False)
            clean = (residual - noise_rate * predicted_noise) \
                / tf.maximum(signal_rate, 1e-5)
            next_time = tf.maximum(time - 1.0 / steps, 0.0)
            next_noise, next_signal = self._schedule(next_time)
            residual = next_signal * clean + next_noise * predicted_noise
        return tf.clip_by_value(mean + clean, 0.0, 1.0)

    def sample_ensemble(self, condition, auxiliary, steps=None,
                        ensemble_size=None, seed=None):
        """Return the mean of independently seeded diffusion samples."""
        count = ensemble_size or self.config["ensemble_size"]
        base_seed = self.config["seed"] if seed is None else seed
        members = [self.sample(condition, auxiliary, steps=steps,
                               seed=base_seed + member)
                   for member in range(count)]
        return tf.reduce_mean(tf.stack(members, axis=0), axis=0)

    def save_weights(self, directory):
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        self.regression.save_weights(output / "regression.weights.h5")
        self.denoiser.save_weights(output / "denoiser.weights.h5")
        self.ema_denoiser.save_weights(output / "ema_denoiser.weights.h5")

    def load_weights(self, directory):
        source = Path(directory)
        self.regression.load_weights(source / "regression.weights.h5")
        self.denoiser.load_weights(source / "denoiser.weights.h5")
        self.ema_denoiser.load_weights(source / "ema_denoiser.weights.h5")
