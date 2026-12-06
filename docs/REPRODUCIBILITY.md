# Reproducibility map

| Paper element | Public implementation | Command or configuration |
|---|---|---|
| Conditional mean | `build_regression_unet` | Stage 1 of `scripts/train.py` |
| Residual diffusion | `DiffPSTrainer` | Stage 2 of `scripts/train.py` |
| SpecFNO | `diffps.layers.SpecFNO` | Enabled in every encoder level |
| BHC | `BoundaryHighFrequencyCorrection` | Enabled in every decoder level |
| SACA | `SpectrumAwareAttention` | Enabled in denoiser residual blocks |
| Spectral power loss | `spectral_power_loss` | `spectral_loss_weight` |
| 15-step sampling | `DiffPSTrainer.sample` | `diffusion_steps: 15` |
| Five-member mean | repeated `sample` calls | `ensemble_size: 5` |
| Spatial/spectral metrics, including SSIM and band recovery | `diffps.metrics.evaluate` | `scripts/evaluate.py` |

## Reproducing the software path

Run `python scripts/smoke_test.py`. This is self-contained and uses synthetic
data plus a small model.

## Reproducing the scientific results

1. Acquire ERA5, CERRA, and IGRA under their current terms.
2. Reproject and align the grids, then create NPZ files following `DATA.md`.
3. Verify and record the training-only normalization manifest.
4. Train with `configs/paper.json` and the fixed seed.
5. Infer separately for 2009 and 2020 with 15 steps and five ensemble members.
6. Evaluate each year and retain machine-readable JSON outputs.

For an archival release, retain the exact tagged source, `paper.json`, generated
training-only `normalization.json`, model checkpoints, and machine-readable
metrics together. Report any intentional deviation from `paper.json` rather
than silently changing the configuration.
