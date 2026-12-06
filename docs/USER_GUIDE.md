# User guide

## Input

Every command accepts an NPZ archive containing three float32 arrays:

- `condition`: `[N,H,W,4]`, four bilinearly upsampled ERA5 wind-speed frames;
- `auxiliary`: `[N,H,W,4]`, u10, v10, surface roughness, and terrain height;
- `target`: `[N,H,W,1]`, the matching CERRA wind-speed field.

All arrays must use the same sample order and spatial orientation. Values must
be normalized with training-set statistics only. An NPZ file is convenient for
the synthetic example; a directory of three memory-mapped NPY arrays is used
for full training. See `DATA.md` and `scripts/prepare_data.py`.

## Training

`scripts/train.py` trains the deterministic conditional mean first, freezes it
for residual construction, then trains the diffusion denoiser with noise and
spectral-power losses.

Required options: `--config`, `--data`. Optional overrides:
`--stage1-epochs`, `--stage2-epochs`, `--steps-per-epoch`, and `--output`.

Output is a directory with three HDF5 weight files. Training does not overwrite
the source dataset.

## Inference

`scripts/infer.py` requires the same configuration used for training and the
three weight files. `--steps` overrides the configured DDIM steps and
`--ensemble-size` overrides the number of independent samples averaged for
each prediction. The paper configuration uses 15 steps and five members. The
output archive has `prediction` and `target` arrays with identical shapes.

Sampling is repeatable for a fixed seed, software stack, and hardware backend.
Bitwise identity across CPU and GPU kernels is not guaranteed.

## Evaluation

`scripts/evaluate.py` reports MAE, RMSE, PSNR, global SSIM, Pearson correlation,
high-frequency RMSE, four-band energy-recovery ratios, predicted and target
spectral slopes, spectral-slope absolute error, and PDF overlap. It writes JSON
for direct use in automated checks and table-building scripts. Pass the
training `normalization.json` to `--normalization` to report amplitude-dependent
metrics in physical wind-speed units.

## Configuration

`configs/paper.json` records the manuscript configuration. `configs/smoke.json`
is deliberately smaller and may only be used to test software behavior.
