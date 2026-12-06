# Quick start tutorial

From the repository root:

```bash
python -m pip install -e .
python scripts/make_synthetic_data.py
python scripts/smoke_test.py
```

The test creates `examples/synthetic_data.npz`, trains both stages for a
minimal number of updates, and writes the following ignored artifacts:

- `artifacts/smoke/regression.weights.h5`
- `artifacts/smoke/denoiser.weights.h5`
- `artifacts/smoke/ema_denoiser.weights.h5`
- `artifacts/smoke/predictions.npz`
- `artifacts/smoke/metrics.json`

Success ends with `SMOKE TEST PASSED`. Metric values can vary slightly across
TensorFlow builds; shapes must match and every output must be finite.

To exercise the separate inference and evaluation commands:

```bash
python scripts/infer.py --config configs/smoke.json \
  --data examples/synthetic_data.npz --weights artifacts/smoke \
  --output artifacts/smoke/inference.npz --steps 2
python scripts/evaluate.py --input artifacts/smoke/inference.npz \
  --output artifacts/smoke/inference_metrics.json
```

