# Installation and compute requirements

## Reference environment

- Operating system used for the public test: Windows 10/11 or Linux x86-64
- Python: 3.10
- TensorFlow: 2.12.0
- NumPy: 1.23.4
- SciPy: 1.10.1

Create the exact environment with `environment.yml`, or use:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Hardware

The synthetic smoke test requires approximately 2 GB RAM and runs on a CPU.
The manuscript experiments used two NVIDIA RTX A6000 GPUs with a batch size of
16. The public scripts also run on a single supported GPU, although equivalent
runtime and memory behavior are not guaranteed. Users with less GPU memory can
lower the batch size for software evaluation, but that is not the paper
configuration. Full training takes substantially longer than the smoke test;
runtime depends on GPU, storage throughput, and data format.

GPU users must install a TensorFlow-compatible NVIDIA driver and CUDA/cuDNN
stack. TensorFlow's official compatibility table is authoritative for the
chosen platform.

## Verification

```bash
python -c "import tensorflow as tf; import diffps; print(tf.__version__, diffps.__version__)"
python scripts/smoke_test.py
```
