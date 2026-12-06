# Limitations

- The included synthetic dataset and dummy checkpoint validate execution only.
  They do not reproduce the scientific results.
- Raw ERA5, CERRA, and IGRA products are not redistributed. Users must obtain
  them from the authoritative repositories and accept their terms.
- Full training is computationally expensive and has not been executed as part
  of this release audit.
- Floating-point results may vary across TensorFlow, CUDA, cuDNN, GPU, and CPU
  versions. Seeds control stochastic choices but do not guarantee cross-device
  bitwise identity.
- The release is for research and does not provide operational forecasts or a
  safety-critical weather service.

