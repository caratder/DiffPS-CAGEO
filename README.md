# DiffPS: spectrally consistent wind-speed downscaling

This repository is the public, review-oriented implementation accompanying
the manuscript **"A Frequency-Modulated Diffusion Model for Spectrally
Consistent Wind Speed Downscaling"**. DiffPS maps four three-hourly ERA5 wind
speed frames and four auxiliary fields to a 256 x 256 CERRA-resolution wind
speed field over the Italian Peninsula.

The release contains the paper's three central components:

- SpecFNO: full-band spectral modulation with low-mode complex weights and
  radial gains at higher wavenumbers;
- BHC: patch-wise boundary high-frequency correction in the spatial domain;
- SACA: spectrum-aware channel and spatial attention.

It also contains two-stage regression/residual-diffusion training, DDIM-style
sampling, spectral loss, evaluation metrics, a synthetic dataset, and a
small dummy checkpoint. The synthetic example checks installation and the
complete software path; it is not evidence for the scientific results.

## Installation

Python 3.10 and TensorFlow 2.12 are the reference versions.

```bash
conda env create -f environment.yml
conda activate diffps
python -m pip install -e .
```

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for pip-only installation and
hardware details.

## Five-minute reproducibility check

```bash
python scripts/make_synthetic_data.py
python scripts/smoke_test.py
```

The smoke test performs one regression update, one residual-diffusion update,
two deterministic sampling steps, saves predictions, and reports metrics.
Expected files and behavior are documented in
[docs/QUICKSTART.md](docs/QUICKSTART.md).

## Paper workflow

```bash
python scripts/train.py --config configs/paper.json --data /path/to/train.npz
python scripts/infer.py --config configs/paper.json --data /path/to/test_2020.npz \
  --weights artifacts/paper --output artifacts/predictions_2020.npz
python scripts/evaluate.py --input artifacts/predictions_2020.npz \
  --output artifacts/metrics_2020.json
```

The accepted input/output schema, preprocessing assumptions, normalization,
and data-source links are in [docs/DATA.md](docs/DATA.md). The mapping from
paper claims to commands is in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). CLI options and expected
behavior are in [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## Scope of this public release

Included: core model implementation, training and inference entry points,
paper configuration, evaluation code, synthetic data, and a dummy model.

Excluded: downloaded ERA5/CERRA/IGRA files, private filesystem paths, obsolete
experiments, duplicate figures, exploratory notebooks, and third-party source
files. These exclusions do not hide the DiffPS method. Data redistribution and
the remaining reproducibility limits are explained in
[docs/DATA.md](docs/DATA.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
The precise inclusion and exclusion boundary is recorded in
[RELEASE_SCOPE.md](RELEASE_SCOPE.md).

## License and third-party material

The code in this repository is proposed for release under the GNU General
Public License, version 3 or (at your option) any later version
(`GPL-3.0-or-later`). Redistribution of covered modified versions must follow
the GPL source and licensing conditions. The GPL does not prevent reading,
running, private modification, or independent reimplementation of the method.

Copyright (C) 2026 The DiffPS Authors. This program is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. See `LICENSE` for the complete
terms.

No upstream source file is included verbatim, but the authors and their
institutions must still confirm that they have the rights needed to license all
derivative contributions. The scientific relationship and citation
obligations are described in
[docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## Citation

Please cite the accompanying article after bibliographic details are assigned.
Before the public release, complete `CITATION.cff` with the article metadata,
repository URL, and archived release DOI when available.

## Support

Use the public repository's issue tracker for reproducibility questions. The
authors do not guarantee suitability for operational forecasting.
