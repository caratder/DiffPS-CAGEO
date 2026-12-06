# Copyright (C) 2026 The DiffPS Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Create the redistributable synthetic test dataset."""

from pathlib import Path
from diffps.data import make_synthetic


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = make_synthetic(root / "examples" / "synthetic_data.npz")
    print(f"Wrote {output}")
