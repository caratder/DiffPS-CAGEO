# Data sources, schema, and access limits

## Sources

The scientific experiments use ERA5 single-level reanalysis as the coarse
input, CERRA single-level reanalysis as the high-resolution target, and IGRA
station observations for independent validation. These products are obtained
from the Copernicus Climate Data Store and are not redistributed here.

- ERA5: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels
- CERRA: https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels
- IGRA: https://cds.climate.copernicus.eu/datasets/insitu-observations-igra-baseline-network

Users must create a free CDS account, accept the applicable dataset licences,
and follow the current attribution requirements. This repository contains no
CDS credential or access token.

## Study subset

- Region: 6.00-18.75 degrees E, 35.00-47.75 degrees N
- Temporal interval: three hours
- Training years: 2010-2019
- Independent test years: 2009 and 2020
- ERA5 input grid: 52 x 52
- CERRA target grid after reprojection: 256 x 256

For each target time, four ERA5 frames correspond to t-6 h, t-3 h, t, and
t+3 h. Auxiliary channels are 10 m zonal wind, 10 m meridional wind, forecast
surface roughness, and terrain height. The first three are time matched to the
target; terrain is static.

## Public NPZ schema

The scripts consume `condition`, `auxiliary`, and `target` arrays as described
in `USER_GUIDE.md`. The public interface deliberately avoids private absolute
paths and NumPy header offsets used by the exploratory code.

For a small review dataset, these arrays may be stored in one NPZ archive. For
full training, store `condition.npy`, `auxiliary.npy`, and `target.npy` in one
directory; the loader memory-maps these arrays. `scripts/prepare_data.py`
creates this scalable directory format from aligned low-wind, target, u10,
v10, roughness, and terrain NumPy arrays. Use `--fit-normalization` only for
2010-2019, then pass that training `normalization.json` with `--normalization`
when preparing 2009 and 2020.

Normalization minima and maxima must be computed only from the 2010-2019
training set, saved with the processed dataset, and reused unchanged for 2009
and 2020. `scripts/prepare_data.py --fit-normalization` writes the resulting
values to `normalization.json`. Archive that generated manifest with the exact
processed-data release used for the reported experiments.

## Synthetic data

`examples/synthetic_data.npz` contains analytically generated smooth fields,
high-frequency perturbations, and random noise. It contains no real person,
station observation, or Copernicus product. Its sole purpose is to verify the
software interface and cannot reproduce the paper's tables or figures.
