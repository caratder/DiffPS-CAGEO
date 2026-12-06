# Public release scope

This is a minimal research-software release for evaluating the method and the
principal computational claims in the accompanying manuscript.

## Included

- the SpecFNO, BHC, and SACA implementations;
- regression and residual-diffusion model construction;
- two-stage training, AdamW configuration, EMA, and DDIM-style inference;
- paper-scale and synthetic-test configurations;
- preprocessing interfaces, evaluation metrics, and command-line entry points;
- synthetic data and small dummy weights for a reproducible software test;
- installation, data, user, tutorial, and reproducibility documentation.

## Excluded

- ERA5, CERRA, and IGRA files governed by their providers' access terms;
- private filesystem paths, credentials, internal logs, and project-management
  records;
- exploratory notebooks, abandoned variants, failed runs, duplicate figures,
  and unrelated baseline implementations;
- third-party source code not required to run this implementation.

The exclusions above reduce disclosure of nonessential project material. They
do not remove the implementation required to inspect and run the manuscript's
central method. Removing the core layers, model construction, training,
inference, evaluation, or runnable example would make this release unsuitable
for independent software assessment.
