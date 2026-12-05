# Self-Supervised Dynamic Orthogonal Projection (sDOP)

![Graphical abstract: sDOP workflow](assets/graphical_abstract.png)

[View or download the vector graphical abstract (PDF)](assets/graphical_abstract.pdf)

This repository contains the core sDOP implementation and curated scripts for reproducing the paper's main simulation and real-data analyses.

**Manuscript:** *A Universal Unsupervised Method for Calibration Transfer: Self-Supervised Dynamic Orthogonal Projection*.

## Method at a glance

sDOP replaces the target-reference responses used by Dynamic Orthogonal Projection (DOP) with pseudo-responses obtained by rank-based quantile mapping of source-model predictions to the source response scale. It then follows the DOP projection and refitting procedure. The fitted projection and regression model can be applied unchanged to spectra from either instrument, without routing samples by instrument identity.

The method uses unlabelled target spectra during adaptation. Its theoretical argument assumes that source and target response distributions are matched; the real data used in the paper are paired measurements.

## Contents

```text
LICENSE                        MIT license for the code
assets/
  graphical_abstract.png       README preview of the abstract figure
  graphical_abstract.pdf       vector source of the abstract figure
src/
  sdop.py                      sDOP and quantile-mapping implementation
  dop_core.py                  virtual spectra, kernel weights and projection
  baselines.py                 comparison methods and ablations
  pls.py, eval.py              shared model and evaluation utilities
  pycaltransfer-0.1.8/         vendored dependency; license and NOTICE included
experiments/
  main_table.py                real-data main table and appendix runners
  protocol.py                  locked split, adaptation and model settings
  real_common.py               real-data loaders
  target_fraction_scan.py      adaptation-budget analysis
  simulation/
    run_experiment.py          simulation runner
    make_data.py               simulation data generator
    recompute_table_p.py       recompute simulation table statistics
    configs/base_config.json   main simulation configuration
requirements.txt
```

This is a focused release: the core implementation and the scripts that produce the
reported results. It excludes raw datasets, generated result files, diagnostic scripts
and the figure-plotting pipeline. The graphical abstract is included in both preview and
vector formats.

## Environment

The reference environment uses Python 3.10. Install the pinned dependencies from the repository root:

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `pycaltransfer` dependency is vendored under `src/pycaltransfer-0.1.8/`; no separate installation is required. Its third-party MIT license is preserved in that directory.

## Reproducing the main analyses

Run commands from the repository root.

### Synthetic simulation

```bash
python experiments/simulation/run_experiment.py experiments/simulation/configs/base_config.json
```

Results are written under `experiments/simulation/results/base_loading_nogain/simulation_base/`. To recompute the simulation table statistics after the run, execute from `experiments/simulation/`:

```bash
python recompute_table_p.py
```

### Measured-data tables

The measured-data runners expect the `.mat` files listed under [Data](#data) below. From the repository root, run:

```bash
python experiments/main_table.py all --jobs 10
```

For the ten transfer scenarios reported in the appendix:

```bash
python experiments/main_table.py --appendix --repeats 10 --jobs 10
```

Outputs are written to `experiments/results/`. The split and model settings are centralized in `experiments/protocol.py`.

### Adaptation-budget scan

```bash
python experiments/target_fraction_scan.py --jobs 10
```

This writes the scan results under `experiments/results/`. These scripts perform model fitting and may take substantially longer than the simulation, depending on hardware and process settings.

## Data

Raw measured datasets are **not** included in this repository. To run the measured-data analyses, obtain the datasets from their original sources and place these files in `experiments/`:

- `corn.mat`
- `nir_data.mat`
- `nir_shootout_2002.mat`

Please verify the applicable source terms before downloading, redistributing, or committing any dataset. The code does not download these files automatically.

## AI assistance

Large language models (DeepSeek, GPT) were used as writing and coding assistants during
the preparation of this repository. All code, analyses and results were reviewed,
validated and are the responsibility of the authors.

## Licensing

The sDOP code in this repository is released under the MIT License; see `LICENSE`. You may
use, modify and redistribute it, including for commercial purposes, provided the copyright
notice is retained. The vendored `pycaltransfer` component carries its own MIT license,
included at `src/pycaltransfer-0.1.8/LICENSE`.

The graphical abstract in `assets/` reproduces a figure from the manuscript and is included
for reference. It is not covered by the MIT license; reuse of that figure is subject to the
terms of the publication.
