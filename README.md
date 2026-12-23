<div align="center">

# Synthetic Data for Cancer Research

**Medical data scarcity and validation**

[![Paper](https://img.shields.io/badge/Paper-2026-24476e)](https://doi.org/10.1109/JBHI.2025.3595371) [![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="docs/overview.svg" alt="Synthetic Data for Cancer Research: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.1109/JBHI.2025.3595371) - [Getting started](#getting-started) - [Data and reproducibility](#data-and-reproducibility) - [Citation](#citation)

</div>

## Overview

Experimental code accompanying the study of synthetic tabular data generation in low-sample medical settings, using transfer and meta-learning approaches and evaluating statistical similarity alongside downstream classification and survival-analysis utility.

### What's included

- Preprocessing for classification and survival datasets.
- Classification and time-to-event generation and evaluation scripts.
- Change-of-task experiments and additional experimental documentation as described in the repository.

## Getting started

The original/current documented Python environment is **3.9**. The original documentation targets Ubuntu/Linux.

```bash
git clone https://github.com/Patricia-A-Apellaniz/medical_low_sample_generator.git
cd medical_low_sample_generator
python -m venv .venv
source .venv/bin/activate  # Linux/macOS; on Windows use .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

The requirements file includes a mixture of version pins and unpinned packages. It preserves the original listed dependencies; exact replication requires the environment used for the experiments. The complete experiment workflow has not been rerun in the audit.

## Running the experiments

The preprocessing scripts use paths relative to `data/`. From the repository root:

```bash
cd data
python main_preprocess_class_data.py
python main_preprocess_sa_data.py
cd ..
```

Run the main experiments from the repository root:

```bash
python src/main_class_data.py
python src/main_sa_data.py
```

After the corresponding experiments produce the required artifacts, run the additional task-change evaluations:

```bash
python src/main_class_data_change_task.py
python src/main_sa_data_change_task.py
```

Review experiment-specific paths and configurations before running. Previously computed outputs are documented under `results/`.

## Data and reproducibility

Classification data follow the original article's dataset references; the preprocessing script expects CSV inputs under `data/raw_data/class_data/`. Survival categories include METABRIC, GBSG, WHAS, NWTCO, PBC and STD. The paper references [PyCox](https://github.com/havakv/pycox) and [SAVAE](https://github.com/Patricia-A-Apellaniz/savae) as sources. Reuse must respect the primary source's terms and any applicable healthcare data conditions.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

Related methodology: [Artificial Inductive Bias](https://github.com/Patricia-A-Apellaniz/low_sample_data_generator). Research use only; the experiments do not establish clinical deployment or formal privacy guarantees.

## Citation

Patricia A. Apellániz, Borja Arroyo Galende, Ana Jiménez, Juan Parras, Santiago Zazo (2026). *Advancing Cancer Research With Synthetic Data Generation in Low-Data Scenarios.* IEEE Journal of Biomedical and Health Informatics, 30(2), 1666-1679. [DOI: 10.1109/JBHI.2025.3595371](https://doi.org/10.1109/JBHI.2025.3595371).

```bibtex
@article{apellaniz2026medicallowsamplegenerator,
  title = {Advancing Cancer Research With Synthetic Data Generation in Low-Data Scenarios},
  author = {Apellániz, Patricia A. and Arroyo Galende, Borja and Jiménez, Ana and Parras, Juan and Zazo, Santiago},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year = {2026},
  volume = {30},
  number = {2},
  pages = {1666--1679},
  doi = {10.1109/JBHI.2025.3595371}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The original software is distributed under the [MIT License](LICENSE). Third-party code, datasets and model artifacts remain subject to their own terms; see the data and reproducibility section.

## Contact

Patricia A. Apellániz - [Research website](https://patricia-a-apellaniz.github.io/) - [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)


## Technical checks

A CPU smoke test passed during the 23 December 2026 audit in a shared Python 3.9 environment (survival model forward/backward and SDV metadata on synthetic data). It uses generated fixtures, not the paper's datasets, and does not reproduce the published tables or verify the complete experiment protocol. The constraints file records observed package versions, not the original experimental environment or a complete dependency lock. To attempt the same check in a clean environment (Linux, with [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.9 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt -c constraints-audit.txt
.venv/bin/python scripts/smoke_test.py
```

The standalone clean-environment installation has not yet been verified for this repository. Historical configurations, data and results remain unchanged.
