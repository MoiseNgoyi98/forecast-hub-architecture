# Environment

Hardware and software used for every run reported in this project. Each run
also records its own environment in `results/runs/runs.csv`.

## Hardware

- Chip: Apple M5
- Memory: 16.0 GB
- Operating system: macOS 26.5.1
- Training devices used: cpu, mps (MPS = Apple GPU through PyTorch).

## Software

- Python 3.11.17
- torch 2.15.0
- numpy 2.4.6
- pandas 3.1.1
- lightgbm 4.7.0
- Exact versions of every package: `requirements.txt`.

## Reproducibility

- Code version when this file was written: commit `8ea49ba`.
- Base seed: 42; stability seeds: 42, 123, 2026.
- Data subset: `configs/subset.yaml` (fingerprint `419384ca6f50`).
- Configuration: `configs/base.yaml`, `configs/features.yaml`, `configs/models/*.yaml`; each run stores the hash of its configuration.
- Mixed precision is not used; every model trains in float32.
- Seeded runs are bit-for-bit reproducible on the CPU; on the MPS GPU, repeated runs can differ slightly because some GPU kernels are not deterministic.
