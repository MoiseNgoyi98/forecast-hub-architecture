# ADR 0016: Container with mounted data and models, CPU only

- Status: accepted
- Date: 2026-11-28

## Context

The REST API (ADR 0015) is to run anywhere Docker runs, without a Python
environment on the host. Two constraints shape the image: the Kaggle data may
not be redistributed, so neither the raw files nor the panel derived from
them may be part of an image; and the trained models are results of the
project's runs, kept outside version control. Serving needs no GPU (a cold
request costs about 40 ms on the CPU, section 3 of `step5_plan.md`), while
a default PyTorch wheel for Linux brings CUDA libraries of several gigabytes.

## Decision

- **Base and packages**: `python:3.11-slim`; PyTorch 2.15.0 from the CPU-only
  index; the serving packages of `requirements-serve.txt` at the versions of
  `requirements.txt` (FastAPI, Uvicorn, Pydantic, pandas, NumPy, PyArrow,
  PyYAML, Matplotlib, which restoring a network imports through the training
  observers). No LightGBM, scikit-learn, notebook or test tools.
- **Code only**: `.dockerignore` is an allow-list (`src/`, `configs/`,
  `requirements-serve.txt`); the image copies nothing else. `data/processed`
  and `models` exist in the image as empty mount points.
- **Data and models mounted read-only** at run time (`docker run -v ...:ro`,
  or `compose.yaml`); without them the service stops at start-up and names the
  missing file.
- **Unprivileged**: the service runs as user `forecast` (uid 10001); the code
  is made readable by every user (the copies keep the host's file modes).
- **No bytecode caches on disk** (`pip install --no-compile`): 222 MB less;
  the modules the service imports are compiled in memory at start-up (2.7 s
  to the first healthy answer instead of 2.4 s).
- **Health check**: `GET /health` with Python's standard library.
- **Local only**: the image is built and run on this machine; it is not
  pushed to any registry.

## Alternatives considered

- **Copy the panel and models into the image**: one artefact to ship, but the
  image would redistribute data derived from the Kaggle files.
- **Default PyTorch wheel**: CUDA libraries the service never uses.
- **Multi-stage build**: nothing is compiled, so a build stage would hold the
  same files.
- **Deleting parts of the installed packages** (PyTorch's C++ headers, 64 MB):
  smaller, but the image would no longer hold the packages as released.
- **Running as root**: simpler file permissions; any flaw in the service
  would act with full rights in the container.

## Consequences

- Unpacked image: 1,185 MiB (1.16 GiB, 1.24 GB), of which PyTorch is 693 MiB
  and PyArrow 156 MiB; Docker Desktop lists 1.58 GB because its image store
  also counts the compressed layers. The target was 1.2 GB; it holds in GiB,
  not in decimal gigabytes.
- The container answers like the local service: forecasts differ by at most
  7.9e-8 relative (PyTorch's Linux and macOS CPU builds); cold requests stay
  under 500 ms at the 95th percentile (178 ms measured).
- On a Linux host, the mounted files must be readable by uid 10001.
- `tests/test_container.py` builds the image, checks its content, size and
  user, runs it with the mounts and compares it with the local service
  (skipped without Docker); `tests/test_container_files.py` checks the
  allow-list, the copies, the versions and the read-only mounts without
  Docker.
