# Bilevel MPCC Imaging

This repository contains bilevel total-variation imaging experiments formulated
as mathematical programs with complementarity constraints (MPCCs). The current
drivers focus on TV denoising and hyperparameter learning for single images and
small datasets, using `pympcc` to solve relaxed MPCC/MCP formulations with NLP
backends such as IPOPT and filterSQP.

The package includes:

- TV denoising MPCC and MCP problem builders.
- Shared-parameter dataset denoising experiments.
- Image loading, synthetic data, noise, blur, and masking utilities.
- Plotting helpers for reconstructions and learned regularisation maps.
- Tests for the linear solver utilities and TV-MCP construction.

## Requirements

- Python 3.13 or newer. The local `.python-version` is set to Python 3.14.
- [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.
- `pympcc` with its optional solver extras. You can install it with:

  ```bash
  pip install "pympcc[all]"
  ```

- IPOPT/cyipopt and the linear solver libraries required by your `pympcc`
  setup. Some experiment paths use MA57/MA97 if available.
- `pyfiltersqp` is optional. It is only needed when running experiments with
  `--backend filterSQP`.

## Installation

From the repository root:

```bash
uv sync --dev
```

This creates the virtual environment and installs the package plus development
dependencies.

For a plain pip-based setup, create and activate a virtual environment, then
install `pympcc` and this package:

```bash
pip install "pympcc[all]"
pip install -e ".[dev]"
```

If you are developing `pympcc` locally, you can keep an editable checkout next
to this repository and add a local source override in `pyproject.toml`:

```toml
[tool.uv.sources]
pympcc = { path = "../pympcc", editable = true }
```

Use the default `pyproject.toml` when installing the published `pympcc` package
from PyPI instead of a local checkout.

## Running Experiments

Run a single-image TV denoising MPCC experiment from a scikit-image benchmark
image:

```bash
uv run python scripts/run_tv_denoising.py --image camera --N 64 --sigma 0.1 --out results/
```

Run the MCP variant of the same experiment:

```bash
uv run python scripts/run_tv_denoising_mcp.py --image camera --N 64 --sigma 0.1 --out results_mcp/
```

Run with a spatial hyperparameter grid and a warm start:

```bash
uv run python scripts/run_tv_denoising.py \
  --image moon \
  --N 128 \
  --grid-M 8 \
  --strategy scholtes \
  --no-cleanup \
  --safeguards \
  --warm-start \
  --out results/
```

Run a dataset experiment with a shared learned regularisation parameter:

```bash
uv run python scripts/run_tv_denoising_dataset.py \
  --image camera \
  --N 64 \
  --K 5 \
  --sigma 0.1 \
  --out results_dataset/
```

Each experiment script supports `--help` for the full list of options:

```bash
uv run python scripts/run_tv_denoising.py --help
uv run python scripts/run_tv_denoising_mcp.py --help
uv run python scripts/run_tv_denoising_dataset.py --help
```

## Testing

Run the test suite with:

```bash
uv run pytest
```

## Repository Layout

```text
src/bilevel_mpcc_imaging/   Package source code
scripts/                    Experiment entry points
tests/                      Pytest suite
profiling/                  Timing and profiling helpers
EXPERIMENTS.md              Planned numerical experiments and paper artifacts
```
