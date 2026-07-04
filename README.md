# KAN-PINN Battery SOH

**Physics-informed Kolmogorov-Arnold Networks for lithium-ion battery state-of-health estimation.**

[![CI](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/actions/workflows/ci.yml/badge.svg)](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

AL-PKAN estimates battery capacity loss `u = 1 − SOH` from a single discharge cycle's voltage and temperature curves, and constrains the prediction to obey a Verhulst (logistic) degradation ODE via an augmented Lagrangian penalty. The idea: a [Kolmogorov-Arnold Network](https://arxiv.org/abs/2404.19756) provides an expressive, interpretable regressor, while the physics term keeps its degradation trajectory physically plausible even where data is sparse.

> **Status:** research prototype. The pipeline runs end-to-end on the MIT/Stanford fast-charging dataset, but benchmark results have not been published yet — treat all numbers you produce with it as experimental.

## How it works

```
discharge cycle ──> resample V(t), T(t) to 1024 pts each ──> 2050-dim feature vector
                                                                     │
                                                              KAN [2050, 64, 64, 1]
                                                                     │
                                                                û = 1 − SOH
                                                                     │
              data loss: MSE(û, u)          physics loss: R = dû/dt − k(û−uᵢ)(1 − (û−uᵢ)/(M−uᵢ))
                        └────────── augmented Lagrangian: L = MSE + λᵀR + (σ/2)‖R‖² ──────────┘
```

- **Model** ([src/kan_pinn.py](src/kan_pinn.py)) — a KAN built on [pykan](https://github.com/KindXiaoming/pykan); the last input feature is the normalized cycle index `t`.
- **Physics** ([src/physics.py](src/physics.py)) — Verhulst degradation residual with learnable rate `k`, saturation `M`, and offset `uᵢ`; `dû/dt` comes from autograd, with a finite-difference fallback.
- **Constraint** ([src/augmented_lagrangian.py](src/augmented_lagrangian.py)) — per-sample Lagrange multipliers `λ` and penalty weight `σ` trained by gradient *ascent* while the model descends (min-max).

## Quick start

```bash
git clone https://github.com/namangoyal-work/KAN-PINN-Battery-SOH.git
cd KAN-PINN-Battery-SOH
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the [MIT/Stanford fast-charging dataset](https://data.matr.io/1/) (Severson et al., 2019) and place the `.mat` (MATLAB v7.3) batch files in `data/raw/`, then:

```bash
# Smoke test on 2 cells, 2 epochs
python main.py --max-cells 2 --epochs 2

# Full run
python main.py
```

Training saves `kan_pinn_model.pth` and reports RMSPE / MAE / R² plus a parity plot on a held-out 20% split.

## Results

**No benchmark numbers are published yet** — that is deliberate. The pipeline is verified end-to-end (unit tests + a synthetic-data smoke run), but honest numbers require a full run on all 124 cells with cell-level splits, which is still on the roadmap. When published, results will land in this table with the exact command and commit hash to reproduce them:

| Dataset | Split | RMSPE | MAE | R² | Command |
|---|---|---|---|---|---|
| MIT/Stanford (124 cells) | *pending* | — | — | — | — |

If you run your own experiments, PRs adding results (with reproduction commands) are very welcome.

## Project structure

```
main.py                     # Data extraction + training + evaluation pipeline
train.py                    # AL-PKAN training loop (min-max optimization)
evaluate.py                 # Metrics + parity plot for a saved checkpoint
src/
  data_processor.py         # Cycle resampling, scaling, feature assembly
  dataset.py                # PyTorch Dataset (SOH -> capacity loss)
  kan_pinn.py               # KAN model
  physics.py                # Verhulst ODE residual
  augmented_lagrangian.py   # Constraint loss
  metrics.py                # RMSPE, MAE, R²
tests/                      # Unit tests (pytest)
```

## Development

```bash
make install-dev   # deps + dev tools + pre-commit hooks
make lint          # ruff check + format check (same as CI)
make test          # unit tests
make coverage      # tests with the CI coverage gate (85% on src/)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, [SUPPORT.md](SUPPORT.md) for getting help, and [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## Roadmap

- [ ] Benchmark on the full 124-cell MIT dataset and publish results
- [ ] Cell-level (rather than cycle-level) train/test splitting to prevent leakage
- [ ] Ablations: KAN vs. MLP backbone, with/without physics constraint
- [ ] Remaining-useful-life (RUL) extrapolation from the learned ODE

## References

- Liu, Z. et al. [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756) (2024)
- Severson, K. A. et al. [Data-driven prediction of battery cycle life before capacity degradation](https://doi.org/10.1038/s41560-019-0356-8), *Nature Energy* (2019)

## License

[GPL-3.0](LICENSE)
