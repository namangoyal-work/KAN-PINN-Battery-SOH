# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-07-04

First structured release: the original research prototype, professionalized.

### Fixed
- Syntax error in `evaluate.py` that prevented the module from importing.
- `AugmentedLagrangianLoss.forward` was accidentally nested inside `__init__` and never callable.
- SOH was inverted twice (once in `main.py`, once in the dataset), so the model trained on SOH instead of capacity loss.
- The normalized cycle index is now routed through the model input, so `du/dt` comes from autograd instead of always falling back to finite differences.
- Epoch counter in training logs; `torch.load` now uses `weights_only=True`.

### Added
- CLI for the pipeline (`--data-path`, `--epochs`, `--batch-size`, `--max-cells`, `--output`).
- Unit tests for data processing, dataset, physics residual, constraint loss, and metrics.
- CI (lint, format, tests with coverage gate), Ruff config, pre-commit hooks.
- Community docs: README, CONTRIBUTING, SECURITY, SUPPORT, CODE_OF_CONDUCT, CITATION.cff, issue/PR templates, CODEOWNERS, dependabot.

### Changed
- Classes renamed to PascalCase (`KANPINN`, `VerhulstPhysics`, `AugmentedLagrangianLoss`); docstrings and type hints added throughout.
- `requirements.txt` populated (was empty), including pykan's undeclared dependencies.

### Removed
- Committed editor/OS artifacts (`.DS_Store`, vim swapfile) and pykan `model/` checkpoints.

[Unreleased]: https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/releases/tag/v0.1.0
