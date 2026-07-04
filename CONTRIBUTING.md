# Contributing

Thanks for your interest in improving KAN-PINN-Battery-SOH! Contributions of all kinds are welcome — bug reports, experiments, docs, and code.

## Getting set up

```bash
git clone https://github.com/namangoyal-work/KAN-PINN-Battery-SOH.git
cd KAN-PINN-Battery-SOH
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt ruff pytest pre-commit
pre-commit install
```

## Making changes

1. Fork the repo and create a branch from `main`.
2. Make your change. Keep PRs focused — one topic per PR.
3. Make sure the quality gates pass locally:

   ```bash
   ruff check .           # lint
   ruff format --check .  # formatting
   pytest                 # unit tests
   ```

4. Add or update tests for any behavior change.
5. Open a pull request using the template. CI must be green before review.

## Guidelines

- **Style** is enforced by [Ruff](https://docs.astral.sh/ruff/) (config in `pyproject.toml`) — no debates needed, just run it.
- **Commits**: short imperative subject line ("Add cell-level split option"), body explains *why* if non-obvious.
- **Experiments**: if a change affects model behavior (loss, features, physics), include before/after metrics or a plot in the PR description, along with the exact command used.
- **Data** never goes in the repo — `.mat` files, checkpoints, and plots are gitignored.

## Reporting bugs & proposing features

Use the [issue templates](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/issues/new/choose). For bugs, include your Python/PyTorch versions and the exact command that failed.

## Questions?

Open a [discussion or issue](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/issues) — happy to help.
