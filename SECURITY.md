# Security Policy

## Supported versions

This is a research project without formal releases; only the latest `main` branch is supported.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Instead, use
[GitHub private vulnerability reporting](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/security/advisories/new)
to report it privately. You can expect an initial response within a week.

## Scope notes

- `torch.load` is called with `weights_only=True`; loading checkpoints from untrusted sources is still discouraged.
- The data loader parses HDF5/`.mat` files — only run it on datasets you trust (e.g., the official MIT/Stanford release).
