# Security Policy

## Supported versions

This is a research project without formal releases; only the latest `main` branch is supported.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Instead, use
[GitHub private vulnerability reporting](https://github.com/namangoyal-work/KAN-PINN-Battery-SOH/security/advisories/new)
to report it privately.

What to expect:

- **Acknowledgement** within 7 days.
- **Assessment and fix timeline** communicated within 14 days of acknowledgement.
- **Credit** in the advisory and changelog if you'd like it (tell us how you want to be credited).

Please include a minimal reproduction and the impact you believe it has. Coordinated disclosure is appreciated — give us a chance to ship a fix before publishing details.

## Scope notes for users

- **Checkpoints:** `torch.load` is called with `weights_only=True`, which blocks arbitrary code execution from pickles. Still, only load checkpoints you trust.
- **Datasets:** the data loader parses HDF5/`.mat` files with `h5py`; malformed files can at worst crash the process, but only run it on datasets from sources you trust (e.g., the official MIT/Stanford release).
- **Dependencies:** monitored monthly via Dependabot; PRs are additionally screened by the dependency-review workflow.
- This project does not run servers, open network sockets, or handle credentials.
