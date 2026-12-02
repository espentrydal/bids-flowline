# Contributing to `bids-flowline`

1. Never submit real clinical, neuroimaging, or participant-level data in issues or pull requests. Use synthetic fixtures (`sub-SYN\d+`) only.
2. Enable the repository pre-commit hook once per clone:

```bash
git config core.hooksPath .githooks
```

3. Run linting, tests, and public hygiene checks before opening changes:

```bash
pixi run test
pixi run hygiene
pixi run -e test-dicom2bids python -m scripts.git.check_tabular_files
```
