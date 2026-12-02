# Contributor and Agent Guidelines (`bids-flowline`)

- This repository is **public**. Never commit real research data, participant IDs, clinical tables, private hostnames, or credentials.
- Use only synthetic fixtures under `fixtures/synthetic/` (`sub-SYN\d+`, `<= 1 MiB` per file) and clearly synthetic test IDs (`999_S_0001`, `HCA0000001`, `I9000001`).
- Run commands through Pixi (`pixi run test`, `pixi run hygiene`).
- Keep bundled `contracts/*.sha256` digests immutable: create a new contract version instead of editing released contracts.
- Before committing, verify `pixi run hygiene`, `pixi run -e test-dicom2bids python -m scripts.git.check_tabular_files`, and `pixi run test`.
