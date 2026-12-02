# bids-flowline

Independent third-party open-source neuroimaging DICOM-to-BIDS, data-product release, QC v3 contract, and pipeline scaffolding framework compatible with the [Brain Imaging Data Structure (BIDS)](https://bids.neuroimaging.io/) standard (not officially affiliated with `bids-standard`).

Built on Python (`>=3.11`), [Pixi](https://pixi.sh/), and [DVC](https://dvc.org/).

## Repository Layout

- [packages/datasets/](packages/README.md) (`flowline.datasets`): Self-contained PEP 420 namespace package bundling declarative dataset descriptors, resumable per-subject streaming stage runners (`flowline-stage`), release/QC v3 validators, bundled schemas/contracts, and the static pipeline scaffolder (`new-dataset`).
- [packages/dicom2bids/](packages/README.md) (`dicom2bids`): Unified DICOM-to-BIDS converter CLI with `importlib.metadata` entry-point plugin discovery (`dicom2bids.heuristics`) and open-dataset adapters (`adni`, `acid`, `hc`, `synthetic-mri`).
- [templates/adapter-plugin/](templates/adapter-plugin/README.md): Standalone Python package template for private or custom out-of-tree adapters.
- `fixtures/synthetic/synthetic-mri/`: Tiny synthetic MRI fixture (`sub-SYN001`, `sub-SYN002`) powering end-to-end CI with zero real participant data.

## Runtime Requirements

Pixi installs all Python dependencies plus required external binaries automatically:

- `dcm2niix` (DICOM to NIfTI conversion)
- `zstd` (deterministic per-subject `.tar.zst` archival and integrity verification)
- `deno` (BIDS Validator execution)
- `jq` (JSON report parsing in shell gates)

## Quickstart

```bash
pixi install
pixi run test
pixi run hygiene
```

## Installing Packages From a Pinned Commit SHA

Downstream study repositories can install `flowline-datasets` and `dicom2bids` directly from a pinned 40-character Git SHA without vendoring internal scripts or contracts:

```toml
[pypi-dependencies]
flowline-datasets = { git = "https://github.com/espentrydal/bids-flowline.git", rev = "<40-char-sha>", subdirectory = "packages/datasets" }
dicom2bids = { git = "https://github.com/espentrydal/bids-flowline.git", rev = "<40-char-sha>", subdirectory = "packages/dicom2bids" }
```

## Adding a Dataset or Private Adapter

- Follow [docs/runbooks/adding-a-dataset.md](docs/runbooks/adding-a-dataset.md) to scaffold a new dataset with `pixi run new-dataset`.
- Follow [templates/adapter-plugin/README.md](templates/adapter-plugin/README.md) to build an external or private adapter package that registers under `[project.entry-points."dicom2bids.heuristics"]`.
