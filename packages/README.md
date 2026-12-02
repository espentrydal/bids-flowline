# Packages in `bids-flowline`

- `packages/datasets/` (`flowline.datasets`): Self-contained BIDS dataset descriptors, resumable streaming stage runners (`stream`, `adopt`, `validate-archived`, `inventory`, `prepare-release`, `publish-release`), bundled QC v3 & data-product contracts, and static pipeline scaffolder (`new-dataset`).
- `packages/dicom2bids/` (`dicom2bids`): Unified DICOM-to-BIDS converter CLI with `importlib.metadata` entry-point plugin discovery (`dicom2bids.heuristics`) and open-dataset adapters (`adni`, `acid`, `hc`, `synthetic-mri`).
- Planned namespace extensions: `packages/preprocessing/` (`flowline.preprocessing`), `packages/training/` (`flowline.training`), and `packages/gui/` (`flowline.gui`, Herdr-based workflow UI).
