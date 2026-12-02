# Custom / Private `dicom2bids` Adapter Plugin Template

Copy this directory into a private repository (for example `adapters/<study>/`) to register a cohort-specific DICOM-to-BIDS heuristic via Python entry points without modifying `bids-flowline`.

## Quickstart

1. Copy `templates/adapter-plugin/` to your private repository and rename `custom_study_adapter`.
2. Update `[project.entry-points."dicom2bids.heuristics"]` in `pyproject.toml` with your dataset slug.
3. Install the plugin editable in your private Pixi environment alongside pinned `bids-flowline` packages (`flowline-datasets` and `dicom2bids`).
4. Reference the registered dataset slug in `params/datasets/<id>.yaml` (`adapter: <slug>`) and verify resolution:

```bash
pixi run -e dicom2bids python -m flowline.datasets.stage check-config --check-adapter --config params/datasets/<id>.yaml
```
