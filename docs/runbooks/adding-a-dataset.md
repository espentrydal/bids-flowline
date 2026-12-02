# Adding a Dataset

Use the static Option 1 template and `new-dataset` scaffolder to onboard a new imaging dataset.

## 1. Scaffold the Dataset Files

Run the scaffolder from the repository root.

For a pushable open dataset (`public_sync`):

```bash
pixi run new-dataset --id my-study --modalities T1w,DWI --data-class public_sync --remote minio-my-study --with-adapter
```

For a local-only restricted dataset (`local_only`, `push: false`, no remote):

```bash
pixi run new-dataset --id my-restricted-study --modalities T1w --data-class local_only --with-adapter
```

Add `--with-clinical` to also create a companion clinical release pipeline. Use `--dry-run` to preview files before writing.

## 2. Generated Layout

1. `params/datasets/<id>.yaml`: Single declarative dataset descriptor (adapter target, raw root, modalities, data class, streaming limits, and `adapter_options`).
2. `pipelines/dicom2bids-<id>/dvc.yaml`: Three static streaming stages (`stream-<id>`, `validate-archived-<id>`, `inventory-<id>`).
3. `pipelines/publish-<id>-r1/dvc.yaml`: Three static release stages (`prepare-<id>-r1`, `preflight-<id>-r1`, `publish-<id>-r1`) using non-Git generated manifests under `output/release-inputs/`.
4. Optional `packages/dicom2bids/src/dicom2bids/heuristics/<id_snake>.py` and `tests/test_dataset_<id_snake>.py`.

## 3. Implement the Adapter and Synthetic Test

1. Implement `list_subjects(opts)` and `run(opts)` in the heuristic module (or register an external package via the `dicom2bids.heuristics` entry-point group).
2. Read dataset-specific settings from `opts.dataset_config` instead of adding global CLI flags.
3. Validate the descriptor (add `--check-adapter` in the `dicom2bids` environment to verify adapter resolution):

```bash
pixi run -e dicom2bids python -m flowline.datasets.stage check-config --check-adapter --config params/datasets/<id>.yaml
```

4. Run the full lint and test suite (using synthetic fixtures only):

```bash
pixi run test
```

## 4. Run Conversion and Immutable Release

1. Run conversion with low CPU priority:

```bash
nice -n 19 pixi run dvc repro pipelines/dicom2bids-<id>/dvc.yaml
```

2. Update `--method-git-rev` in `pipelines/publish-<id>-r1/dvc.yaml` to the full 40-character Git SHA of the committed conversion code.
3. Publish through `repro-safe`:

```bash
pixi run repro-safe pipelines/publish-<id>-r1/dvc.yaml
```

4. After verification, set `frozen: true` on `prepare-<id>-r1` and `publish-<id>-r1` so the accepted release remains immutable.

## 5. Resumable Compute Recovery and Safe Pruning

1. **Adopt existing archives after recreating `workdir/`:** If `workdir/dicom2bids/<id>/unit-fingerprints` was cleaned or on a fresh checkout after pulling valid archives, stamp missing or unreadable sidecars before rerunning `stream`:

```bash
pixi run -e dicom2bids python -m flowline.datasets.stage adopt --config params/datasets/<id>.yaml --reason "recover unit-fingerprints after fresh clone" --dry-run
pixi run -e dicom2bids python -m flowline.datasets.stage adopt --config params/datasets/<id>.yaml --reason "recover unit-fingerprints after fresh clone"
```

`adopt` verifies `zstd -t` integrity across every candidate archive, refuses to overwrite existing sidecars whose recorded `archive_sha256` disagrees with disk, and prints aggregate counts only (zero subject identifiers).

2. **Safe pruning during `stream`:**
   - Subset runs with `--subjects-tsv` never prune unselected archives.
   - Full runs refuse to delete more than `20` archives, or more than half of `>= 4` existing archives, unless `--allow-large-prune` is passed explicitly after confirming the subject selection.
