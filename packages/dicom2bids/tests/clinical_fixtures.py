"""Explicit manifests for synthetic test directories only."""
import json

from adni_dicom2bids.metadata.csv_loader import CSVLoader


def explicit_loader(root, *args, **kwargs):
    for directory in (root, kwargs.get("external_clinical_dir")):
        if directory is not None and directory.exists():
            files = sorted(directory.glob("*.csv"))
            (directory / "sources.json").write_text(json.dumps({
                "schema_version": 1,
                "inputs": {"table_" + str(index): path.name for index, path in enumerate(files)},
            }))
    return CSVLoader(root, *args, **kwargs)
