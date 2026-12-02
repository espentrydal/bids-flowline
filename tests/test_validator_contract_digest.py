"""Bundled data-product validators and contracts match their SHA-256 digests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import flowline.datasets as pkg

PKG_DIR = Path(pkg.__file__).absolute().parent


def _verify_manifest(name: str) -> set[str]:
    manifest = PKG_DIR / "contracts" / name
    lines = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for line in lines:
        expected, relative = line.split(maxsplit=1)
        actual = hashlib.sha256((PKG_DIR / relative).read_bytes()).hexdigest()
        assert actual == expected, relative
        seen.add(relative)
    return seen


def test_validator_sources_match_contract_digest() -> None:
    assert _verify_manifest("data-product-validator-v3.sha256") == {
        "data_products/build_release.py",
        "data_products/validate_release.py",
        "data_products/validate_selector.py",
        "data_products/archive_members.py",
        "data_products/validate_candidate_selector.py",
        "data_products/candidate_rows.py",
        "data_products/candidate_payloads.py",
        "data_products/planning_evidence.py",
    }


def test_v3_contract_files_match_digest() -> None:
    assert _verify_manifest("data-product-candidates-v3.sha256") == {
        "contracts/data-product-release-v3.schema.json",
        "contracts/data-product-assets-v3.md",
        "contracts/data-product-candidate-selector-v1.schema.json",
    }


def test_clinical_contract_files_match_digest() -> None:
    assert _verify_manifest("data-product-clinical-v2.sha256") == {
        "contracts/data-product-release-v2.schema.json",
        "contracts/data-product-selector-v2.schema.json",
        "contracts/data-product-assets-v2.md",
    }


def test_qc_v3_contract_files_match_digest() -> None:
    assert _verify_manifest("data-product-qc-v3.sha256") == {
        "contracts/data-product-qc-table-v3.md",
        "contracts/qc-flags.tsv",
        "contracts/qc-grade-sources.tsv",
        "contracts/qc-overview.md",
        "data_products/qc_report.py",
        "data_products/validate_qc_table.py",
    }


def test_adni_clinical_profile_contract_files_match_digest() -> None:
    assert _verify_manifest("adni-clinical-profile-v1.sha256") == {
        "contracts/adni-clinical-profile-v1.md",
        "contracts/adni_clinical_profile_v1.py",
    }


def test_adni_acquisition_dates_contract_files_match_digest() -> None:
    assert _verify_manifest("adni-acquisition-dates-v1.sha256") == {
        "contracts/adni-acquisition-dates-v1.md",
        "contracts/adni_acquisition_dates_v1.py",
    }


def test_all_bundled_sha256_manifests_are_verified() -> None:
    expected = {
        "adni-acquisition-dates-v1.sha256",
        "adni-clinical-profile-v1.sha256",
        "data-product-candidates-v3.sha256",
        "data-product-clinical-v2.sha256",
        "data-product-qc-v3.sha256",
        "data-product-validator-v3.sha256",
    }
    actual = {path.name for path in (PKG_DIR / "contracts").glob("*.sha256")}
    assert actual == expected
    for name in sorted(actual):
        assert _verify_manifest(name)
