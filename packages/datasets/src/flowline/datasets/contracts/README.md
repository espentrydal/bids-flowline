# Cross-Repository Data-Product Contract

These immutable, versioned schemas define the boundary across datasets,
preprocessing, and training packages and study repositories:

- `datasets` publishes `bids` products and, with contract v2, `clinical` products;
- `preprocessing` imports BIDS products and publishes `derivative` products;
- `training` imports image and clinical products and owns ML cohorts, labels, splits,
  manifests, and models.

Each repository carries an identical copy of every contract version it
supports. Never edit a released schema in place. Add a new version and make
consumer support explicit.

Version 1 consists of the release JSON schema, inventory JSON schema, selector
JSON schema, [`data-product-assets-v1.md`](data-product-assets-v1.md), and
[`data-product-qc-table-v1.md`](data-product-qc-table-v1.md).

Version 2 adds [`data-product-release-v2.schema.json`](data-product-release-v2.schema.json),
[`data-product-selector-v2.schema.json`](data-product-selector-v2.schema.json), and
[`data-product-assets-v2.md`](data-product-assets-v2.md). It supports independent
clinical-table releases without binding them to an image release. The inventory
schema remains v1. The new schema/document set is pinned by
`data-product-clinical-v2.sha256`.

The additive [ADNI clinical source profile v1](adni-clinical-profile-v1.md)
ships descriptive aggregates and normalized source observations inside a clinical
v2 product. Its definition and executable are pinned by
`adni-clinical-profile-v1.sha256`. It does not select a training cohort or alter
released v2/v3 schemas. Training supports this interface; preprocessing does not
need the clinical payload.

The additive [ADNI acquisition-date facts v1](adni-acquisition-dates-v1.md)
binds image candidates to neutral scan-date evidence inside clinical products.
Its definition and executable are pinned by `adni-acquisition-dates-v1.sha256`.
Training supports this interface. It does not modify image candidate schemas or
set cohort, diagnostic, phase-selection or QC policy.

Version 3 defines [candidate sets and archive members](data-product-assets-v3.md).
The [v3 release schema](data-product-release-v3.schema.json) and
[candidate selector schema](data-product-candidate-selector-v1.schema.json)
are pinned by `data-product-candidates-v3.sha256`.
The v3 executable source set is pinned by `data-product-validator-v3.sha256`.
The v1 and v2 schema files and pin files remain unchanged.

The executable v3 contract consists of the eight modules listed in
`data-product-validator-v3.sha256`, anchored by `build_release.py`,
`validate_release.py`, and `validate_selector.py`. The current implementation
accepts v1, v2 and v3; repository tests require the complete eight-file v3 set
and fail on drift or omission.
The v1 and v2 validator pins remain historical implementation pins.
Consumers adopt the owner-published v3 files and digest pins byte for byte;
do not update a consumer's validator while one of its dependent stages is running.

The QC-table contract defines producer-side TSV evidence. Its TSV validator is
producer-side and intentionally outside the byte-identical eight-file v3
validator digest; it is not part of the shared release-validator source set.

QC-table v3 ([`data-product-qc-table-v3.md`](data-product-qc-table-v3.md)) is the
one QC record for every product across packages and study repositories: v1 plus registered flags
([`qc-flags.tsv`](qc-flags.tsv)) and grade sources
([`qc-grade-sources.tsv`](qc-grade-sources.tsv)), a `processing` stage for
derivatives, and upstream and consumer columns. Its validator, report tool,
registries, and [`qc-overview.md`](qc-overview.md) are pinned by
`data-product-qc-v3.sha256`. Start with [`qc-overview.md`](qc-overview.md).

`data-product-acquisition-audit-v1.schema.json` defines the producer-side PET
acquisition audit shipped as release evidence. Like the QC table, its validator
is outside the eight-file v3 validator digest.

Every release directory contains `release.json`, `inventory.json`,
`metadata/assets.tsv`, and the declared files under `data/`. Each asset declares
whether it is an image, subject archive, tensor, or table. Paths are relative to
the release root and cannot escape it. The release is immutable once its DVC
hash and producer Git revision have been bound and tagged.

Consumers pin candidate sets with the separate candidate selector. Image selectors reject them.
Consumers pin image releases with selector v1 or v2, and clinical releases
with `data-product-selector-v2.schema.json`. Selectors
must contain a full producer Git SHA and expected DVC hash; branches and mutable
aliases are not valid pins.

Use `python -m flowline.datasets.data_products.validate_release` to validate a materialized
release and `python -m flowline.datasets.data_products.validate_selector` to validate a pin and,
optionally, its materialized release. Full release validation hashes every
inventoried file; `--no-content-hash` is only a faster read-only availability
check.

The release builder copies payloads by default and always rejects source
symlinks. Producers may request `--materialization promote` only for a dedicated,
release-shaped staging tree on the same filesystem as the final output. Promotion
requires each staged file to have a filesystem link count of one, rejects nested
mounts, validates the complete inventoried tree, and atomically renames it into
place. It consumes the staging
path without creating hardlinks or copying payload bytes.
