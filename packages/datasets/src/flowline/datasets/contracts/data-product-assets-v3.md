# Data-product asset index v3

Use [asset index v2](data-product-assets-v2.md) for image and clinical releases.
A v3 `candidate-set` contains metadata tables, not images. Its `metadata/assets.tsv`
uses the v2 columns and lists only `table` assets under `data/metadata/`.
`asset_count` counts metadata tables. Candidate sets omit `subject_count` and `session_count`.
The `candidate_*` and `selected_*` counts describe participants, sessions, acquisitions and visits.
Clinical sets use participant and visit counts. Set their session and acquisition counts to zero.
Clinical candidate sets carry `data/metadata/visits.tsv`. Preprocessing and cohort sets carry `data/metadata/downstream-candidates.tsv`. Each set names one dataset and exactly one table asset.
Image sets use participant, session and acquisition counts. Set their visit counts to zero.
A candidate set does not prove that an image exists or passes image QC.
`candidate_*` and `selected_*` counts are upper bounds only for the fixed policy and fallback universe recorded by the set.
Do not treat per-split estimates as upper bounds.
Set `derived_after_conversion` to `true` for retrospective sets built from an existing release.
Retrospective sets do not claim prospective selection or include reconciliation.
List only checks still unknown in `open_unknowns`. Do not mark known conversion or image QC unknown.
A downstream candidate set pins its upstream candidate set by full Git revision and DVC hash.
Use the separate [candidate selector](data-product-candidate-selector-v1.schema.json) for metadata imports.
Image, compute and manifest selectors must reject candidate sets.

## Acquisition candidate rows

An acquisition candidate set has one `data/metadata/candidates.tsv` table asset and may add one `data/metadata/planning-evidence-v1.tsv` table asset.
The release must name exactly one `dataset_ids` value. Write one row for each source acquisition.
Use UTF-8 TSV, empty strings for missing values, and sort rows by `acquisition_id`.

| Column | Meaning |
| --- | --- |
| `acquisition_id` | `acq-` plus 24 lowercase hex characters of SHA-256 of compact UTF-8 JSON. For `series/<UID>` or `provider-image/<id>`, hash `[dataset_id, participant_id, session_id, series_ref]`. For `archive` or `member-sha256/<digest>`, hash `[dataset_id, source_ref, source_sha256, series_ref]`. |
| `participant_id` | Stable participant identifier, not a participant attribute. |
| `session_id` | Stable session identifier. |
| `acquisition_type` | Source acquisition type, such as `t1` or `dwi`. |
| `role` | Intended role; use a separate role for reverse-b0 fieldmaps. |
| `source_ref` | Normalised relative source path, never an absolute local path. |
| `source_sha256` | Lowercase SHA-256 of the source archive bytes, read once and cached by source identity. |
| `series_ref` | `archive` for a verified single-series archive, `series/<DICOM SeriesInstanceUID>`, `provider-image/<provider image ID>` for a provider-indexed image such as an ADNI `ImageUID`, or `member-sha256/<SHA-256 of a member path>` for an indexed acquisition within a multi-series archive. |
| `selected` | Literal `true` or `false` under this candidate set's fixed policy. |
| `selection_rank` | Positive integer for a ranked candidate, or empty. |
| `reason` | Non-empty reason for the selection outcome. |
| `header_fields_json` | JSON object of allow-listed header fields. Each has `value` and `source: {"kind":"dicom_header","locator":"<series_ref>"}`. Use `{}` when none apply. |
| `open_unknowns_json` | JSON array of outstanding checks for the row; use `[]` when known. |

A provider SeriesInstanceUID, or a provider image ID such as the ADNI `ImageUID` (`provider-image/<id>`), scoped by dataset, participant and session survives archive renames and added series. Reject a duplicate key, including one seen in another archive. An `archive` or member-path digest is content-bound and does not promise stability across repacks or renames. When provider identity is absent, do not invent a stable key. IDs are never cache keys: verify source SHA-256, consumed members and method before reuse. The identity does not include mutable QC, a selection rank or a release ID.
Use the same archive SHA for each acquisition within a multi-series ZIP; do not hash the ZIP per row.
Use `archive` only when an index verifies the archive holds one acquisition.
Publish only `Modality`, `SeriesDescription`, `ProtocolName`, `ImageType`, `SeriesNumber`, `InPlanePhaseEncodingDirection`, `NumberOfFrames` and `MagneticFieldStrength`.
`MagneticFieldStrength` must be a finite positive number in tesla, not text or a boolean.
Do not publish patient identifiers or full raw paths in header provenance.
Do not infer an image file from a selected row. Counts are derived from these rows, not placeholders.
The [candidate row validator](../data_products/candidate_rows.py) checks IDs, paths, field provenance and row order.

## Planning evidence v1

Optional `data/metadata/planning-evidence-v1.tsv` contains columns `acquisition_id`, `field`, `value_json`, `unit`, `source_json`, in that order. Sort rows by acquisition ID and field. Each pair occurs once and must refer to a candidate acquisition. An absent field is unknown, not false or passed. `source_json` has exactly `kind` (`source_header`, `source_index` or `provider_qc`), `locator` (the row's `series_ref`) and `source_sha256` (the row's source archive SHA-256). A source index must verify its own extraction and coordinate mapping; the table validator cannot prove those computations.

| Field | JSON value | Unit | Constraint |
| --- | --- | --- | --- |
| `phase_encoding_direction` | string | `axis` | `i`, `i-`, `j`, `j-`, `k` or `k-`; requires `phase_encoding_coordinates: NIfTI` and verified `source_index` provenance. Raw DICOM ROW/COL does not justify this value. |
| `phase_encoding_coordinates` | string | `coordinate_system` | `NIfTI`, with `source_index` provenance. |
| `volume_bvalues` | non-empty array of finite non-negative numbers | `s/mm2` | Per-volume, not a guessed shell count. |
| `bvec_available`, `gradient_valid` | boolean | `boolean` | `gradient_valid` needs verified `source_index` provenance. False is observed failure; absence is pending. |
| `total_readout_time` | finite non-negative number | `s` | Do not derive from incomplete protocol fields. |
| `fieldmap_target_acquisition_id` | string | `acquisition_id` | Target must occur in the same participant and session; needs verified `source_index` provenance. |
| `pet_tracer` | non-empty string | `name` | Named source evidence only. |
| `pet_frame_start`, `pet_frame_duration` | non-empty arrays of finite non-negative numbers | `s` | Arrays must have equal lengths if both occur. |
| `pet_window_start`, `pet_window_end` | finite non-negative number | `s` | Start must precede end if both occur. |
| `t1_eligible` | boolean | `boolean` | Only where an existing source policy provides evidence. |

No arbitrary DICOM dictionary or diagnosis belongs in this table. Do not publish an inferred field when the source does not justify it. Keep full header caches local. This metadata does not prove image QC or derivative availability.

## Clinical and downstream candidate rows

Write a sorted, non-empty UTF-8 TSV with one row per visit or acquisition. Each table uses `selected` (`true` or `false`), a non-empty `reason`, `evidence_json` and `open_unknowns_json`. The latter is a JSON array of unique non-empty pending checks. Do not report a pending check as passed.

Clinical `visits.tsv` columns, in order: `participant_id`, `visit_id`, `selected`, `reason`, `evidence_json`, `open_unknowns_json`. The first two columns identify a visit. Clinical counts measure distinct participants and visit rows; session and acquisition counts are zero. Clinical evidence is an object of named fields. Each field has `value` and `source` with exactly `kind: clinical_table`, relative `source_ref`, lowercase `source_sha256` and `locator` equal to the visit ID. The clinical allow-list is `visit_date`, `imaging_date` (ISO calendar dates), `diagnosis`, `etiology`, `identity_match_status`, `site`, `provider_qc_rating`, `provider_scan_type`. Keep diagnosis and other clinical attributes in this restricted clinical table, never in preprocessing rows. Preserve all ordered preceding visits when carry-forward policy requires them. Absence of an image-time match or reviewed identity remains an explicit row unknown; never infer the label. Clinical candidate publication defaults to local-only; public syncing requires a separately reviewed governance contract.

Preprocessing and cohort `downstream-candidates.tsv` columns, in order: `participant_id`, `session_id`, `acquisition_id`, `selected`, `reason`, `evidence_json`, `open_unknowns_json`. Each row identifies one upstream acquisition. The evidence object must not be empty. Each field has a scalar `value` and `source` with exactly `kind: upstream_candidate`, `producer_repository`, `release_id`, `git_rev`, `dvc_hash`, and `locator` equal to the acquisition ID. The four pin fields must match a declared upstream candidate set. Allow only `upstream_acquisition_id` (equal to the row identity) and `expected_derivative`. A cohort set pins both image and clinical candidate sets when labels are required; it does not copy clinical attributes into preprocessing rows. Do not infer phase polarity, shells, QC, derivative availability, image-time labels or split assignment from missing evidence. Counts derive from table rows, never from estimates. A chained release inherits the most restrictive declared upstream `data_class` and cannot enable pushing a local-only source.

## Archive members

A v3 image release with archives contains `metadata/archive-members.tsv`.
The UTF-8 TSV has exactly these columns, in order:

| Column | Meaning |
| --- | --- |
| `archive_path` | Normalised release-relative path of an inventoried archive. |
| `member_path` | Normalised path of one regular file inside that archive. |
| `size_bytes` | Size of the uncompressed file in bytes. |
| `sha256` | Lowercase SHA-256 of the uncompressed file bytes. |

Write one row for each regular archive member. Sort by `archive_path`, then `member_path`.
Do not include directory entries, links or special files. Inventory the table with the `metadata` role.
The table is separate from `metadata/assets.tsv`. Do not place a hash in an asset-index column.
