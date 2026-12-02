# ADNI clinical acquisition-date facts v1

Use these neutral source facts to bind acquisition identities to provider scan dates.
They belong under `data/clinical/`, never in image candidate tables.
Datasets owns this interface. Training supports its byte-identical executable mirror.
Existing clinical-profile v1 and release v2/v3 contracts remain unchanged.

## Payload

- `data/clinical/acquisition-dates-v1.tsv`: one row per source candidate, including producer-excluded candidates.
- `metadata/acquisition-date-sources-v1.json`: source, method and payload hashes; governance; aggregate status counts.
- `metadata/acquisition-date-description-v1.md`: this definition inside a clinical package.

The TSV uses UTF-8, LF line endings and these exact columns:

| Column | Meaning |
| --- | --- |
| `source_dataset` | `adni-mri` or `adni-fdg-pet` |
| `acquisition_id` | Exact candidate acquisition identity |
| `participant_id` | Source-bound ADNI BIDS participant identity |
| `session_id` | Exact candidate session identity; never interpreted as a date |
| `modality` | Candidate type: `t1`, `dwi` or `pet` |
| `source_ref` | Exact candidate archive reference |
| `source_sha256` | Exact candidate archive SHA-256; the exporter does not rehash archives |
| `series_ref` | Exact native `provider-image/<positive integer>` reference |
| `imaging_date` | Provider acquisition date in ISO calendar form; empty unless supported |
| `status` | `supported`, `missing`, `conflicting`, `identity_unresolved` or `invalid` |
| `evidence_json` | Source/locator objects referring to `mri_index` or `pet_accounting` |

The source/identity fields must match the candidate row exactly.
The dataset/acquisition pair is unique. Evidence locators identify metadata records,
not clinical visits. Duplicate consistent metadata records do not create duplicate facts.
Conflicting dates or identity/modality discrepancies never receive a supported date.

## Source binding

MRI evidence comes from the retained native index's subject, image ID, archive,
modality and scan-date fields. Upper/lowercase aliases must agree.
PET evidence comes from retained tracer accounting. Its `Raw Member` directory
encodes the provider subject and timestamp. Any directory-encoded image ID must
agree with accounting. Some deliveries encode image IDs only in DICOM filenames,
which accounting does not retain. In those cases its stored `Image ID` is authoritative.
Parsing uses the producer's existing IDA path parser.
No archive is opened; no DICOM header or pixel payload is read.

The summary declares `schema_version: 1`,
`artifact_type: adni-clinical-acquisition-dates` and
`cohort_eligibility_evaluated: false`. It pins the table SHA-256,
metadata-index SHA-256 values, method files and both candidate manifests.
It records source release IDs, source profiles and governance.
The publisher independently re-derives both payloads from original metadata inputs.
A self-consistent edited intermediate is not enough for publication.

`data_class` must be explicitly `local_only` or `public_sync`;
`push_allowed` must agree. Synchronizable facts cannot use restricted candidate inputs.
`public_sync` means the authorized ADNI project remote, not public-web publication.
Clinical r2 preserves r1 governance and adds the contributing source profiles.
Execution and transfer still require separate owner approval.

## Consumer rules

Validate the exact summary and table hashes before reading facts.
Match the candidate manifest hash and complete candidate identity universe.
A supported date does not prove image availability, method feasibility or QC approval.
Conflicts with independently retained clinical scan-date evidence remain pending.
Clinical exam dates, session names and nearest-visit matches never replace scan dates.
These facts do not select participants, define diagnosis labels or assign splits.
Canonical consumers still need real producer Git/DVC pins and an approved clinical import.
A content-pinned local preview is not that import.
