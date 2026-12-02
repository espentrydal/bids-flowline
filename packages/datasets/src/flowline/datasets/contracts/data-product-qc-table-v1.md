# Data-Product QC Table v1

`metadata/qc/<product>-scans.tsv` is a UTF-8 tab-separated file with one row per
**source acquisition decision** — every acquisition the producer considered for
this release, whether or not it reached the release. The considered set is
established **before selection**: the raw-delivery inventory (every source
series/acquisition identified before Stage B filtering) is the minimum floor.
A row that merely survived selection is not sufficient evidence that the
producer considered the rest of the delivery.

When a release has acquisition-level Stage B or C decisions, it carries this
table as QC evidence: its path is listed in `release.json:qc_policy.evidence`
and inventoried with role `qc`. It answers "what did the producer decide about
each acquisition, and on what grounds", uniformly across cohorts, so a
consumer does not have to learn one cohort's inventory format to stratify or
exclude. A release with only report-level structural evidence may have no QC
table.

## Required columns

| Column | Meaning |
| --- | --- |
| `record_id` | Unique per row. Derived, never independently assigned — see below |
| `source_dataset` | Dataset identifier declared by `release.json:dataset_ids` |
| `site` | Normalized acquisition site. Empty when the cohort is single-site or the site is unknown |
| `subject_id` | Pseudonymous subject identifier, as used in the released BIDS tree |
| `session_id` | Pseudonymous session identifier, or empty for subject-level decisions |
| `modality` | `t1`, `pet`, `dwi`, or an explicitly supported modality value |
| `sequence` | Acquisition/series identifier as the producer resolved it |
| `membership` | Which sides of the producer's accounting hold this acquisition (e.g. `both`, `raw_only`, `converted_only`) |
| `status` | `included` or `excluded` |
| `exclusion_stage` | For an excluded row, exactly one canonical stage: `membership`, `selection`, or `structural_qc`; empty for an included row |
| `reason` | Human-readable justification |
| `release_asset_path` | Release-relative path under `data/` this acquisition became, or empty when excluded |
| `qc_grade` | Graded verdict, cohort-defined vocabulary. Empty when the cohort grades nothing |
| `qc_grade_source` | Provenance of `qc_grade`, e.g. `hcp_session_report`. Empty exactly when `qc_grade` is empty |

## Optional columns

Producers may add columns; consumers must tolerate their absence. These names are
reserved for their stated meanings so that cohorts do not diverge on spelling:

`phase_encoding_direction`, `phase_encoding_status`, `sdc_path`,
`scanner_model`, `device_serial_number`, `software_version`,
`conversion_software_version`, `acquisition_time_of_day`.

Scanner identity is deliberately **not** one column. A cohort may vary by scanner
model, by individual scanner, by console software generation, and by the
conversion software version applied to it; these are separate nuisance factors
and collapsing them into one string destroys the distinction.

## Rules

**Excluded rows remain.** An acquisition the producer rejected is a row with
`status=excluded`, not an absent row. Absence from this table means the producer
never considered the acquisition at all. The canonical `exclusion_stage`
values are exactly `membership`, `selection`, and `structural_qc`; cohort-
specific detail belongs in `reason`.

**Status governs three fields.** When `status=excluded`, `exclusion_stage` is
one canonical value, `reason` is non-empty, and `release_asset_path` is empty.
When `status=included`, `exclusion_stage` is empty and `release_asset_path` is
non-empty and names a path under `data/`. An included row must never use an
exclusion stage such as `included`.

**Grading is additive, not a substitute for status.** `qc_grade` describes an
acquisition's quality; `status` describes whether it is in the release. An
`included` row may carry any grade — a poor-quality scan that nonetheless ships
is `status=included, qc_grade=poor`. Whether to drop it is the consumer's
modelling decision, not the producer's. A producer must never encode a grade by
excluding the row instead.

**`record_id` is derived.** Compose it as
`{source_dataset}/{subject_id}/{session_id}/{discriminator}`, where the
discriminator distinguishes acquisitions within one session — BIDS entities where
the cohort has them (a session holding `dir98`/`dir99` × `AP`/`PA` diffusion runs
needs them), otherwise `sequence`. Uniqueness is a hard requirement; a duplicate
`record_id` means the discriminator is too coarse for that cohort.

**Modality-specific fields may be empty.** A `t1` row is not expected to carry
`phase_encoding_direction`.

## Prohibited content

This table travels with imaging and is read by consumers who have no clinical
data-use agreement. It carries no direct identifiers and no participant
attributes:

- no participant name, and no raw patient identifier from a DICOM header
- no sex, gender, age, or date of birth
- no dates of any kind, including acquisition, study, and series dates

Participant attributes belong in a separate file under `metadata/clinical/` with
role `clinical`, governed by the release's `data_class`.

Time-of-day without a date is permitted, in `acquisition_time_of_day`. It is
still acquisition-adjacent identifying information in a small cohort, so a
producer includes it deliberately or not at all.

`scripts/data_products/validate_qc_table.py` rejects column names that indicate
prohibited content. That check is a backstop against a mis-wired projection, not
a license to treat unrejected columns as cleared — the producer remains
responsible for what it emits.

## Relationship to `qc_policy`

`release.json:qc_policy` has one `policy_id` and one `decision`, but a release
may have been through several QC passes — structural validation of the BIDS tree,
and content exclusion of individual acquisitions, are distinct axes. The scalar
`policy_id` names the release's QC regime as a whole; `evidence` lists every
supporting file; and *which* pass settled *which* acquisition is recorded per row
here, in `exclusion_stage`. Consumers needing that distinction read this table
rather than `release.json`.

`decision=applied` is valid for release-level structural **report-only**
evidence even when no acquisition-level decision occurred; a QC table is not
required solely for that report. If Stage B or C made acquisition-level
decisions, the release must carry a QC table containing the pre-selection
considered set and those decisions. `decision=not_applicable` means no Stage
B/C pass ran. Applying this policy to an existing product is release-versioned:
immutable `*-r1` control-plane files and outputs must not be mutated; use a new
release ID (normally r2).
