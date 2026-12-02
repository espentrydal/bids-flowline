# Data-Product QC Table v3

v3 is the one QC record for every product across datasets BIDS
releases, preprocessing derivative releases, and the QC view training applies.
It keeps every v1 rule ([`data-product-qc-table-v1.md`](data-product-qc-table-v1.md))
and adds four things: a required `flags` column backed by the shared
[`qc-flags.tsv`](qc-flags.tsv) registry, registered grade sources with fixed
scales in [`qc-grade-sources.tsv`](qc-grade-sources.tsv), a fourth exclusion
stage `processing` for derivative producers, and optional `upstream_*`
columns that carry the input product's verdict through unchanged.
[`qc-overview.md`](qc-overview.md) explains how the pieces fit together.

`metadata/qc/<product>-scans.tsv` is a UTF-8 tab-separated file with one row
per **acquisition decision**: every acquisition the producer considered for
this release, whether or not it reached the release. For datasets the
considered set is the raw-delivery inventory; for a derivative producer it is
every acquisition in the pinned input release.

## Required columns

| Column | Meaning |
| --- | --- |
| `record_id` | `{source_dataset}/{subject_id}/{session_id}/{discriminator}`; unique per row |
| `source_dataset` | Dataset identifier declared by `release.json:dataset_ids` |
| `site` | Normalized acquisition site; empty when single-site or unknown |
| `subject_id` | Pseudonymous subject identifier, as in the released tree |
| `session_id` | Pseudonymous session identifier, or empty for subject-level decisions |
| `modality` | `t1`, `pet`, `dwi`, or an explicitly supported modality value |
| `sequence` | Acquisition/series identifier as the producer resolved it |
| `membership` | Which sides of the producer's accounting hold this acquisition |
| `status` | `included` or `excluded` |
| `exclusion_stage` | Excluded rows only: `membership`, `selection`, `structural_qc` or `processing` |
| `reason` | Human-readable justification; required on excluded rows |
| `release_asset_path` | Path under `data/` the acquisition became; empty when excluded |
| `qc_grade` | This producer's graded verdict; empty when it grades nothing |
| `qc_grade_source` | Where `qc_grade` came from; empty exactly when `qc_grade` is empty |
| `flags` | `;`-separated, sorted, unique codes from `qc-flags.tsv`; empty when none |

## Optional columns

Reserved names, as in v1: `phase_encoding_direction`, `phase_encoding_status`,
`sdc_path`, `scanner_model`, `device_serial_number`, `software_version`,
`conversion_software_version`, `acquisition_time_of_day`.

New in v3, for derivative producers:

| Column | Meaning |
| --- | --- |
| `upstream_record_id` | `record_id` of the input row this row derives from; `;`-separated when it combines several |
| `upstream_qc_grade` | That row's `qc_grade`, copied unchanged |
| `upstream_qc_grade_source` | That row's `qc_grade_source`, copied unchanged |

`upstream_qc_grade` and `upstream_qc_grade_source` are set together or not at
all.

For a consumer (training) recording what it did with a product's rows:

| Column | Meaning |
| --- | --- |
| `consumer_decision` | `kept` or `dropped` on an included row; empty on an excluded row |
| `consumer_reason` | Required when `dropped`: the declared parameter that dropped it |

A consumer table is the producer's rows copied unchanged plus these two
columns, so `status` still shows the producer's decision.

## Rules

All v1 rules hold. In addition:

**Status is the only decision.** `status=excluded` means the acquisition is not
in the release, for a reason that belongs to one of the four stages. Grades and
flags never change `status`; a producer must not exclude a row because of its
grade or a flag. Which grades and flags to drop is the consumer's modelling
decision and must be declared in the consumer's parameters.

**`processing` is for derivative producers.** It means the producer's own
processing could not run or produced no usable output for this acquisition
(for example registration failed outright). A completed output with a poor
metric is `included` with a flag or grade, not excluded.

**Flags travel.** A flag records a known limitation of an acquisition that a
consumer may want to stratify or exclude on. A derivative row carries every
flag of its upstream row plus its own; flags are never dropped downstream. A
flag code must exist in `qc-flags.tsv` and its `modalities` must include the
row's `modality` (or be `any`). Excluded rows may carry flags.

**Grades are registered.** Every `qc_grade_source` and
`upstream_qc_grade_source` must exist in `qc-grade-sources.tsv`, its
`modalities` must include the row's `modality` (or be `any`), and the grade
must be on the source's `scale`: a `;`-separated list best first, a numeric
range `num:BEST..WORST`, or `*` when the vocabulary is not fixed yet and the
value is copied verbatim.

**Grades do not travel in `qc_grade`.** `qc_grade` is always the current
producer's own verdict. The input product's verdict travels in
`upstream_qc_grade`, so a consumer can always tell which producer graded what.

## Prohibited content

As v1: no participant names, raw patient identifiers, sex, gender, age, date of
birth, or dates of any kind. `validate_qc_table.py` rejects column names that
indicate them.

## Validation

`flowline.datasets.data_products.validate_qc_table` validates v1 and v3 tables (v3 is
recognised by its `flags` column) and is pinned by `data-product-qc-v3.sha256`.
`flowline.datasets.data_products.qc_report` summarises one or more tables for review.
