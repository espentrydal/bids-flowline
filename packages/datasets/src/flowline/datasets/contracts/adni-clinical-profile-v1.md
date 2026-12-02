# ADNI clinical source profile v1

Owner: datasets. Clinical source facts and descriptive summaries are not training
labels, cohort membership, splits or image QC. Clinical release v2 can carry this
payload alongside the original CSVs and DATADIC. Released versions are immutable.

## Files

- `data/clinical/observations.tsv`: every DXSUM source row, including stubs.
- `metadata/clinical-profile.json`: aggregate descriptions and source/method pins.
- `metadata/clinical-profile-description.md`: this definition inside the product.

The executable definition is `adni_clinical_profile_v1.py`, pinned with this
file by `adni-clinical-profile-v1.sha256`. Consumers mirror all three byte for
byte. This additive interface does not change existing release/candidate schemas.

## Clinical observations

Reuse the clinical-visit envelope: `participant_id`, `visit_id`, `selected`,
`reason`, `evidence_json`, `open_unknowns_json`. Use UTF-8 TSV, LF endings, sorted
by participant and visit ID. This is a clinical-table payload, not a v3 candidate
set. `selected` is always `false`: study eligibility was not evaluated.

`visit_id` is `vis-` plus the first 24 SHA-256 hex characters of compact JSON
`[source_sha256, one_based_data_row_index]`. It identifies a source record, not
an independent diagnostic date. Duplicate source records remain separate;
count distinct dates for longitudinal evidence. IDs are content-bound and can
change in a new snapshot.

Each evidence field has `value` and `source`. The latter contains
`kind: clinical_table`, a release-relative `source_ref`, `source_sha256` and
`locator` equal to `visit_id`. Missing values are absent and named in unknowns.
This clinical-table extension adds source fields to the existing visit envelope;
it does not extend the allow-list of the released v3 candidate-set validator.

| Evidence field | Meaning |
| --- | --- |
| `record_index` | One-based data row index in the source CSV. |
| `identity_match_status` | `source_consistent` or `unresolved`; not an image linkage claim. |
| `phase` | Native ADNI phase. |
| `visit_code` | Native VISCODE2; an absent code is unknown, not non-screening. |
| `visit_date` | EXAMDATE as ISO date, accepting source ISO or month/day/year. |
| `diagnosis` | Native clinical stage: 1 CN, 2 MCI, 3 dementia. Not a study class. |
| `diagnosis_source` | DIAGNOSIS, or a documented within-row compatibility field. |
| `etiology` | Dementia source support: `ad`, `other`, or `conflicting`. Absence is unresolved. |

Valid PTIDs map to `sub-ADNI` plus PTID without underscores. RID/PTID mapping
must be one-to-one. Unresolved rows get an opaque `unresolved-<visit_id>` marker,
not an invented participant identity. Consumers exclude unresolved identities.

DIAGNOSIS wins when nonblank. Only blanks use ADNI1 DXCURREN or GO/2 DXCHANGE
(1/7/9 CN, 2/4/8 MCI, 3/5/6 dementia). Only ADNI1/GO/2/3/4 are normalized.
ADNI1 dementia uses DXAD=1 or DXOTHDEM=1; both means conflict, neither unknown.
GO/2/3/4 use DXDDUE=1 for AD or 2 for other. Integral numeric codes accept an
optional decimal representation. No cross-visit, amyloid or future inference
occurs. Original values remain in the supplied CSV and DATADIC.

## Descriptive summary

`clinical-profile.json` records schema/type, source and observations SHA-256,
method hashes, row counts, unknown reasons and `cohort_eligibility_evaluated:
false`. `clinical_record_coverage` describes all identified participants before
trajectory/conflict exclusions. It includes zero/one-date counts, distinct-date
and follow-up distributions, measured with and without screening. It counts only
known stages with valid dates; source stubs remain in observations.
`observed_consistent_groups` reports all-dated CN-only and AD-supported-
only histories, not study-eligible stable classes. Screening stays in consistency
checks. Follow-up is measured both across all dates and known non-screening dates.
At least two distinct dates are required for duration-comparison counts.

`conversions` describes first/last observed MCI to first later source-supported
AD, excluding prior dementia. Separate nested summaries flag later reversions,
intervening dementia without AD support and later unsupported dementia.
Clinical visit intervals do not establish exact onset or scan-to-event time.

Same-date conflicting stages or known etiologies exclude the participant from
these summaries. Missing/unmapped stages and dates remain in observations;
summary exclusions do not authorize discarding the source evidence.

Distributions use `n`, `min`, `p10`, `p25`, `median`, `p75`, `p90`, `max`, with
linear quantiles. Empty distributions contain `n: 0`. Cutoff comparisons use
365.25/12 days per month. Comparisons are descriptions, never cohort defaults.
Training computes actual membership from observations under its own explicit
policy and retains its effective configuration and exclusions.
