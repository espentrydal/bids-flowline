# QC overview

One page for everyone who needs to know why a scan is, or is not, in a result.
The same contract applies across datasets, preprocessing and training packages and study repositories.

## The model

Every product carries one QC table, [`data-product-qc-table-v3.md`](data-product-qc-table-v3.md):
one row per acquisition the producer considered, including the ones it left
out. Each row holds three independent kinds of fact.

| Fact | Column | Who decides | Effect |
|---|---|---|---|
| Decision | `status`, `exclusion_stage`, `reason` | the producer | `excluded` rows are not in the release |
| Grade | `qc_grade`, `qc_grade_source` | the producer, on a registered scale | none; informs the consumer |
| Flags | `flags` | any producer, from a registered list | none; informs the consumer |

Grades and flags never exclude anything. Dropping graded or flagged scans is a
modelling choice, so only training makes it, and only through declared
parameters.

## Where each decision is made

```
raw delivery ──datasets──▶ BIDS release ──preprocessing──▶ derivative release ──training──▶ manifest
               membership                   processing                          consumer_decision
               selection                    + own grade, flags                  (declared QC params)
               structural_qc                + upstream grade, flags copied
```

| Stage | Repo | Typical reasons |
|---|---|---|
| `membership` | datasets | no clinical match, image-only or clinical-only, wrong cohort |
| `selection` | datasets | a better series of the same visit was used (NAC vs AC, repeats) |
| `structural_qc` | datasets | conversion failed, unreadable orientation, invalid BIDS |
| `processing` | preprocessing | the pipeline could not run or produced no output |
| `consumer` | training | dropped by a declared `qc:` parameter in the cohort config |

## Registries

- [`qc-flags.tsv`](qc-flags.tsv): every flag code, the modalities it applies to,
  which repos emit it, when it was added, and what it means.
- [`qc-grade-sources.tsv`](qc-grade-sources.tsv): every grade source, its
  modalities, the producing repo, and its scale (best first).

Both are append-only: a code or source keeps its meaning forever. To change a
meaning, add a new code.

## Auditing

Run from any package or study repository:

```bash
pixi run python -m flowline.datasets.data_products.qc_report <release-dir-or-qc-table>
pixi run python -m flowline.datasets.data_products.qc_report <table> --list --flag uptake_time_unknown
pixi run python -m flowline.datasets.data_products.qc_report <table> --list --stage selection --site site_a
pixi run python -m flowline.datasets.data_products.qc_report <training-qc-table> --list --dropped
```

The summary shows, per site, how many acquisitions were considered, included,
excluded at each stage and kept by the consumer, plus every exclusion reason,
grade and flag with its registered meaning. `--list` turns any of those numbers
into the record IDs behind it. Common questions:

- *Why is scan X not in my model?* `--list` and search for its `record_id`:
  `status`/`exclusion_stage`/`reason` give the producer's answer,
  `consumer_reason` gives training's.
- *What does flag Y mean?* `qc-flags.tsv`, or the flag table in the summary.
- *How much does a site lose, and where?* The per-site summary table.

## Rules for developers

- A producer writes exactly one v3 table per release, validated by
  `flowline.datasets.data_products.validate_qc_table`. Richer metrics files may sit
  next to it as additional evidence.
- Never exclude on a grade or a flag. A completed output with a poor metric is
  `included` with a flag or grade.
- Downstream producers copy upstream flags into `flags` and the upstream grade
  into `upstream_qc_grade*`; nothing is dropped on the way.
- A new flag or grade source is added to the shared registry in `flowline.datasets`
  first, then `data-product-qc-v3.sha256` is updated; tests check the digest.
- Changing a released product's QC means a new release ID, never an edit.
