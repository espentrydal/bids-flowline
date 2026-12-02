# Data-Product Asset Index v2

Asset index v2 is [v1](data-product-assets-v1.md) plus one rule for
cohort-level tables. A release declares it with
`release.json:asset_index_schema_version: 2`, which requires release schema v2.
Everything v1 says about columns, paths, inventory matching and representation
still holds; only the differences are listed here.

| Column | v2 rule |
| --- | --- |
| `subject_id` | Non-empty, except on a `table` row, where empty means the table covers many subjects |
| `session_id` | Empty whenever `subject_id` is empty |
| `modality` | May also be `clinical`, only in a `clinical` release |

A `clinical` release (`product_type: clinical`, `modality: clinical`) contains
only `table` assets, every row has `modality: clinical`, and it pins no
upstream products. Its tables live under `data/clinical/`.

`subject_count` and `session_count` count only rows with a non-empty
`subject_id`, so a clinical release of cohort-level tables has
`subject_count: 0` and `session_count: 0`. Every other v2 release still needs
`subject_count` of at least 1.
