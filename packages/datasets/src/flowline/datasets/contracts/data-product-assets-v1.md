# Data-Product Asset Index v1

`metadata/assets.tsv` is a UTF-8 tab-separated file with one row per
materialized product asset and exactly these required columns:

| Column | Meaning |
| --- | --- |
| `path` | Release-relative regular file under `data/` |
| `asset_kind` | `image`, `subject_archive`, `tensor`, or `table` |
| `subject_id` | Stable subject identifier; non-empty in v1 |
| `session_id` | Stable session identifier, or empty for subject-level archives/assets |
| `source_dataset` | Dataset identifier declared by `release.json:dataset_ids` |
| `modality` | `t1`, `pet`, `dwi`, or an explicitly supported modality value |
| `representation` | Must equal `release.json:representation` |

Paths are unique, normalized POSIX paths. Absolute paths, `.`/`..` components,
backslashes, and paths outside `data/` are invalid. Every asset-index path must
also occur in `inventory.json` with role `data` and a matching size and SHA-256.

`subject_count`, `session_count`, and `asset_count` in `release.json` are
derived from this file. For compressed BIDS products a row may describe a
`subject_archive` with an empty session. A consumer must explicitly materialize
and index the archive before using individual images; it must not relabel the
archive itself as an image.
