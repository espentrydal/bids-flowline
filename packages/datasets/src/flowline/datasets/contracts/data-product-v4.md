# Data-Product Release Contract v4

Contract v4 extends v3 without altering frozen v1, v2, or v3 schemas or digest pins.

## Changes from v3

1. **Data-driven modality registry (`modalities.tsv`):**
   `release.json` `modality` and `metadata/assets.tsv` `modality` are validated
   against `contracts/modalities.tsv` instead of a closed 5-value enum. Initial
   registered modalities: `t1`, `dwi`, `pet`, `asl`, `fmri`, `flair`, `fmap`,
   `multimodal`, and `clinical`.
2. **BIDS perfusion, functional, and fieldmap support:**
   Stage inventory scanning supports `perf/` (`*_asl`, `*_m0scan`), `func/`
   (`*_bold`), `fmap/`, and `anat/*_FLAIR`.
3. **Modality-specific DICOM preview tag registry:**
   `flowline.datasets.data_products.modalities.MODALITY_DICOM_TAGS` declares
   required preview tags per modality, including ASL (`LabelingDuration`,
   `PostLabelingDelay`, `ArterialSpinLabelingType`, `BackgroundSuppression`,
   `M0Type`) and fMRI (`RepetitionTime`, `EchoTime`, `SliceTiming`,
   `MultibandAccelerationFactor`).

## Compatibility

- Releases with `schema_version` 1, 2, or 3 continue to validate with the frozen
  `validate_release.py` rules.
- Releases with `schema_version` 4 validate with `validate_release_v4.py`, which
  accepts any modality registered in `contracts/modalities.tsv`.
