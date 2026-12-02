"""Generate participants.tsv from raw clinical data."""

import json
import logging
from datetime import date
from pathlib import Path

import polars as pl  # type: ignore[import-not-found]

from ..metadata.subject_mapper import SubjectMapper

logger = logging.getLogger(__name__)


def _map_dxchange_to_diagnosis(value: object) -> int | None:
    try:
        code = int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    if code in {1, 7, 9}:
        return 1
    if code in {2, 4, 8}:
        return 2
    if code in {3, 5, 6}:
        return 3
    return None


def _diagnosis_from_dxsum_row(row: dict) -> int | None:
    phase = str(row.get("PHASE") or "").upper()
    if phase == "ADNI1":
        value = row.get("DXCURREN")
    elif phase in {"ADNIGO", "ADNI2"}:
        return _map_dxchange_to_diagnosis(row.get("DXCHANGE"))
    else:
        value = row.get("DIAGNOSIS")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class ParticipantsGenerator:
    """Generate participants.tsv from raw clinical data."""

    # Columns to include in participants.tsv
    COLUMNS = [
        "participant_id",
        "alternative_id_1",
        "sex",
        "education_level",
        "age_bl",
        "diagnosis_sc",
        "apoe4",
        "apoe_gen1",
        "apoe_gen2",
        "adni_rid",
        "original_study",
    ]

    # Column descriptions for participants.json
    COLUMN_DESCRIPTIONS = {
        "participant_id": {"Description": "Unique participant identifier"},
        "alternative_id_1": {"Description": "Original study subject ID"},
        "sex": {"Description": "Biological sex", "Levels": {"M": "Male", "F": "Female"}},
        "education_level": {"Description": "Years of education", "Units": "years"},
        "age_bl": {"Description": "Age at baseline in years", "Units": "years"},
        "diagnosis_sc": {"Description": "Diagnosis at screening"},
        "apoe4": {
            "Description": "Number of APOE e4 alleles",
            "Levels": {"0": "No e4 alleles", "1": "One e4 allele", "2": "Two e4 alleles"},
        },
        "apoe_gen1": {"Description": "APOE genotype allele 1"},
        "apoe_gen2": {"Description": "APOE genotype allele 2"},
        "adni_rid": {"Description": "ADNI RID"},
        "original_study": {"Description": "Original study (ADNI1/ADNI2/ADNI3/ADNIGO)"},
    }

    def generate(
        self,
        bids_dir: Path,
        dxsum_df: pl.DataFrame,
        ptdemog_df: pl.DataFrame,
        apoeres_df: pl.DataFrame | None,
        converted_subjects: list[str],
    ) -> None:
        """
        Create participants.tsv with demographics.

        Uses baseline (VISCODE2='bl') data from DXSUM/PTDEMOG/APOERES.

        Args:
            bids_dir: BIDS output directory
            dxsum_df: DXSUM DataFrame
            ptdemog_df: PTDEMOG DataFrame
            apoeres_df: APOERES DataFrame (optional)
            converted_subjects: List of BIDS subject IDs that were converted
        """
        # ``bids_dir`` accumulates across incremental runs (the DVC output is
        # persist: true), so an incremental run converts only a subset of the
        # subjects present on disk. participants.tsv must describe every subject
        # directory or the BIDS validator raises PARTICIPANT_ID_MISMATCH and
        # flowline.datasets.dvc.validate_archived_bids rejects the release. Union the
        # run's subjects with what is already on disk.
        subjects = sorted(
            set(converted_subjects)
            | {
                subject_dir.name.removeprefix("sub-")
                for subject_dir in bids_dir.glob("sub-*")
                if subject_dir.is_dir()
            }
        )

        rows = []
        dxsum_bl = self._baseline_dx(dxsum_df)
        dxsum_sc = self._screening_dx(dxsum_df)
        ptdemog_bl = self._baseline_ptdemog(ptdemog_df)
        apoeres_bl = self._baseline_apoeres(apoeres_df)

        for bids_subject in subjects:
            ptid = SubjectMapper.bids_to_ptid(bids_subject)

            dx_row = dxsum_bl.get(ptid)
            dx_sc_row = dxsum_sc.get(ptid) if dxsum_sc else None
            demo_row = ptdemog_bl.get(ptid)
            apoe_row = apoeres_bl.get(ptid) if apoeres_bl is not None else None

            if dx_row is None and demo_row is None and apoe_row is None:
                logger.warning(f"No baseline data found for {ptid}")
                rows.append({"participant_id": f"sub-{bids_subject}"})
                continue

            rows.append(
                {
                    "participant_id": f"sub-{bids_subject}",
                    "alternative_id_1": ptid,
                    "sex": self._safe_get(demo_row, "sex"),
                    "education_level": self._safe_get(demo_row, "education"),
                    "age_bl": self._safe_get(demo_row, "age"),
                    "diagnosis_sc": self._safe_get(dx_sc_row, "dx") or self._safe_get(dx_row, "dx"),
                    "apoe4": self._safe_get(apoe_row, "apoe4"),
                    "apoe_gen1": self._safe_get(apoe_row, "apoe_gen1"),
                    "apoe_gen2": self._safe_get(apoe_row, "apoe_gen2"),
                    "adni_rid": self._safe_get(dx_row, "rid") or self._safe_get(demo_row, "rid"),
                    "original_study": self._safe_get(dx_row, "phase") or self._safe_get(demo_row, "phase"),
                }
            )

        # An empty frame writes a 1-byte participants.tsv with no header, which
        # describes no subjects at all. That file is what feeds the compress
        # stage's subject list, so refuse rather than emit a tree-wide lie.
        if not rows:
            raise RuntimeError(
                f"Refusing to write an empty participants.tsv for {bids_dir}: no "
                "subjects were found. The tree is empty or was not written; "
                "investigate the conversion rather than recording zero subjects."
            )

        # Create DataFrame and save
        df = pl.DataFrame(rows)
        df = df.select([c for c in self.COLUMNS if c in df.columns])
        df = df.fill_null("n/a")

        tsv_path = bids_dir / "participants.tsv"
        df.write_csv(tsv_path, separator="\t")
        logger.info(f"Generated {tsv_path}")

        # Generate JSON sidecar
        self._generate_json_sidecar(bids_dir)

    def _safe_get(self, row: dict | None, *keys) -> str | None:
        """Safely get a value from row dict, trying multiple keys."""
        if row is None:
            return None
        for key in keys:
            if key in row and row[key] is not None:
                val = row[key]
                if isinstance(val, float) and val != val:  # NaN check
                    continue
                return str(val) if val != "" else None
        return None

    def _baseline_dx(self, dxsum_df: pl.DataFrame) -> dict[str, dict]:
        if dxsum_df.is_empty():
            return {}
        bl = (
            dxsum_df
            .with_columns(
                viscode2=pl.col("VISCODE2").str.to_lowercase(),
                examdate=pl.coalesce([
                    pl.col("EXAMDATE").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                    pl.col("EXAMDATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
                ]),
            )
            .filter(pl.col("VISCODE2").is_in(["bl", "m0", "m00"]))
            .sort("examdate")
        )
        if bl.is_empty():
            return {}
        mapped = bl.select(
            ptid=pl.col("PTID"),
            diagnosis=pl.col("DIAGNOSIS").cast(pl.Int64, strict=False),
            dxcurren=pl.col("DXCURREN").cast(pl.Int64, strict=False)
            if "DXCURREN" in bl.columns
            else pl.lit(None, dtype=pl.Int64),
            dxchange=pl.col("DXCHANGE").cast(pl.Int64, strict=False)
            if "DXCHANGE" in bl.columns
            else pl.lit(None, dtype=pl.Int64),
            rid=pl.col("RID").cast(pl.Int64, strict=False),
            phase=pl.col("PHASE").cast(pl.Utf8),
        ).unique(subset=["ptid"], keep="first")

        dx_map = {}
        for row in mapped.to_dicts():
            dx = _diagnosis_from_dxsum_row(
                {
                    "PHASE": row.get("phase"),
                    "DIAGNOSIS": row.get("diagnosis"),
                    "DXCURREN": row.get("dxcurren"),
                    "DXCHANGE": row.get("dxchange"),
                }
            )
            if dx == 1:
                label = "CN"
            elif dx == 2:
                label = "MCI"
            elif dx == 3:
                label = "AD"
            else:
                label = None
            if label is not None:
                dx_map[row["ptid"]] = {
                    "dx": label,
                    "rid": row.get("rid"),
                    "phase": row.get("phase"),
                }
        return dx_map

    def _screening_dx(self, dxsum_df: pl.DataFrame) -> dict[str, dict]:
        if dxsum_df.is_empty():
            return {}
        sc = (
            dxsum_df
            .with_columns(
                viscode2=pl.col("VISCODE2").str.to_lowercase(),
                examdate=pl.coalesce([
                    pl.col("EXAMDATE").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                    pl.col("EXAMDATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
                ]),
            )
            .filter(pl.col("viscode2") == "sc")
            .sort("examdate")
        )
        if sc.is_empty():
            return {}
        mapped = sc.select(
            ptid=pl.col("PTID"),
            diagnosis=pl.col("DIAGNOSIS").cast(pl.Int64, strict=False),
            dxcurren=pl.col("DXCURREN").cast(pl.Int64, strict=False)
            if "DXCURREN" in sc.columns
            else pl.lit(None, dtype=pl.Int64),
            dxchange=pl.col("DXCHANGE").cast(pl.Int64, strict=False)
            if "DXCHANGE" in sc.columns
            else pl.lit(None, dtype=pl.Int64),
            phase=pl.col("PHASE").cast(pl.Utf8),
        ).unique(subset=["ptid"], keep="first")

        dx_map = {}
        for row in mapped.to_dicts():
            dx = _diagnosis_from_dxsum_row(
                {
                    "PHASE": row.get("phase"),
                    "DIAGNOSIS": row.get("diagnosis"),
                    "DXCURREN": row.get("dxcurren"),
                    "DXCHANGE": row.get("dxchange"),
                }
            )
            if dx == 1:
                label = "CN"
            elif dx == 2:
                label = "MCI"
            elif dx == 3:
                label = "AD"
            else:
                label = None
            if label is not None:
                dx_map[row["ptid"]] = {"dx": label}
        return dx_map

    def _baseline_ptdemog(self, ptdemog_df: pl.DataFrame) -> dict[str, dict]:
        if ptdemog_df.is_empty():
            return {}
        bl = (
            ptdemog_df
            .with_columns(
                viscode2=pl.col("VISCODE2").str.to_lowercase(),
                visdate=pl.coalesce([
                    pl.col("VISDATE").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                    pl.col("VISDATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
                ]),
            )
            .filter(pl.col("VISCODE2").is_in(["bl", "m0", "m00", "sc"]))
            .sort("visdate")
        )
        if bl.is_empty():
            return {}
        mapped = bl.select(
            ptid=pl.col("PTID"),
            education=pl.col("PTEDUCAT").cast(pl.Int64, strict=False),
            sex=pl.col("PTGENDER").cast(pl.Utf8),
            dob=pl.col("PTDOB").cast(pl.Utf8),
            visdate=pl.col("visdate"),
            rid=pl.col("RID").cast(pl.Int64, strict=False),
            phase=pl.col("PHASE").cast(pl.Utf8),
        ).unique(subset=["ptid"], keep="first")

        demo_map = {}
        for row in mapped.to_dicts():
            age = None
            dob = row.get("dob")
            visdate = row.get("visdate")
            if dob and visdate is not None:
                try:
                    if "/" in dob:
                        month, year = dob.split("/")
                        dob_date = date(int(year), int(month), 1)
                    elif "-" in dob:
                        parts = dob.split("-")
                        dob_date = date(int(parts[0]), int(parts[1]), int(parts[2]))
                    else:
                        dob_date = date(int(dob[:4]), 1, 1)
                    age = (visdate - dob_date).days / 365.25
                except Exception:
                    age = None
            sex_raw = row.get("sex")
            if isinstance(sex_raw, str):
                sex_raw = sex_raw.strip()
            sex = None
            if sex_raw in {"1", 1}:
                sex = "M"
            elif sex_raw in {"2", 2}:
                sex = "F"
            demo_map[row["ptid"]] = {
                "education": row.get("education"),
                "sex": sex,
                "age": round(age, 1) if age is not None else None,
                "rid": row.get("rid"),
                "phase": row.get("phase"),
            }
        return demo_map

    def _baseline_apoeres(self, apoeres_df: pl.DataFrame | None) -> dict[str, dict] | None:
        if apoeres_df is None or apoeres_df.is_empty():
            return None

        has_genotype = "GENOTYPE" in apoeres_df.columns
        has_apgen1 = "APGEN1" in apoeres_df.columns
        has_apgen2 = "APGEN2" in apoeres_df.columns

        if has_genotype:
            genotype_expr = pl.col("GENOTYPE").cast(pl.Utf8, strict=False)
        elif has_apgen1 and has_apgen2:
            genotype_expr = pl.concat_str(
                [
                    pl.col("APGEN1").cast(pl.Utf8, strict=False),
                    pl.col("APGEN2").cast(pl.Utf8, strict=False),
                ],
                separator="/",
                ignore_nulls=True,
            )
        elif has_apgen1:
            genotype_expr = pl.col("APGEN1").cast(pl.Utf8, strict=False)
        elif has_apgen2:
            genotype_expr = pl.col("APGEN2").cast(pl.Utf8, strict=False)
        else:
            genotype_expr = pl.lit(None, dtype=pl.Utf8)

        mapped = (
            apoeres_df
            .with_columns(
                viscode=pl.col("VISCODE").str.to_lowercase(),
                apdate=pl.coalesce([
                    pl.col("APTESTDT").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                    pl.col("APTESTDT").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
                ]),
                genotype=genotype_expr,
            )
            .sort("apdate")
            .select(
                ptid=pl.col("PTID"),
                genotype=pl.col("genotype").cast(pl.Utf8, strict=False),
            )
            .unique(subset=["ptid"], keep="first")
        )

        ap_map = {}
        for row in mapped.to_dicts():
            genotype = row.get("genotype") or ""
            alleles = [g for g in genotype.split("/") if g]
            apoe_gen1 = alleles[0] if len(alleles) > 0 else None
            apoe_gen2 = alleles[1] if len(alleles) > 1 else None
            apoe4 = genotype.count("4") if genotype else None
            ap_map[row["ptid"]] = {
                "apoe4": apoe4,
                "apoe_gen1": apoe_gen1,
                "apoe_gen2": apoe_gen2,
            }
        return ap_map

    def _generate_json_sidecar(self, bids_dir: Path) -> None:
        """Generate participants.json with column descriptions."""
        json_path = bids_dir / "participants.json"
        with open(json_path, "w") as f:
            json.dump(self.COLUMN_DESCRIPTIONS, f, indent=2)
        logger.info(f"Generated {json_path}")
