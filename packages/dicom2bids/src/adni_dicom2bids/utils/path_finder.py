"""Navigate ADNI folder structure to locate DICOM files."""

import logging
import re
import shutil
import zipfile
from datetime import date
from hashlib import sha1
from pathlib import Path

logger = logging.getLogger(__name__)


class ADNIPathFinder:
    """Navigate ADNI download folder structure to find DICOM files."""

    def __init__(self, dataset_dir: Path, extraction_root: Path | None = None):
        """
        Initialize path finder.

        Args:
            dataset_dir: Root directory of ADNI imaging data
        """
        self.dataset_dir = Path(dataset_dir)
        self.extraction_root = (
            Path(extraction_root)
            if extraction_root is not None
            else self.dataset_dir / "_extracted"
        )

        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    def extract_zip_dicom_path(
        self,
        zip_path: Path,
        member_dir: str,
    ) -> Path | None:
        """Extract one ADNI ZIP image directory and return the extracted path."""
        zip_path = Path(zip_path)
        digest = sha1(f"{zip_path}:{member_dir}".encode("utf-8")).hexdigest()[:12]
        target_dir = self.extraction_root / zip_path.stem / digest
        complete_marker = target_dir / ".complete"
        if complete_marker.exists() and self._has_dicom_files(target_dir):
            return target_dir

        tmp_dir = target_dir.with_name(f"{target_dir.name}.tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        prefix = member_dir.rstrip("/") + "/"
        extracted = 0
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for info in archive.infolist():
                    if info.is_dir() or not info.filename.startswith(prefix):
                        continue
                    name = Path(info.filename).name
                    if not name:
                        continue
                    target = tmp_dir / name
                    with archive.open(info, "r") as source, target.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    extracted += 1
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("Could not extract %s from %s: %s", member_dir, zip_path, exc)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None

        if extracted == 0 or not self._has_dicom_files(tmp_dir):
            logger.warning("No DICOM files extracted from %s:%s", zip_path, member_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None

        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)
        complete_marker.touch()
        return target_dir

    def find_dicom_path(
        self,
        subject_id: str,
        series_id: str = "",
        image_id: str = "",
        scan_date: date | None = None,
        sequence_name: str = "",
    ) -> Path | None:
        """
        Locate DICOM files for a specific scan.

        ADNI folder structure:
        ADNI/
          {subject_id}/
            {sequence_name}/
              {timestamp}/
                {series_id or image_id}/
                  *.dcm

        Args:
            subject_id: ADNI PTID (e.g., '999_S_0001')
            series_id: ADNI Series ID
            image_id: ADNI Image ID
            scan_date: Acquisition date (for disambiguation)
            sequence_name: Sequence description (for matching)

        Returns:
            Path to directory containing DICOM files, or None if not found
        """
        subject_dir = self._resolve_subject_dir(subject_id)
        if subject_dir is None:
            logger.debug(f"Subject directory not found: {subject_dir}")
            return None

        # Strategy 1: Search by image_id or series_id directly
        if image_id or series_id:
            result = self._search_by_id(subject_dir, series_id, image_id)
            if result:
                return result

        # Strategy 2: Search by sequence name pattern
        if sequence_name:
            result = self._search_by_sequence(subject_dir, sequence_name, scan_date)
            if result:
                return result

        # Strategy 3: Exhaustive search (slower)
        result = self._exhaustive_search(subject_dir, series_id, image_id, scan_date)
        if result:
            return result

        logger.debug(f"DICOM path not found for {subject_id} series={series_id} image={image_id}")
        return None

    def _search_by_id(
        self,
        subject_dir: Path,
        series_id: str,
        image_id: str,
    ) -> Path | None:
        """Search for DICOM directory by series_id or image_id."""
        search_ids = [s for s in [series_id, image_id] if s]

        for seq_dir in subject_dir.iterdir():
            if not seq_dir.is_dir():
                continue

            for ts_dir in seq_dir.iterdir():
                if not ts_dir.is_dir():
                    continue

                # Check direct subdirectories
                for id_dir in ts_dir.iterdir():
                    if not id_dir.is_dir():
                        continue

                    dir_name = id_dir.name
                    for search_id in search_ids:
                        if search_id in dir_name or dir_name in search_id:
                            if self._has_dicom_files(id_dir):
                                return id_dir

                # Also check if ts_dir itself contains DICOMs (some downloads)
                if self._has_dicom_files(ts_dir):
                    for search_id in search_ids:
                        if search_id in ts_dir.name:
                            return ts_dir

        return None

    def _resolve_subject_dir(self, subject_id: str) -> Path | None:
        """Resolve subject directory across common ADNI root layouts."""
        direct = self.dataset_dir / subject_id
        if direct.exists():
            return direct

        under_adni = self.dataset_dir / "ADNI" / subject_id
        if under_adni.exists():
            return under_adni

        return None

    def _search_by_sequence(
        self,
        subject_dir: Path,
        sequence_name: str,
        scan_date: date | None,
    ) -> Path | None:
        """Search for DICOM directory by sequence name pattern."""
        # Normalize sequence name for matching
        seq_pattern = self._normalize_sequence_name(sequence_name)

        candidates: list[tuple[Path, int]] = []

        for seq_dir in subject_dir.iterdir():
            if not seq_dir.is_dir():
                continue

            dir_seq = self._normalize_sequence_name(seq_dir.name)
            if not self._sequence_matches(dir_seq, seq_pattern):
                continue

            for ts_dir in seq_dir.iterdir():
                if not ts_dir.is_dir():
                    continue

                # Score by date proximity if available
                score = 0
                if scan_date:
                    ts_date = self._parse_timestamp_date(ts_dir.name)
                    if ts_date:
                        score = -abs((ts_date - scan_date).days)

                # Find deepest directory with DICOMs
                dicom_dir = self._find_dicom_dir(ts_dir)
                if dicom_dir:
                    candidates.append((dicom_dir, score))

        if candidates:
            # Return best match (highest score = closest date)
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]

        return None

    def _exhaustive_search(
        self,
        subject_dir: Path,
        series_id: str,
        image_id: str,
        scan_date: date | None,
    ) -> Path | None:
        """Exhaustive search through all subdirectories."""
        candidates: list[tuple[Path, int]] = []

        for path in subject_dir.rglob("*"):
            if not path.is_dir():
                continue

            if not self._has_dicom_files(path):
                continue

            score = 0

            # Score by ID match
            if series_id and series_id in path.name:
                score += 100
            if image_id and image_id in path.name:
                score += 100

            # Score by date
            if scan_date:
                for part in path.parts:
                    ts_date = self._parse_timestamp_date(part)
                    if ts_date:
                        score -= abs((ts_date - scan_date).days)
                        break

            candidates.append((path, score))

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]

        return None

    def _find_dicom_dir(self, start_dir: Path) -> Path | None:
        """Find the directory containing DICOM files, searching downward."""
        if self._has_dicom_files(start_dir):
            return start_dir

        for subdir in start_dir.iterdir():
            if subdir.is_dir():
                result = self._find_dicom_dir(subdir)
                if result:
                    return result

        return None

    def _has_dicom_files(self, directory: Path) -> bool:
        """Check if directory contains DICOM files."""
        # Check for .dcm extension
        dcm_files = list(directory.glob("*.dcm"))
        if dcm_files:
            return True

        # Check for files without extension (common in ADNI)
        for f in directory.iterdir():
            if f.is_file() and not f.suffix:
                # Could be a DICOM file, check first bytes
                try:
                    with open(f, "rb") as fp:
                        # DICOM preamble is 128 bytes followed by 'DICM'
                        fp.seek(128)
                        magic = fp.read(4)
                        if magic == b"DICM":
                            return True
                except (IOError, OSError):
                    continue

        return False

    def _normalize_sequence_name(self, name: str) -> str:
        """Normalize sequence name for matching."""
        # Remove special characters, lowercase
        normalized = re.sub(r"[^a-z0-9]", "", name.lower())
        return normalized

    def _sequence_matches(self, dir_name: str, pattern: str) -> bool:
        """Check if directory name matches sequence pattern."""
        # Allow partial matching
        return pattern in dir_name or dir_name in pattern

    def _parse_timestamp_date(self, timestamp: str) -> date | None:
        """Parse date from ADNI timestamp folder name."""
        # Common formats:
        # - 2011-03-15_14_23_45.0
        # - 2011-03-15
        # - 20110315

        from datetime import datetime

        patterns = [
            (r"(\d{4})-(\d{2})-(\d{2})", "%Y-%m-%d"),
            (r"(\d{4})(\d{2})(\d{2})", "%Y%m%d"),
        ]

        for regex, fmt in patterns:
            match = re.search(regex, timestamp)
            if match:
                try:
                    return datetime.strptime(match.group(0), fmt).date()
                except ValueError:
                    continue

        return None

    def find_all_scans(self, subject_id: str) -> list[dict]:
        """
        List all available scans for a subject.

        Returns list of dicts with path and inferred metadata.
        """
        subject_dir = self._resolve_subject_dir(subject_id)
        if subject_dir is None:
            return []

        scans = []
        for seq_dir in subject_dir.iterdir():
            if not seq_dir.is_dir():
                continue

            for ts_dir in seq_dir.iterdir():
                if not ts_dir.is_dir():
                    continue

                dicom_dir = self._find_dicom_dir(ts_dir)
                if dicom_dir:
                    scans.append(
                        {
                            "path": dicom_dir,
                            "sequence": seq_dir.name,
                            "timestamp": ts_dir.name,
                            "date": self._parse_timestamp_date(ts_dir.name),
                        }
                    )

        return scans
