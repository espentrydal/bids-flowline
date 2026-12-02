from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from adni_dicom2bids.metadata.scan_selector import VisitAnchor, ScanSelector


class _DummyLoader:
    pass


class _AnchorLoader:
    """Minimal CSVLoader stand-in exposing get_registry()/get_dxsum()."""

    def __init__(self, registry: pl.DataFrame | None, dxsum: pl.DataFrame) -> None:
        self._registry = registry
        self._dxsum = dxsum

    def get_registry(self) -> pl.DataFrame | None:
        return self._registry

    def get_dxsum(self) -> pl.DataFrame:
        return self._dxsum


def _visits(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["PTID", "VISCODE2", "EXAMDATE"], orient="row"
    ).with_columns(pl.col("VISCODE2").alias("VISCODE"))


def test_anchors_prefer_registry_and_supplement_dxsum() -> None:
    registry = _visits(
        [
            ("S1", "bl", "2020-01-01"),
            ("S1", "m06", "2020-07-01"),
        ]
    )
    # DXSUM dates bl differently (REGISTRY wins) and adds m12 (supplemented).
    dxsum = _visits(
        [
            ("S1", "bl", "2019-12-01"),
            ("S1", "m12", "2021-01-01"),
        ]
    )
    selector = ScanSelector(
        _AnchorLoader(registry, dxsum),
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
    )

    anchors = selector._get_visit_anchors("S1")
    by_month = {a.month: a for a in anchors}

    assert set(by_month) == {0, 6, 12}
    assert by_month[0].exam_date == date(2020, 1, 1)  # REGISTRY wins over DXSUM
    assert by_month[12].exam_date == date(2021, 1, 1)  # DXSUM supplement


def test_anchors_from_registry_only_subject() -> None:
    """A subject present in REGISTRY but absent from DXSUM still gets anchors."""
    registry = _visits([("S2", "bl", "2020-02-02")])
    dxsum = _visits([("S1", "bl", "2020-01-01")])
    selector = ScanSelector(
        _AnchorLoader(registry, dxsum),
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
    )

    anchors = selector._get_visit_anchors("S2")

    assert [a.month for a in anchors] == [0]
    assert anchors[0].exam_date == date(2020, 2, 2)


def test_retired_sessions_are_gated_before_modality_selection() -> None:
    selector = ScanSelector(
        _DummyLoader(),
        visit_match_mode="session_driven",
        session_match_policy="same_session_neg7_post90",
        retired_sessions={("S1", "m06")},
    )
    selected = []
    selector._select_modality = lambda *args: selected.append(args)  # type: ignore[method-assign]

    assert selector.select_scans("S1", "m06", ["T1"]) == []
    assert selected == []


def test_choose_anchor_prefers_same_session_within_neg7_days() -> None:
    selector = ScanSelector(
        _DummyLoader(),
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="same_session_neg7_post90",
    )
    scan_date = date(2020, 1, 10)
    anchors = [
        VisitAnchor(exam_date=date(2020, 1, 9), viscode="m06", month=6),
        VisitAnchor(exam_date=date(2020, 1, 20), viscode="m12", month=12),
    ]

    picked = selector._choose_anchor_for_scan(anchors, scan_date, visit_month=6, min_month=-1)

    assert picked is not None
    anchor, delta = picked
    assert anchor.viscode == "m06"
    assert delta == -1


def test_choose_anchor_rejects_pre_scan_older_than_neg7_when_no_post_scan() -> None:
    selector = ScanSelector(
        _DummyLoader(),
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="same_session_neg7_post90",
    )
    scan_date = date(2020, 6, 1)
    anchors = [
        VisitAnchor(exam_date=date(2020, 5, 10), viscode="m06", month=6),
        VisitAnchor(exam_date=date(2020, 4, 1), viscode="m03", month=3),
    ]

    picked = selector._choose_anchor_for_scan(anchors, scan_date, visit_month=6, min_month=-1)

    assert picked is None


def test_infer_anchor_date_all_anchors_on_target_month_returns_none() -> None:
    """Regression: an undated visit whose month equals every dated anchor's month
    leaves both the before/after sets empty. The extrapolation branch must not
    call min() on an empty sequence; there is nothing to infer from, so None."""
    anchors = [VisitAnchor(exam_date=date(2020, 1, 9), viscode="m06", month=6)]

    assert ScanSelector._infer_anchor_date(6, anchors) is None


def test_infer_anchor_date_extrapolates_backward_from_later_anchor() -> None:
    """Only a later dated anchor exists: infer the earlier month by stepping back
    ~30.4375 days/month from it (the upper-only branch)."""
    anchors = [VisitAnchor(exam_date=date(2020, 7, 1), viscode="m12", month=12)]

    inferred = ScanSelector._infer_anchor_date(6, anchors)

    expected = date(2020, 7, 1) - timedelta(days=round((12 - 6) * 30.4375))
    assert inferred == expected


def test_infer_anchor_date_no_anchors_returns_none() -> None:
    assert ScanSelector._infer_anchor_date(6, []) is None


def _nearest_selector(nearest_window_days: int = 180) -> ScanSelector:
    return ScanSelector(
        _DummyLoader(),
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
        nearest_window_days=nearest_window_days,
    )


def test_nearest_picks_closest_forward_anchor() -> None:
    selector = _nearest_selector()
    scan_date = date(2020, 1, 10)
    anchors = [
        VisitAnchor(exam_date=date(2020, 3, 1), viscode="m06", month=6),
        VisitAnchor(exam_date=date(2020, 1, 20), viscode="m12", month=12),
    ]

    picked = selector._choose_anchor_nearest(anchors, scan_date)

    assert picked is not None
    anchor, delta = picked
    assert anchor.viscode == "m12"
    assert delta == 10


def test_nearest_matches_backward_anchor() -> None:
    """Nearest-only is bidirectional: an anchor before the scan can win."""
    selector = _nearest_selector()
    scan_date = date(2020, 6, 1)
    anchors = [
        VisitAnchor(exam_date=date(2020, 5, 20), viscode="m06", month=6),
        VisitAnchor(exam_date=date(2020, 9, 1), viscode="m12", month=12),
    ]

    picked = selector._choose_anchor_nearest(anchors, scan_date)

    assert picked is not None
    anchor, delta = picked
    assert anchor.viscode == "m06"
    assert delta == -12


def test_nearest_tie_prefers_post_scan_anchor() -> None:
    """Equal absolute distance: the post-scan (>=0) anchor wins for determinism."""
    selector = _nearest_selector()
    scan_date = date(2020, 6, 15)
    anchors = [
        VisitAnchor(exam_date=date(2020, 6, 5), viscode="m06", month=6),  # -10
        VisitAnchor(exam_date=date(2020, 6, 25), viscode="m12", month=12),  # +10
    ]

    picked = selector._choose_anchor_nearest(anchors, scan_date)

    assert picked is not None
    anchor, delta = picked
    assert anchor.viscode == "m12"
    assert delta == 10


def test_nearest_drops_outside_window() -> None:
    selector = _nearest_selector(nearest_window_days=180)
    scan_date = date(2020, 1, 1)
    anchors = [VisitAnchor(exam_date=date(2020, 12, 1), viscode="m12", month=12)]

    assert selector._choose_anchor_nearest(anchors, scan_date) is None


def test_nearest_window_is_configurable() -> None:
    scan_date = date(2020, 1, 1)
    anchors = [VisitAnchor(exam_date=date(2020, 4, 1), viscode="m06", month=6)]  # +91d

    assert _nearest_selector(nearest_window_days=90)._choose_anchor_nearest(
        anchors, scan_date
    ) is None
    picked = _nearest_selector(nearest_window_days=120)._choose_anchor_nearest(
        anchors, scan_date
    )
    assert picked is not None
    assert picked[0].viscode == "m06"
