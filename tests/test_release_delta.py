from flowline.datasets.data_products.release_delta import selection_delta


def row(identity, selected="true", role="t1", session="ses-M000"):
    return {"acquisition_id": identity, "participant_id": "sub-Synthetic", "session_id": session,
            "role": role, "selected": selected}


def ids(rows):
    return [item["acquisition_id"] for item in rows]


def test_delta_classifies_selection_changes():
    before = [row("same"), row("old-dwi", role="dwi"), row("gone", session="ses-M012"), row("new", "false")]
    after = [row("same"), row("new-dwi", role="dwi"), row("new", session="ses-M024"), row("gone", "false")]
    delta = selection_delta(before, after)
    assert ids(delta["unchanged"]) == ["same"]
    assert [(old["acquisition_id"], new["acquisition_id"]) for old, new in delta["replaced"]] == [("old-dwi", "new-dwi")]
    assert ids(delta["added"]) == ["new"]
    assert ids(delta["removed"]) == ["gone"]


def test_ambiguous_slot_changes_stay_unpaired():
    before = [row("a"), row("b")]
    after = [row("c")]
    delta = selection_delta(before, after)
    assert delta["replaced"] == []
    assert ids(delta["added"]) == ["c"]
    assert ids(delta["removed"]) == ["a", "b"]


def test_retained_selection_blocks_replacement_pairing():
    delta = selection_delta([row("keep"), row("old")], [row("keep"), row("new")])
    assert delta["replaced"] == []
    assert ids(delta["unchanged"]) == ["keep"]
    assert ids(delta["added"]) == ["new"]
    assert ids(delta["removed"]) == ["old"]
