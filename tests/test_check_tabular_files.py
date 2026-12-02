"""The repository must not gain Git-tracked CSV, TSV or Excel files."""

import os
import subprocess
import sys
from pathlib import Path

from scripts.git import check_tabular_files as guard

REPO_ROOT = Path(__file__).absolute().parents[1]


def _git(*args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True)


def test_repository_has_no_unlisted_tabular_files():
    assert guard.problems(staged=False) == []


def test_staged_new_tabular_file_is_refused(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / guard.LEGACY).write_text("# legacy\nold.tsv\n")
    for name in ("old.tsv", "new.CSV", "book.xlsx", "notes.txt"):
        (tmp_path / name).write_text("x")
    _git("add", str(guard.LEGACY), "old.tsv", "new.CSV", "book.xlsx", "notes.txt")
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=True)] == ["book.xlsx", "new.CSV"]
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=False)] == ["book.xlsx", "new.CSV"]


def test_anchored_synthetic_fixture_csv_tsv_is_exempt_but_nested_or_xlsx_is_refused(
    tmp_path, monkeypatch
):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / guard.LEGACY).write_text("")
    ok = tmp_path / "fixtures/synthetic/demo/participants.tsv"
    ok.parent.mkdir(parents=True)
    ok.write_text("participant_id\nsub-SYN001\n")
    bad_xlsx = tmp_path / "fixtures/synthetic/demo/book.xlsx"
    bad_xlsx.write_bytes(b"fake")
    bad_nested = tmp_path / "clinical/fixtures/synthetic/scores.tsv"
    bad_nested.parent.mkdir(parents=True)
    bad_nested.write_text("participant_id\nsub-SYN001\n")
    _git(
        "add",
        str(guard.LEGACY),
        "fixtures/synthetic/demo/participants.tsv",
        "fixtures/synthetic/demo/book.xlsx",
        "clinical/fixtures/synthetic/scores.tsv",
    )
    expected = [
        "clinical/fixtures/synthetic/scores.tsv",
        "fixtures/synthetic/demo/book.xlsx",
    ]
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=True)] == expected
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=False)] == expected


def test_legacy_list_may_only_shrink(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / guard.LEGACY).write_text("old.tsv\ngone.tsv\n")
    for name in ("old.tsv", "gone.tsv"):
        (tmp_path / name).write_text("x")
    _git("add", str(guard.LEGACY), "old.tsv", "gone.tsv")
    _git("commit", "-qm", "baseline")
    # Shrinking is allowed.
    _git("rm", "-q", "gone.tsv")
    (tmp_path / guard.LEGACY).write_text("old.tsv\n")
    _git("add", str(guard.LEGACY))
    assert guard.problems(staged=True) == []
    _git("commit", "-qm", "shrink")
    assert guard.problems(staged=False) == []
    # An unstaged allow-list edit does not admit a staged table.
    (tmp_path / "new.tsv").write_text("x")
    _git("add", "new.tsv")
    (tmp_path / guard.LEGACY).write_text("old.tsv\nnew.tsv\n")
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=True)] == ["new.tsv"]
    # Growing the list with the table is refused in both modes.
    _git("add", str(guard.LEGACY))
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=True)] == ["new.tsv"]
    _git("commit", "-qm", "grow", "--no-verify")
    assert [m.rsplit(": ", 1)[1] for m in guard.problems(staged=False)] == ["new.tsv"]


def test_synthetic_fixture_tabular_guard_rejects_real_ids_non_id_columns_and_oversized_files(
    tmp_path, monkeypatch
):
    """M1 & L6 regression: fixtures/synthetic tabular exemption enforces strict content checks."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / guard.LEGACY).write_text("")

    bad_id = tmp_path / "fixtures/synthetic/bad/participants.tsv"
    bad_id.parent.mkdir(parents=True)
    bad_id.write_text("participant_id\n" + "HCA" + "1234567\n", encoding="utf-8")

    bad_sub = tmp_path / "fixtures/synthetic/bad/sub_bad.tsv"
    bad_sub.write_text("participant_id\nsub-REAL01\n", encoding="utf-8")

    bad_non_id_col = tmp_path / "fixtures/synthetic/bad/notes.csv"
    bad_non_id_col.write_text("participant_id,note\nsub-SYN001,linked to " + "002" + "_S_1234\n", encoding="utf-8")

    oversized = tmp_path / "fixtures/synthetic/bad/big.tsv"
    oversized.write_text("participant_id\n" + ("sub-SYN001\n" * 110_000), encoding="utf-8")

    _git(
        "add",
        str(guard.LEGACY),
        "fixtures/synthetic/bad/participants.tsv",
        "fixtures/synthetic/bad/sub_bad.tsv",
        "fixtures/synthetic/bad/notes.csv",
        "fixtures/synthetic/bad/big.tsv",
    )
    for staged_flag in (True, False):
        joined = "\n".join(guard.problems(staged=staged_flag))
        assert "participants.tsv: 1 non-synthetic participant ID cell(s)" in joined
        assert "sub_bad.tsv: 1 non-synthetic participant ID cell(s)" in joined
        assert "notes.csv: 1 non-synthetic participant ID cell(s)" in joined
        assert "big.tsv: synthetic fixture exceeds 1048576 byte limit" in joined


def test_hook_direct_script_path_and_module_invocation_without_pythonpath(tmp_path):
    """2.1 regression: running check_tabular_files.py by file path or -m works without PYTHONPATH."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "config").mkdir()
    (tmp_path / guard.LEGACY).write_text("", encoding="utf-8")
    good = tmp_path / "fixtures/synthetic/demo/participants.tsv"
    good.parent.mkdir(parents=True)
    good.write_text("participant_id\nsub-SYN001\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", str(guard.LEGACY), "fixtures/synthetic/demo/participants.tsv"],
        cwd=tmp_path,
        check=True,
    )

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script_path = REPO_ROOT / "scripts/git/check_tabular_files.py"
    res_ok = subprocess.run(
        [sys.executable, str(script_path), "--staged"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr

    # Bad synthetic ID staged must fail with exit 1 (not ModuleNotFoundError).
    good.write_text("participant_id\n" + "HCA" + "1234567\n", encoding="utf-8")
    subprocess.run(["git", "add", "fixtures/synthetic/demo/participants.tsv"], cwd=tmp_path, check=True)
    res_bad = subprocess.run(
        [sys.executable, str(script_path), "--staged"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode == 1
    assert "ModuleNotFoundError" not in res_bad.stderr
    assert "non-synthetic participant ID cell(s)" in res_bad.stderr

    # Module invocation matching .githooks/pre-commit also succeeds cleanly on REPO_ROOT.
    res_mod = subprocess.run(
        [sys.executable, "-m", "scripts.git.check_tabular_files", "--staged"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mod.returncode == 0, res_mod.stderr
