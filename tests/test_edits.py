"""Edit engine: parsing, scope/path guards, exact-once matching, and atomic rollback."""
from __future__ import annotations

import os
import stat

import pytest

from hephaestus.edits import (
    EditError,
    extract_json_object,
    normalize_allowlist,
    render_patch,
    stage_edits,
    write_staged,
)

ALL = ("a.py", "b.py", "sym.py", "pkg/mod.py", "new_file.py", "sub/new.py", "pkg", "foo", "foo/bar.py",
       "a.py/nested.py", "test_runner.py", "existing.py")
FENCE = chr(96) * 3


def apply(root, payload, allowed=ALL):
    staged = stage_edits(root, payload, allowed)
    write_staged(staged)
    return staged.edits


@pytest.fixture
def wt(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    return root


def test_atomic_failure_and_scope_and_symlink_guards(wt, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    (wt / "sym.py").symlink_to(outside)

    with pytest.raises(EditError, match="matched 0 times"):
        apply(wt, {"edits": [
            {"path": "a.py", "old": "x = 1", "new": "x = 99"},
            {"path": "a.py", "old": "does_not_exist", "new": "nope"},
        ]})
    assert (wt / "a.py").read_text() == "x = 1\ny = 2\n"

    with pytest.raises(EditError, match="not in --allow"):
        apply(wt, {"edits": [{"path": "test_runner.py", "content": "print(1)\n"}]}, allowed=("a.py",))

    with pytest.raises(EditError, match="unsafe path"):
        apply(wt, {"edits": [{"path": "../outside.py", "content": "hack"}]})
    with pytest.raises(EditError, match="symlinked"):
        apply(wt, {"edits": [{"path": "sym.py", "old": "secret = 1", "new": "secret = 2"}]})
    assert outside.read_text() == "secret = 1\n"

    n = apply(wt, {"edits": [{"path": "a.py", "old": "x = 1", "new": "x = 42"}]}, allowed=("a.py",))
    assert n == 1
    assert (wt / "a.py").read_text() == "x = 42\ny = 2\n"


def test_parent_directory_symlink_rejected(wt, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "mod.py").write_text("NAME = 1\n", encoding="utf-8")
    (wt / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(EditError, match="symlinked"):
        apply(wt, {"edits": [{"path": "linked/mod.py", "old": "NAME = 1", "new": "NAME = 2"}]},
              allowed=("linked/mod.py",))
    assert (outside / "mod.py").read_text() == "NAME = 1\n"


def test_absolute_path_rejected(wt):
    with pytest.raises(EditError, match="unsafe path"):
        apply(wt, {"edits": [{"path": str(wt / "a.py"), "old": "x = 1", "new": "x = 2"}]})


def test_exact_once_rejects_multiple_matches(wt):
    (wt / "a.py").write_text("v = 1\nv = 1\n", encoding="utf-8")
    with pytest.raises(EditError, match="matched 2 times"):
        apply(wt, {"edits": [{"path": "a.py", "old": "v = 1", "new": "v = 2"}]})
    assert (wt / "a.py").read_text() == "v = 1\nv = 1\n"


def test_more_than_32_edits_rejected(wt):
    edits = [{"path": "a.py", "old": "x = 1", "new": "x = 2"}] * 33
    with pytest.raises(EditError, match="too many edits"):
        apply(wt, {"edits": edits})


def test_noop_edits_rejected(wt):
    with pytest.raises(EditError, match="no change"):
        apply(wt, {"edits": [{"path": "a.py", "old": "x = 1", "new": "x = 1"}]})


@pytest.mark.parametrize("payload", [{}, {"edits": []}, {"edits": "x"}, {"edits": [None]}, {"edits": [{}]},
                                     {"edits": [{"path": 3}]}])
def test_malformed_payloads_rejected(wt, payload):
    with pytest.raises(EditError):
        apply(wt, payload)


def test_content_edit_rejects_existing_file_and_leaves_tree_unchanged(wt):
    (wt / "existing.py").write_text("orig = 1\n", encoding="utf-8")
    with pytest.raises(EditError, match="already exists"):
        apply(wt, {"edits": [
            {"path": "new_file.py", "content": "fresh = 1\n"},
            {"path": "existing.py", "content": "overwritten = 2\n"},
        ]})
    assert (wt / "existing.py").read_text() == "orig = 1\n"
    assert not (wt / "new_file.py").exists()


def test_content_edit_rejects_duplicate_creation(wt):
    with pytest.raises(EditError, match="already staged|duplicate"):
        apply(wt, {"edits": [
            {"path": "new_file.py", "content": "v1 = 1\n"},
            {"path": "new_file.py", "content": "v2 = 2\n"},
        ]})
    assert not (wt / "new_file.py").exists()


@pytest.mark.parametrize("bad_edit", [
    {"path": "a.py", "old": "x = 1", "new": "x = 2", "content": "full\n"},
    {"path": "new_file.py", "old": "x = 1", "content": "full\n"},
    {"path": "new_file.py", "new": "x = 2", "content": "full\n"},
])
def test_ambiguous_content_and_old_new_rejected(wt, bad_edit):
    with pytest.raises(EditError, match="ambiguous|cannot combine"):
        apply(wt, {"edits": [bad_edit]})
    assert (wt / "a.py").read_text() == "x = 1\ny = 2\n"
    assert not (wt / "new_file.py").exists()


def test_sequential_search_replace_and_new_file_creation(wt):
    n = apply(wt, {"edits": [
        {"path": "a.py", "old": "x = 1", "new": "x = 10"},
        {"path": "a.py", "old": "y = 2", "new": "y = 20"},
        {"path": "sub/new.py", "content": "z = 30\n"},
        {"path": "sub/new.py", "old": "z = 30", "new": "z = 31"},
    ]})
    assert n == 4
    assert (wt / "a.py").read_text() == "x = 10\ny = 20\n"
    assert (wt / "sub/new.py").read_text() == "z = 31\n"


def test_sequential_match_uses_intermediate_state(wt):
    apply(wt, {"edits": [
        {"path": "a.py", "old": "x = 1", "new": "x = 5"},
        {"path": "a.py", "old": "x = 5\ny = 2", "new": "x = 6\ny = 2"},
    ]})
    assert (wt / "a.py").read_text() == "x = 6\ny = 2\n"


def test_file_directory_conflicts_rejected_before_writing(wt):
    (wt / "pkg").mkdir()
    with pytest.raises(EditError, match="directory"):
        apply(wt, {"edits": [
            {"path": "a.py", "old": "x = 1", "new": "x = 2"},
            {"path": "pkg", "content": "nope\n"},
        ]})
    assert (wt / "a.py").read_text() == "x = 1\ny = 2\n"

    with pytest.raises(EditError, match="parent|not a directory|conflict"):
        apply(wt, {"edits": [
            {"path": "a.py", "old": "x = 1", "new": "x = 2"},
            {"path": "a.py/nested.py", "content": "nope\n"},
        ]})
    assert (wt / "a.py").read_text() == "x = 1\ny = 2\n"

    with pytest.raises(EditError, match="conflict"):
        apply(wt, {"edits": [
            {"path": "foo", "content": "file\n"},
            {"path": "foo/bar.py", "content": "nested\n"},
        ]})
    assert not (wt / "foo").exists()


def test_multifile_write_failure_rolls_back(wt, monkeypatch):
    f1 = wt / "a.py"
    os.chmod(f1, 0o755)
    unrelated = wt / "unrelated.txt"
    unrelated.write_text("keep me dirty\n", encoding="utf-8")
    real_replace = os.replace
    calls = {"n": 0}

    def failing_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk full on second file")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    staged = stage_edits(wt, {"edits": [
        {"path": "a.py", "old": "x = 1", "new": "x = 999"},
        {"path": "new_dir/b.py", "content": "b = 2\n"},
    ]}, ALL + ("new_dir/b.py",))
    with pytest.raises(OSError, match="simulated disk full"):
        write_staged(staged)
    assert calls["n"] == 3
    assert f1.read_text() == "x = 1\ny = 2\n"
    assert stat.S_IMODE(f1.stat().st_mode) == 0o755
    assert not (wt / "new_dir").exists()
    assert unrelated.read_text() == "keep me dirty\n"
    assert sorted(p.name for p in wt.iterdir()) == ["a.py", "unrelated.txt"]


def test_rollback_failure_is_surfaced_explicitly(wt, monkeypatch):
    (wt / "b.py").write_text("b = 1\n", encoding="utf-8")
    real_replace = os.replace
    calls = {"n": 0}

    def fail_second_and_rollback(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("write failure on b.py")
        if calls["n"] >= 3:
            raise OSError("rollback replace failed")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second_and_rollback)
    staged = stage_edits(wt, {"edits": [
        {"path": "a.py", "old": "x = 1", "new": "x = 2"},
        {"path": "b.py", "old": "b = 1", "new": "b = 2"},
    ]}, ALL)
    with pytest.raises(OSError, match="rollback"):
        write_staged(staged)


@pytest.mark.parametrize("bad_path", ["", "   ", ".", "./", "./.", "a/..", ".git", ".git/config", "sub/.git/x",
                                      "../x.py", "/etc/passwd"])
def test_malformed_paths_rejected(wt, bad_path):
    with pytest.raises(EditError):
        apply(wt, {"edits": [{"path": bad_path, "content": "x\n"}]}, allowed=ALL + (bad_path,))


@pytest.mark.parametrize("bad", [[], ["../x.py"], ["/abs.py"], [".git/config"], [""]])
def test_allowlist_validation(wt, bad):
    with pytest.raises(EditError):
        normalize_allowlist(wt, bad)


def test_allowlist_normalizes(wt):
    assert normalize_allowlist(wt, ["./a.py", "pkg\\mod.py", "a.py"]) == ("a.py", "pkg/mod.py")


def test_render_patch_for_modified_and_new_files(wt):
    staged = stage_edits(wt, {"edits": [
        {"path": "a.py", "old": "x = 1", "new": "x = 2"},
        {"path": "new_file.py", "content": "n = 1\n"},
    ]}, ALL)
    patch = render_patch(staged)
    assert "--- a/a.py\n+++ b/a.py\n" in patch
    assert "-x = 1\n+x = 2\n" in patch
    assert "--- /dev/null\n+++ b/new_file.py\n" in patch
    assert (wt / "a.py").read_text() == "x = 1\ny = 2\n"


@pytest.mark.parametrize("text,ok", [
    ('{"edits": []}', True),
    (FENCE + 'json\n{"edits": []}\n' + FENCE, True),
    ('Here you go:\n{"edits": []}\nDone.', True),
    ("no json here", False),
    ("[1, 2]", False),
    ("", False),
])
def test_extract_json_object(text, ok):
    assert (extract_json_object(text) is not None) is ok
