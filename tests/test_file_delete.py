"""Tests for safe file deletion edits, patch rendering, commit verification, and rollback."""
from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
from conftest import git, init_repo

from hephaestus import cli, edits, prompt

# ---------------------------------------------------------------- schema & safety validation

def test_stage_delete_uid_sidecar_and_apply(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    uid = wt / "tests" / "orphan.txt.uid"
    uid.parent.mkdir(parents=True)
    uid.write_text("uid://example123\n", encoding="utf-8")

    staged = edits.stage_edits(
        wt,
        {"edits": [{"path": "tests/orphan.txt.uid", "delete": True}]},
        ["tests/orphan.txt.uid"],
    )
    assert staged.files_changed() == ["tests/orphan.txt.uid"]
    assert staged.edits == 1

    edits.write_staged(staged)
    assert not uid.exists()


@pytest.mark.parametrize("bad_delete", [False, 0, 1, "true", [], {}])
def test_stage_delete_rejects_non_true_values(tmp_path, bad_delete):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "old.txt").write_text("bye\n", encoding="utf-8")
    with pytest.raises(edits.EditError, match="'delete' must be true"):
        edits.stage_edits(wt, {"edits": [{"path": "old.txt", "delete": bad_delete}]}, ["old.txt"])


@pytest.mark.parametrize("combo", [
    {"path": "old.txt", "delete": True, "content": "x"},
    {"path": "old.txt", "delete": True, "old": "bye", "new": ""},
    {"path": "old.txt", "delete": True, "old": "bye"},
    {"path": "old.txt", "delete": True, "new": ""},
])
def test_stage_delete_rejects_ambiguous_combinations(tmp_path, combo):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "old.txt").write_text("bye\n", encoding="utf-8")
    with pytest.raises(edits.EditError, match="ambiguous"):
        edits.stage_edits(wt, {"edits": [combo]}, ["old.txt"])


def test_stage_delete_rejects_missing_target(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    with pytest.raises(edits.EditError, match="does not exist"):
        edits.stage_edits(wt, {"edits": [{"path": "missing.txt", "delete": True}]}, ["missing.txt"])


def test_stage_delete_rejects_path_outside_allowlist(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "keep.txt").write_text("keep\n", encoding="utf-8")
    (wt / "other.txt").write_text("other\n", encoding="utf-8")
    with pytest.raises(edits.EditError, match="not in --allow"):
        edits.stage_edits(wt, {"edits": [{"path": "other.txt", "delete": True}]}, ["keep.txt"])


@pytest.mark.parametrize("bad_path", [
    "../outside.txt",
    "/etc/passwd",
    ".git/config",
    ".GIT/config",
    "git~1/config",
])
def test_stage_delete_rejects_unsafe_and_git_paths(tmp_path, bad_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    with pytest.raises(edits.EditError):
        edits.stage_edits(wt, {"edits": [{"path": bad_path, "delete": True}]}, [bad_path])


def test_stage_delete_rejects_directory(tmp_path):
    wt = tmp_path / "wt"
    (wt / "subdir").mkdir(parents=True)
    with pytest.raises(edits.EditError, match="directory"):
        edits.stage_edits(wt, {"edits": [{"path": "subdir", "delete": True}]}, ["subdir"])


def test_stage_delete_rejects_symlink_target_and_parent(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    (wt / "link.txt").symlink_to(outside)
    with pytest.raises(edits.EditError, match="symlink"):
        edits.stage_edits(wt, {"edits": [{"path": "link.txt", "delete": True}]}, ["link.txt"])

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "f.txt").write_text("secret\n", encoding="utf-8")
    (wt / "dirlink").symlink_to(outside_dir)
    with pytest.raises(edits.EditError, match="symlink"):
        edits.stage_edits(wt, {"edits": [{"path": "dirlink/f.txt", "delete": True}]}, ["dirlink/f.txt"])
    assert outside.exists()
    assert (outside_dir / "f.txt").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX mkfifo")
def test_stage_rejects_fifo_for_delete_and_old_new(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    fifo = wt / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(edits.EditError, match="not a regular file"):
        edits.stage_edits(wt, {"edits": [{"path": "pipe", "delete": True}]}, ["pipe"])
    with pytest.raises(edits.EditError, match="not a regular file"):
        edits.stage_edits(wt, {"edits": [{"path": "pipe", "old": "a", "new": "b"}]}, ["pipe"])


def test_stage_delete_ordering_and_duplicate_conflicts(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "a.txt").write_text("hello\n", encoding="utf-8")

    # Duplicate delete
    with pytest.raises(edits.EditError, match="duplicate delete"):
        edits.stage_edits(wt, {"edits": [
            {"path": "a.txt", "delete": True},
            {"path": "a.txt", "delete": True},
        ]}, ["a.txt"])

    # Delete then content (recreate bypass attempt)
    with pytest.raises(edits.EditError, match="after deleting"):
        edits.stage_edits(wt, {"edits": [
            {"path": "a.txt", "delete": True},
            {"path": "a.txt", "content": "rewritten\n"},
        ]}, ["a.txt"])

    # Delete then old/new
    with pytest.raises(edits.EditError, match="after deleting"):
        edits.stage_edits(wt, {"edits": [
            {"path": "a.txt", "delete": True},
            {"path": "a.txt", "old": "hello", "new": "world"},
        ]}, ["a.txt"])

    # Modify then delete
    with pytest.raises(edits.EditError, match="after modifying"):
        edits.stage_edits(wt, {"edits": [
            {"path": "a.txt", "old": "hello", "new": "world"},
            {"path": "a.txt", "delete": True},
        ]}, ["a.txt"])

    # Create then delete
    with pytest.raises(edits.EditError, match="after modifying"):
        edits.stage_edits(wt, {"edits": [
            {"path": "new.txt", "content": "hi\n"},
            {"path": "new.txt", "delete": True},
        ]}, ["new.txt"])

    # File/directory conflict: delete file 'a.txt' while creating 'a.txt/child.txt'
    with pytest.raises(edits.EditError, match="conflict"):
        edits.stage_edits(wt, {"edits": [
            {"path": "a.txt", "delete": True},
            {"path": "a.txt/child.txt", "content": "hi\n"},
        ]}, ["a.txt", "a.txt/child.txt"])


def test_stage_delete_empty_binary_and_executable_files(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    empty = wt / "empty.txt"
    empty.write_bytes(b"")
    binary = wt / "bin.dat"
    binary.write_bytes(b"\x00\x01\x02\xff")
    exe = wt / "run.sh"
    exe.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    exe.chmod(0o755)

    staged = edits.stage_edits(wt, {"edits": [
        {"path": "empty.txt", "delete": True},
        {"path": "bin.dat", "delete": True},
        {"path": "run.sh", "delete": True},
    ]}, ["empty.txt", "bin.dat", "run.sh"])

    edits.write_staged(staged)
    assert not empty.exists()
    assert not binary.exists()
    assert not exe.exists()

    # Restore preserves exact bytes and executable mode
    failed = edits.restore_originals(staged)
    assert failed == []
    assert empty.read_bytes() == b""
    assert binary.read_bytes() == b"\x00\x01\x02\xff"
    assert stat.S_IMODE(exe.stat().st_mode) == 0o755


# ---------------------------------------------------------------- patch rendering & git apply round-trip

@pytest.mark.parametrize("rel,orig_bytes,mode", [
    ("tests/orphan.txt.uid", b"uid://abc123\n", 0o644),
    ("sub/space file.txt", b"line 1\nline 2\n", 0o644),
    ("empty.txt", b"", 0o644),
    ("scripts/tool.sh", b"#!/bin/sh\nexit 0\n", 0o755),
])
def test_render_patch_delete_roundtrips_with_git_apply(tmp_path, rel, orig_bytes, mode):
    repo_dir = init_repo(tmp_path / "repo", {"keep.txt": "keep\n"})
    target = repo_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(orig_bytes)
    target.chmod(mode)
    git(repo_dir, "add", "-A")
    git(repo_dir, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "add target")

    staged = edits.stage_edits(repo_dir, {"edits": [{"path": rel, "delete": True}]}, [rel])
    patch = edits.render_patch(staged)
    assert f"diff --git a/{rel} b/{rel}" in patch
    assert f"deleted file mode 10{mode:04o}" in patch
    assert "index " not in patch

    patch_file = tmp_path / "delete.patch"
    patch_file.write_text(patch, encoding="utf-8")
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--check", str(patch_file)],
        check=False, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    subprocess.run(["git", "-C", str(repo_dir), "apply", str(patch_file)], check=True)
    assert not target.exists()


# ---------------------------------------------------------------- atomic rollback on partial write failure

def test_write_staged_rolls_back_deleted_files_on_failure(tmp_path, monkeypatch):
    wt = tmp_path / "wt"
    wt.mkdir()
    del1 = wt / "del1.txt"
    del2 = wt / "del2.txt"
    del1.write_text("first\n", encoding="utf-8")
    del1.chmod(0o755)
    del2.write_text("second\n", encoding="utf-8")

    staged = edits.stage_edits(wt, {"edits": [
        {"path": "created.txt", "content": "new\n"},
        {"path": "del1.txt", "delete": True},
        {"path": "del2.txt", "delete": True},
    ]}, ["created.txt", "del1.txt", "del2.txt"])

    orig_unlink = Path.unlink

    def flaky_unlink(self, *args, **kwargs):
        if self == del2:
            raise OSError("simulated unlink failure")
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with pytest.raises(OSError, match="simulated unlink failure"):
        edits.write_staged(staged)

    assert not (wt / "created.txt").exists()
    assert del1.read_text(encoding="utf-8") == "first\n"
    assert stat.S_IMODE(del1.stat().st_mode) == 0o755
    assert del2.read_text(encoding="utf-8") == "second\n"


# ---------------------------------------------------------------- CLI apply, commit, verify, hooks & edit

def test_cli_apply_delete_and_mixed_batch_commits_cleanly(tmp_path, capsys):
    repo_dir = init_repo(tmp_path / "repo", {
        "src/stub.gd": "extends Node\n",
        "src/stub.gd.uid": "uid://stub123\n",
        "src/app.py": "VAL = 1\n",
    })
    edits_file = tmp_path / "edits.json"
    edits_file.write_text(json.dumps({"edits": [
        {"path": "src/stub.gd", "delete": True},
        {"path": "src/stub.gd.uid", "delete": True},
        {"path": "src/app.py", "old": "VAL = 1", "new": "VAL = 2"},
        {"path": "tests/test_no_stub.py", "content": "def test_ok():\n    assert True\n"},
    ]}), encoding="utf-8")
    patch_out = tmp_path / "out.patch"

    rc = cli.main([
        "apply", "--repo", str(repo_dir),
        "--edits", str(edits_file),
        "--allow", "src/stub.gd", "src/stub.gd.uid", "src/app.py", "tests/test_no_stub.py",
        "--patch-out", str(patch_out),
        "--goal", "remove unused stub and add regression test",
        "--json",
    ])
    data = json.loads(capsys.readouterr().out)
    assert rc == cli.EXIT_OK, data
    assert data["status"] == "applied"
    assert data["edits_applied"] == 4
    assert data["files_changed"] == ["src/app.py", "src/stub.gd", "src/stub.gd.uid", "tests/test_no_stub.py"]
    assert data["commit_sha"] is not None
    assert not (repo_dir / "src/stub.gd").exists()
    assert not (repo_dir / "src/stub.gd.uid").exists()
    assert (repo_dir / "src/app.py").read_text(encoding="utf-8") == "VAL = 2\n"
    assert (repo_dir / "tests/test_no_stub.py").exists()
    assert git(repo_dir, "status", "--porcelain") == ""
    assert patch_out.exists()


def test_cli_apply_delete_dry_run_leaves_repo_unchanged(tmp_path, capsys):
    repo_dir = init_repo(tmp_path / "repo", {"tests/orphan.txt.uid": "uid://orphan\n"})
    edits_file = tmp_path / "edits.json"
    edits_file.write_text(json.dumps({"edits": [{"path": "tests/orphan.txt.uid", "delete": True}]}), encoding="utf-8")
    patch_out = tmp_path / "preview.patch"

    rc = cli.main([
        "apply", "--repo", str(repo_dir),
        "--edits", str(edits_file),
        "--allow", "tests/orphan.txt.uid",
        "--dry-run", "--patch-out", str(patch_out), "--json",
    ])
    data = json.loads(capsys.readouterr().out)
    assert rc == cli.EXIT_OK, data
    assert data["status"] == "dry_run"
    assert (repo_dir / "tests/orphan.txt.uid").exists()
    assert "deleted file mode" in patch_out.read_text(encoding="utf-8")


def test_cli_apply_delete_rolls_back_on_failing_and_tampering_precommit_hook(tmp_path, capsys):
    repo_dir = init_repo(tmp_path / "repo", {"tests/orphan.txt.uid": "uid://orphan\n"})
    base_head = git(repo_dir, "rev-parse", "HEAD")
    hook = repo_dir / ".git" / "hooks" / "pre-commit"

    # 1. Failing pre-commit hook
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    edits_file = tmp_path / "edits.json"
    edits_file.write_text(json.dumps({"edits": [{"path": "tests/orphan.txt.uid", "delete": True}]}), encoding="utf-8")

    rc = cli.main([
        "apply", "--repo", str(repo_dir),
        "--edits", str(edits_file),
        "--allow", "tests/orphan.txt.uid",
        "--json",
    ])
    data = json.loads(capsys.readouterr().out)
    assert rc == cli.EXIT_USAGE
    assert data["status"] == "error"
    assert git(repo_dir, "rev-parse", "HEAD") == base_head
    assert (repo_dir / "tests/orphan.txt.uid").read_text(encoding="utf-8") == "uid://orphan\n"
    assert git(repo_dir, "status", "--porcelain") == ""

    # 2. Tampering pre-commit hook that re-creates the deleted file in the index
    hook.write_text(
        "#!/bin/sh\nprintf 'uid://tampered\\n' > tests/orphan.txt.uid\ngit add tests/orphan.txt.uid\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    rc2 = cli.main([
        "apply", "--repo", str(repo_dir),
        "--edits", str(edits_file),
        "--allow", "tests/orphan.txt.uid",
        "--json",
    ])
    data2 = json.loads(capsys.readouterr().out)
    assert rc2 == cli.EXIT_USAGE
    assert data2["status"] == "error"
    assert git(repo_dir, "rev-parse", "HEAD") == base_head
    assert (repo_dir / "tests/orphan.txt.uid").read_text(encoding="utf-8") == "uid://orphan\n"
    assert git(repo_dir, "status", "--porcelain") == ""


def test_cli_edit_end_to_end_delete_and_prompt_contract(tmp_path, fake_model, capsys):
    repo_dir = init_repo(tmp_path / "repo", {"tests/orphan.txt.uid": "uid://orphan\n"})
    reply = {"edits": [
        {"path": "tests/orphan.txt.uid", "delete": True},
        {"path": "tests/test_absent.py", "content": "from pathlib import Path\n\ndef test_absent():\n    assert not Path('tests/orphan.txt.uid').exists()\n"},
    ]}
    with fake_model(reply) as srv:
        rc = cli.main([
            "edit", "--repo", str(repo_dir),
            "--goal", "Delete tests/orphan.txt.uid and add tests/test_absent.py",
            "--allow", "tests/orphan.txt.uid", "tests/test_absent.py",
            "--model-url", srv.url, "--model", "local-coder", "--json",
        ])
    data = json.loads(capsys.readouterr().out)
    assert rc == cli.EXIT_OK, data
    assert data["status"] == "applied"
    assert not (repo_dir / "tests/orphan.txt.uid").exists()
    assert (repo_dir / "tests/test_absent.py").exists()
    assert git(repo_dir, "status", "--porcelain") == ""

    # Prompt contract exposes delete operation clearly
    assert '"delete": true' in prompt.SYSTEM_PROMPT
    user_msg = srv.requests[0][1]["messages"][1]["content"]
    assert '"delete": true' in user_msg
