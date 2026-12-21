"""Regression tests for NUL goals, file modes, FIFO inputs, and .git path aliases."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import git, init_repo

from hephaestus import edits, gitutil
from hephaestus.cli import MAX_GOAL_BYTES, main

FIX = {"edits": [{"path": "calc.py", "old": "    return a - b", "new": "    return a + b"}]}
ORIG = "def add(a, b):\n    return a - b\n\n\ndef double(x):\n    return x * 2\n"


def write_edits(tmp_path: Path, payload: dict) -> str:
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def apply_args(repo: Path, edits_path: str, *extra: str, allow=("calc.py",)) -> list[str]:
    return ["apply", "--repo", str(repo), "--edits", edits_path, "--allow", *allow, *extra]


def edit_args(repo: Path, *extra: str, allow=("calc.py",), goal: str | None = "make add() add") -> list[str]:
    args = ["edit", "--repo", str(repo), "--allow", *allow,
            "--model-url", "http://127.0.0.1:9", "--model", "fake-model"]
    if goal is not None:
        args.extend(["--goal", goal])
    args.extend(extra)
    return args


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def expected_create_mode() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def run_cli(args: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hephaestus", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
    )


# ---------------------------------------------------------------- 1. NUL / size in inline --goal


def test_inline_edit_goal_rejects_nul_before_model_or_write(repo, capsys):
    base = git(repo, "rev-parse", "HEAD")
    rc = main(edit_args(repo, "--json", goal="fix\x00add"))
    data = receipt(capsys)
    assert rc == 2
    assert data["status"] == "error"
    assert "NUL" in data["detail"]
    assert data["edits_applied"] == 0
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "rev-parse", "HEAD") == base
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "diff", "--cached", "--name-only") == ""


def test_inline_edit_goal_rejects_oversize(repo, capsys):
    rc = main(edit_args(repo, "--json", goal="x" * (MAX_GOAL_BYTES + 1)))
    data = receipt(capsys)
    assert rc == 2
    assert "size limit" in data["detail"]
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain") == ""


def test_apply_goal_rejects_nul_before_write(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--goal", "apply\x00edits", "--json"))
    data = receipt(capsys)
    assert rc == 2
    assert data["status"] == "error"
    assert "NUL" in data["detail"]
    assert data["edits_applied"] == 0
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "rev-parse", "HEAD") == base
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "diff", "--cached", "--name-only") == ""


def test_apply_goal_rejects_oversize(repo, tmp_path, capsys):
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--goal", "y" * (MAX_GOAL_BYTES + 1), "--json"))
    data = receipt(capsys)
    assert rc == 2
    assert "size limit" in data["detail"]
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain") == ""


def test_commit_valueerror_rolls_back_staged_edits(repo, tmp_path, monkeypatch, capsys):
    base = git(repo, "rev-parse", "HEAD")
    real_git = gitutil.git

    def boom(repo_path, *args, **kwargs):
        if "commit" in args:
            raise ValueError("embedded null byte")
        return real_git(repo_path, *args, **kwargs)

    monkeypatch.setattr(gitutil, "git", boom)
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--json"))
    data = receipt(capsys)
    assert rc == 2
    assert data["status"] == "error"
    assert data["edits_applied"] == 0
    assert data["files_changed"] == []
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "rev-parse", "HEAD") == base
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "diff", "--cached", "--name-only") == ""


# ---------------------------------------------------------------- 2. created file and --patch-out modes


def test_new_file_gets_umask_default_mode(repo, tmp_path):
    old = os.umask(0o027)
    try:
        edits_path = write_edits(tmp_path, {"edits": [{"path": "pkg/new.py", "content": "NEW = 1\n"}]})
        assert main(apply_args(repo, edits_path, "--no-commit", allow=("pkg/new.py",))) == 0
        created = repo / "pkg" / "new.py"
        assert created.read_text(encoding="utf-8") == "NEW = 1\n"
        assert stat.S_IMODE(created.stat().st_mode) == (0o666 & ~0o027)
    finally:
        os.umask(old)


def test_patch_out_new_file_gets_umask_default_mode(repo, tmp_path):
    old = os.umask(0o027)
    try:
        patch = tmp_path / "new.patch"
        assert main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(patch))) == 0
        assert patch.is_file()
        assert stat.S_IMODE(patch.stat().st_mode) == (0o666 & ~0o027)
    finally:
        os.umask(old)


def test_patch_out_overwrite_preserves_existing_mode(repo, tmp_path):
    patch = tmp_path / "existing.patch"
    patch.write_text("old patch\n", encoding="utf-8")
    os.chmod(patch, 0o644)
    old = os.umask(0o077)
    try:
        assert main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(patch))) == 0
        assert "-    return a - b\n+    return a + b\n" in patch.read_text(encoding="utf-8")
        assert stat.S_IMODE(patch.stat().st_mode) == 0o644
    finally:
        os.umask(old)


# ---------------------------------------------------------------- 3. FIFO rejection


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs require os.mkfifo")
def test_goal_file_fifo_rejected_without_hanging(repo, tmp_path):
    fifo = tmp_path / "goal.fifo"
    os.mkfifo(fifo)
    result = run_cli(edit_args(repo, "--goal-file", str(fifo), goal=None))
    assert result.returncode == 2
    combined = result.stdout + result.stderr
    assert "regular file" in combined
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs require os.mkfifo")
def test_edits_fifo_rejected_without_hanging(repo, tmp_path):
    fifo = tmp_path / "edits.fifo"
    os.mkfifo(fifo)
    result = run_cli(apply_args(repo, str(fifo)))
    assert result.returncode == 2
    combined = result.stdout + result.stderr
    assert "regular file" in combined
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain") == ""


# ---------------------------------------------------------------- 4. case-insensitive .git paths


@pytest.mark.parametrize("bad", [
    ".GIT/hooks/pre-commit",
    ".Git/config",
    ".git./config",
    "git~1/config",
    ".git~1/HEAD",
    "sub/.GIT/x",
])
def test_allow_rejects_git_path_aliases(repo, tmp_path, bad):
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), allow=(bad,)))
    assert rc == 2
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("bad", [
    ".GIT/config",
    ".git./hooks/pre-commit",
    "git~1/config",
])
def test_edit_path_rejects_git_aliases(tmp_path, bad):
    root = init_repo(tmp_path / "wt", {"ok.py": "x = 1\n"})
    with pytest.raises(edits.EditError, match=r"\.git"):
        edits.stage_edits(root, {"edits": [{"path": bad, "content": "x\n"}]}, (bad, "ok.py"))
    assert (root / "ok.py").read_text(encoding="utf-8") == "x = 1\n"


def test_is_git_metadata_part_aliases():
    assert edits.is_git_metadata_part(".git")
    assert edits.is_git_metadata_part(".GIT")
    assert edits.is_git_metadata_part(".git.")
    assert edits.is_git_metadata_part(".git ")
    assert edits.is_git_metadata_part("git~1")
    assert edits.is_git_metadata_part("GIT~1")
    assert not edits.is_git_metadata_part("git")
    assert not edits.is_git_metadata_part("gitignore")
    assert not edits.is_git_metadata_part(".gitignore")
