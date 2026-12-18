"""Red-first regression tests for the follow-up audit: unborn-HEAD and residual hook side effects."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from conftest import git, init_repo

from hephaestus.cli import main


def write_edits(tmp_path: Path, payload: dict) -> str:
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def apply_args(repo: Path, edits: str, *extra: str, allow=("a.txt",)) -> list[str]:
    return ["apply", "--repo", str(repo), "--edits", edits, "--allow", *allow, *extra]


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def hook(repo: Path, body: str) -> None:
    path = repo / ".git" / "hooks" / "pre-commit"
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def head_or_none(repo: Path) -> str | None:
    res = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", "HEAD"],
                         capture_output=True, text=True, check=False)
    return res.stdout.strip() or None


def status(repo: Path) -> str:
    return git(repo, "status", "--porcelain", "--untracked-files=all")


def unborn_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q")
    return path


CREATE_A = {"edits": [{"path": "a.txt", "content": "new\n"}]}
EDIT_A = {"edits": [{"path": "a.txt", "old": "old", "new": "new"}]}


# ---------------------------------------------------------------- 1. Unborn HEAD

def test_successful_initial_commit_on_unborn_head(tmp_path, capsys):
    repo = unborn_repo(tmp_path / "repo")
    rc = main(apply_args(repo, write_edits(tmp_path, CREATE_A), "--json"))
    assert rc == 0
    data = receipt(capsys)
    head = head_or_none(repo)
    assert head is not None
    assert data["status"] == "applied"
    assert data["commit_sha"] == head
    assert data["files_changed"] == ["a.txt"]
    assert (repo / "a.txt").read_bytes() == b"new\n"
    assert git(repo, "rev-list", "--count", "HEAD") == "1"
    assert status(repo) == ""


def test_divergent_initial_commit_on_unborn_head_rolls_back_and_reports_residual(tmp_path, capsys):
    repo = unborn_repo(tmp_path / "repo")
    hook(repo, "echo hook > b.txt\ngit add b.txt\n")
    rc = main(apply_args(repo, write_edits(tmp_path, CREATE_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert head_or_none(repo) is None
    assert not (repo / "a.txt").exists()
    assert git(repo, "diff", "--cached", "--name-only") == ""
    assert git(repo, "ls-files") == ""
    # The hook's file is outside the plan and is not destructively deleted.
    assert (repo / "b.txt").read_bytes() == b"hook\n"
    assert data["status"] == "incomplete_rollback"
    assert data["commit_sha"] is None
    assert "b.txt" in data["residual_paths"]
    assert "incomplete" in data["detail"].lower()
    assert "b.txt" in data["detail"]


def test_divergent_initial_commit_never_hides_landed_commit(tmp_path, capsys, monkeypatch):
    """If HEAD cannot be returned to unborn, the receipt must report the landed commit."""
    repo = unborn_repo(tmp_path / "repo")
    hook(repo, "echo hook > b.txt\ngit add b.txt\n")
    from hephaestus import gitutil
    real_git = gitutil.git

    def refuse_ref_delete(root, *args, **kw):
        if args[:2] == ("update-ref", "-d"):
            return subprocess.CompletedProcess(args, 1, "", "simulated ref failure")
        return real_git(root, *args, **kw)

    monkeypatch.setattr(gitutil, "git", refuse_ref_delete)
    rc = main(apply_args(repo, write_edits(tmp_path, CREATE_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    head = head_or_none(repo)
    assert head is not None
    assert data["status"] == "incomplete_rollback"
    assert data["commit_sha"] == head
    assert "incomplete" in data["detail"].lower()


# ---------------------------------------------------------------- 2. Residual hook side effects

def test_failing_hook_modifying_unrelated_file_reports_incomplete_rollback(tmp_path, capsys):
    repo = init_repo(tmp_path / "repo", {"a.txt": "old\n", "b.txt": "keep\n"})
    base = git(repo, "rev-parse", "HEAD")
    hook(repo, "echo hook > b.txt\ngit add b.txt\nexit 1\n")
    rc = main(apply_args(repo, write_edits(tmp_path, EDIT_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "a.txt").read_bytes() == b"old\n"
    assert (repo / "b.txt").read_bytes() == b"hook\n"
    assert data["status"] == "incomplete_rollback"
    assert data["commit_sha"] is None
    assert "b.txt" in data["residual_paths"]
    assert "a.txt" not in data["residual_paths"]
    assert "incomplete" in data["detail"].lower()
    assert "b.txt" in data["detail"]
    assert "rolled back to" not in data["detail"].lower()


def test_passing_hook_creating_untracked_file_reports_incomplete_rollback(tmp_path, capsys):
    repo = init_repo(tmp_path / "repo", {"a.txt": "old\n", "b.txt": "keep\n"})
    base = git(repo, "rev-parse", "HEAD")
    hook(repo, "echo hook > b.txt.new\n")
    rc = main(apply_args(repo, write_edits(tmp_path, EDIT_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "a.txt").read_bytes() == b"old\n"
    assert (repo / "b.txt.new").read_bytes() == b"hook\n"
    assert data["status"] == "incomplete_rollback"
    assert data["commit_sha"] is None
    assert "b.txt.new" in data["residual_paths"]
    assert "incomplete" in data["detail"].lower()
    assert "b.txt.new" in data["detail"]
    assert "rolled back to" not in data["detail"].lower()


def test_hook_committing_unrelated_new_file_is_not_deleted_by_rollback(tmp_path, capsys):
    repo = init_repo(tmp_path / "repo", {"a.txt": "old\n", "b.txt": "keep\n"})
    base = git(repo, "rev-parse", "HEAD")
    hook(repo, "echo hook > c.txt\ngit add c.txt\n")
    rc = main(apply_args(repo, write_edits(tmp_path, EDIT_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "a.txt").read_bytes() == b"old\n"
    assert (repo / "c.txt").read_bytes() == b"hook\n"
    assert data["status"] == "incomplete_rollback"
    assert "c.txt" in data["residual_paths"]


def test_clean_failing_hook_still_reports_complete_rollback_as_error(tmp_path, capsys):
    repo = init_repo(tmp_path / "repo", {"a.txt": "old\n"})
    base = git(repo, "rev-parse", "HEAD")
    hook(repo, "exit 1\n")
    rc = main(apply_args(repo, write_edits(tmp_path, EDIT_A), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert git(repo, "rev-parse", "HEAD") == base
    assert status(repo) == ""
