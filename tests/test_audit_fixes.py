"""Red-first regression tests for the v0.1.0 audit findings."""
from __future__ import annotations

import http.server
import json
import os
import stat
import subprocess
import threading
from pathlib import Path

import pytest
from conftest import git, init_repo

from hephaestus.cli import main

FIX = {"edits": [{"path": "calc.py", "old": "    return a - b", "new": "    return a + b"}]}
ORIG = "def add(a, b):\n    return a - b\n\n\ndef double(x):\n    return x * 2\n"


def write_edits(tmp_path: Path, payload: dict) -> str:
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def apply_args(repo: Path, edits: str, *extra: str, allow=("calc.py",)) -> list[str]:
    return ["apply", "--repo", str(repo), "--edits", edits, "--allow", *allow, *extra]


def edit_args(repo: Path, url: str, *extra: str, allow=("calc.py",)) -> list[str]:
    return ["edit", "--repo", str(repo), "--goal", "make add() add", "--allow", *allow,
            "--model-url", url, "--model", "fake-model", *extra]


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


class CallbackModel:
    """Minimal local Ollama fake that runs a side-effect callback during inference."""

    def __init__(self, reply: dict, on_request):
        outer = self
        self.on_request = on_request

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                outer.on_request()
                payload = json.dumps({
                    "message": {"content": json.dumps(reply)},
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------- 1. Index rollback on commit failure

def test_failed_commit_restores_index_files_and_mode(tmp_path):
    repo = init_repo(tmp_path / "repo", {"a.txt": "old\n"})
    a_file = repo / "a.txt"
    a_file.chmod(0o755)
    git(repo, "add", "a.txt")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "chmod")
    orig_mode = stat.S_IMODE(a_file.stat().st_mode)
    base = git(repo, "rev-parse", "HEAD")

    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)

    edits = write_edits(tmp_path, {"edits": [
        {"path": "a.txt", "old": "old", "new": "new"},
        {"path": "sub/new.txt", "content": "fresh\n"},
    ]})
    rc = main(apply_args(repo, edits, allow=("a.txt", "sub/new.txt")))
    assert rc == 2
    assert git(repo, "rev-parse", "HEAD") == base
    assert a_file.read_bytes() == b"old\n"
    assert stat.S_IMODE(a_file.stat().st_mode) == orig_mode
    assert not (repo / "sub" / "new.txt").exists()
    assert not (repo / "sub").exists()
    assert git(repo, "diff", "--cached", "--name-status") == ""
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


# ---------------------------------------------------------------- 2. --patch-out failure honesty

@pytest.mark.parametrize("extra", [[], ["--no-commit"]])
def test_patch_out_missing_parent_dir_does_not_mutate_repo(repo, tmp_path, capsys, extra):
    base = git(repo, "rev-parse", "HEAD")
    bad_patch = tmp_path / "nonexistent-subdir" / "out.patch"
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--patch-out", str(bad_patch), "--json", *extra))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert data["edits_applied"] == 0
    assert data["commit_sha"] is None
    assert data["patch_out"] is None
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_patch_out_late_replace_failure_after_commit_reports_honestly(repo, tmp_path, capsys, monkeypatch):
    patch = tmp_path / "out.patch"
    real_replace = os.replace

    def fail_patch_replace(src, dst):
        if Path(dst).resolve() == patch.resolve():
            raise OSError("simulated patch export failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_patch_replace)
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--patch-out", str(patch), "--json"))
    assert rc == 2
    data = receipt(capsys)
    head = git(repo, "rev-parse", "HEAD")
    assert data["status"] != "rejected"
    assert data["commit_sha"] == head
    assert data["edits_applied"] == 1
    assert data["files_changed"] == ["calc.py"]
    assert data["patch_out"] is None
    assert "patch" in data["detail"].lower()


# ---------------------------------------------------------------- 3. --patch-out path safety

def test_patch_out_inside_repo_refused_even_in_dry_run(repo, tmp_path, capsys):
    target = repo / "util.py"
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(target), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_patch_out_inside_git_dir_refused(repo, tmp_path):
    target = repo / ".git" / "hooks" / "evil.patch"
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(target)))
    assert rc == 2
    assert not target.exists()


def test_patch_out_symlink_refused(repo, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("KEEP\n", encoding="utf-8")
    link = tmp_path / "out.patch"
    link.symlink_to(outside)
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(link)))
    assert rc == 2
    assert outside.read_text(encoding="utf-8") == "KEEP\n"

    repo_link = tmp_path / "repo-link"
    repo_link.symlink_to(repo)
    rc2 = main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(repo_link / "util.py")))
    assert rc2 == 2
    assert (repo / "util.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_dry_run_receipt_notes_patch_out_written(repo, tmp_path, capsys):
    patch = tmp_path / "preview.patch"
    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(patch), "--json"))
    assert rc == 0
    data = receipt(capsys)
    assert data["status"] == "dry_run"
    assert data["patch_out"] == str(patch)
    assert "nothing written" not in data["detail"].lower()
    assert "patch" in data["detail"].lower()


# ---------------------------------------------------------------- 4. Git hook widening commit scope

def test_hook_staging_extra_file_is_rejected_and_rolled_back(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        "echo 'VALUE = 999' > util.py\n"
        "git add util.py\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)

    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--json"))
    assert rc == 2
    data = receipt(capsys)
    # util.py is outside the plan: its hook-written bytes are left alone and reported as residual.
    assert data["status"] == "incomplete_rollback"
    assert data["commit_sha"] is None
    assert "util.py" in data["detail"]
    assert "util.py" in data["residual_paths"]
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert (repo / "util.py").read_text(encoding="utf-8") == "VALUE = 999\n"
    assert git(repo, "diff", "--cached", "--name-only") == ""


def test_hook_mutating_allowed_file_content_is_rejected_and_rolled_back(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        "echo '# hook mutation' >> calc.py\n"
        "git add calc.py\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)

    rc = main(apply_args(repo, write_edits(tmp_path, FIX), "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert data["commit_sha"] is None
    assert "hook" in data["detail"].lower()
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


# ---------------------------------------------------------------- 5. Invalid Unicode / temp-file cleanup

def test_unpaired_surrogate_rejects_cleanly_with_no_leftover_dirs_or_tmps(repo, tmp_path, capsys):
    edits_path = tmp_path / "surrogate.json"
    edits_path.write_text(
        '{"edits": [{"path": "dir1/new.txt", "content": "ok\\n"}, {"path": "dir2/invalid.txt", "content": "\\ud800"}]}',
        encoding="utf-8",
    )
    rc = main(apply_args(repo, str(edits_path), "--json", allow=("dir1/new.txt", "dir2/invalid.txt")))
    assert rc == 1
    data = receipt(capsys)
    assert data["status"] == "rejected"
    assert not (repo / "dir1").exists()
    assert not (repo / "dir2").exists()
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


# ---------------------------------------------------------------- 6. Worktree identity rechecked after inference

def test_concurrent_worktree_edit_during_inference_refused(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")

    def tamper():
        with (repo / "calc.py").open("a", encoding="utf-8") as fh:
            fh.write("# concurrent edit\n")

    with CallbackModel(FIX, tamper) as srv:
        rc = main(edit_args(repo, srv.url, "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert data["commit_sha"] is None
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG + "# concurrent edit\n"


def test_concurrent_head_advance_during_inference_refused(repo, tmp_path, capsys):
    def advance():
        (repo / "other.txt").write_text("concurrent\n", encoding="utf-8")
        git(repo, "add", "other.txt")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "concurrent")

    with CallbackModel(FIX, advance) as srv:
        rc = main(edit_args(repo, srv.url, "--json"))
    assert rc == 2
    data = receipt(capsys)
    assert data["status"] == "error"
    assert data["commit_sha"] is None
    assert (repo / "calc.py").read_text(encoding="utf-8") == ORIG
    assert git(repo, "log", "-1", "--format=%s") == "concurrent"


# ---------------------------------------------------------------- 7. Patch round-trip & NUL boundary

@pytest.mark.parametrize("rel,orig_bytes,edit_item,expected_bytes", [
    ("a.txt", b"old\rsecond\n", {"path": "a.txt", "old": "old", "new": "new"}, b"new\rsecond\n"),
    ("u.txt", "old\u2028second\n".encode(), {"path": "u.txt", "old": "old", "new": "new"}, "new\u2028second\n".encode()),
    ("crlf.txt", b"old\r\nsecond\r\n", {"path": "crlf.txt", "old": "old", "new": "new"}, b"new\r\nsecond\r\n"),
    ("noeol.txt", b"old", {"path": "noeol.txt", "old": "old", "new": "new"}, b"new"),
    ("dir with space/a b.txt", b"old\n", {"path": "dir with space/a b.txt", "old": "old", "new": "new"}, b"new\n"),
    ("fresh.txt", None, {"path": "fresh.txt", "content": "line1\rrest\nline2\u2028end\n"}, "line1\rrest\nline2\u2028end\n".encode()),
])
def test_patch_out_git_apply_roundtrip(tmp_path, rel, orig_bytes, edit_item, expected_bytes):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    if orig_bytes is not None:
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(orig_bytes)
    else:
        (repo_dir / "seed.txt").write_text("seed\n", encoding="utf-8")
    git(repo_dir, "init", "-q")
    git(repo_dir, "add", "-A")
    git(repo_dir, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")

    patch = tmp_path / "out.patch"
    edits = write_edits(tmp_path, {"edits": [edit_item]})
    rc = main(apply_args(repo_dir, edits, "--dry-run", "--patch-out", str(patch), allow=(rel,)))
    assert rc == 0

    chk = subprocess.run(["git", "-C", str(repo_dir), "apply", "--check", str(patch)], check=False, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr
    subprocess.run(["git", "-C", str(repo_dir), "apply", str(patch)], check=True)
    assert (repo_dir / rel).read_bytes() == expected_bytes


def test_apply_rejects_nul_bytes_in_existing_and_new_files(tmp_path, capsys):
    repo = init_repo(tmp_path / "repo", {"ok.txt": "hello\n"})
    (repo / "bin.txt").write_bytes(b"hello\x00world\n")
    git(repo, "add", "bin.txt")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "bin")

    # Existing file with NUL
    e1 = write_edits(tmp_path, {"edits": [{"path": "bin.txt", "old": "hello", "new": "hi"}]})
    assert main(apply_args(repo, e1, "--json", allow=("bin.txt",))) == 1
    assert receipt(capsys)["status"] == "rejected"

    # New file with NUL
    e2 = write_edits(tmp_path, {"edits": [{"path": "new.txt", "content": "a\x00b\n"}]})
    assert main(apply_args(repo, e2, "--json", allow=("new.txt",))) == 1
    assert receipt(capsys)["status"] == "rejected"

    # Replacement introducing NUL
    e3 = write_edits(tmp_path, {"edits": [{"path": "ok.txt", "old": "hello", "new": "he\x00llo"}]})
    assert main(apply_args(repo, e3, "--json", allow=("ok.txt",))) == 1
    assert receipt(capsys)["status"] == "rejected"
