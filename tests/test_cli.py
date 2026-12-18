"""CLI behavior for 'hephaestus edit' and 'hephaestus apply', including exit codes."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from conftest import git

from hephaestus.cli import main

FIX = {"edits": [{"path": "calc.py", "old": "    return a - b", "new": "    return a + b"}]}
FIXED = "def add(a, b):\n    return a + b\n\n\ndef double(x):\n    return x * 2\n"
ORIG = "def add(a, b):\n    return a - b\n\n\ndef double(x):\n    return x * 2\n"


def write_edits(tmp_path, payload) -> str:
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def apply_args(repo, edits, *extra, allow=("calc.py",)):
    return ["apply", "--repo", str(repo), "--edits", edits, "--allow", *allow, *extra]


def edit_args(repo, url, *extra, allow=("calc.py",)):
    return ["edit", "--repo", str(repo), "--goal", "make add() add", "--allow", *allow,
            "--model-url", url, "--model", "fake-model", *extra]


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- apply

def test_apply_commits_with_neutral_identity(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD")
    assert main(apply_args(repo, write_edits(tmp_path, FIX), "--goal", "fix add")) == 0
    assert (repo / "calc.py").read_text() == FIXED
    assert git(repo, "rev-parse", "HEAD") != base
    assert git(repo, "log", "-1", "--format=%an <%ae>|%s") == "hephaestus <hephaestus@localhost>|hephaestus: fix add"
    assert git(repo, "status", "--porcelain") == ""


def test_apply_json_receipt(repo, tmp_path, capsys):
    assert main(apply_args(repo, write_edits(tmp_path, FIX), "--json")) == 0
    data = receipt(capsys)
    assert data["status"] == "applied" and data["command"] == "apply"
    assert data["edits_applied"] == 1 and data["files_changed"] == ["calc.py"]
    assert data["commit_sha"] == git(repo, "rev-parse", "HEAD")
    assert data["patch_out"] is None
    assert isinstance(data["metrics"], dict)


def test_apply_no_commit_leaves_changes_uncommitted(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")
    assert main(apply_args(repo, write_edits(tmp_path, FIX), "--no-commit", "--json")) == 0
    data = receipt(capsys)
    assert data["commit_sha"] is None
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "calc.py").read_text() == FIXED
    assert "calc.py" in git(repo, "status", "--porcelain")


def test_apply_dry_run_writes_nothing(repo, tmp_path, capsys):
    base = git(repo, "rev-parse", "HEAD")
    patch = tmp_path / "preview.patch"
    assert main(apply_args(repo, write_edits(tmp_path, FIX), "--dry-run", "--patch-out", str(patch), "--json")) == 0
    data = receipt(capsys)
    assert data["status"] == "dry_run" and data["commit_sha"] is None
    assert data["files_changed"] == ["calc.py"]
    assert (repo / "calc.py").read_text() == ORIG
    assert git(repo, "rev-parse", "HEAD") == base
    assert "-    return a - b\n+    return a + b\n" in patch.read_text()


def test_patch_out_matches_git_diff(repo, tmp_path):
    patch = tmp_path / "change.patch"
    assert main(apply_args(repo, write_edits(tmp_path, FIX), "--no-commit", "--patch-out", str(patch))) == 0
    expected = subprocess.run(["git", "-C", str(repo), "diff"], check=True, capture_output=True, text=True).stdout
    strip_index = lambda text: "".join(l for l in text.splitlines(keepends=True) if not l.startswith("index "))
    assert patch.read_text() == strip_index(expected)
    subprocess.run(["git", "-C", str(repo), "apply", "--check", "-R", str(patch)], check=True)


def test_patch_out_new_file(repo, tmp_path):
    patch = tmp_path / "new.patch"
    edits = write_edits(tmp_path, {"edits": [{"path": "pkg/new.py", "content": "NEW = 1\n"}]})
    assert main(apply_args(repo, edits, "--patch-out", str(patch), allow=("pkg/new.py",))) == 0
    expected = subprocess.run(["git", "-C", str(repo), "show", "--format=", "HEAD"], check=True,
                              capture_output=True, text=True).stdout
    strip_index = lambda text: "".join(l for l in text.splitlines(keepends=True) if not l.startswith("index "))
    assert patch.read_text() == strip_index(expected)


def test_commit_only_includes_edited_files(repo, tmp_path):
    # An ignored/untracked-free clean tree; commit touches only the edited file.
    edits = write_edits(tmp_path, {"edits": [
        {"path": "calc.py", "old": "return a - b", "new": "return a + b"},
        {"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 2"},
    ]})
    assert main(apply_args(repo, edits, allow=("calc.py", "util.py"))) == 0
    changed = git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert sorted(changed) == ["calc.py", "util.py"]


@pytest.mark.parametrize("payload,match", [
    ({"edits": [{"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 2"}]}, "not in --allow"),
    ({"edits": [{"path": "calc.py", "old": "missing", "new": "x"}]}, "matched 0 times"),
    ({"edits": [{"path": "../calc.py", "old": "a", "new": "b"}]}, "unsafe path"),
    ({"edits": [{"path": ".git/config", "content": "x"}]}, ".git"),
    ({"edits": []}, "no edits"),
])
def test_apply_rejections_exit_1(repo, tmp_path, capsys, payload, match):
    base = git(repo, "rev-parse", "HEAD")
    assert main(apply_args(repo, write_edits(tmp_path, payload), "--json")) == 1
    data = receipt(capsys)
    assert data["status"] == "rejected" and match in data["detail"]
    assert git(repo, "rev-parse", "HEAD") == base
    assert git(repo, "status", "--porcelain") == ""


def test_apply_symlink_exit_1(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "link.py").symlink_to(outside)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "link")
    edits = write_edits(tmp_path, {"edits": [{"path": "link.py", "old": "VALUE = 1", "new": "VALUE = 2"}]})
    assert main(apply_args(repo, edits, allow=("link.py",))) == 1
    assert outside.read_text() == "VALUE = 1\n"


def test_apply_write_failure_rolls_back_exit_1(repo, tmp_path, monkeypatch):
    base = git(repo, "rev-parse", "HEAD")
    real_replace = os.replace
    calls = {"n": 0}

    def fail_second(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated write fault")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second)
    edits = write_edits(tmp_path, {"edits": [
        {"path": "calc.py", "old": "return a - b", "new": "return a + b"},
        {"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 2"},
    ]})
    assert main(apply_args(repo, edits, allow=("calc.py", "util.py"))) == 1
    assert (repo / "calc.py").read_text() == ORIG
    assert (repo / "util.py").read_text() == "VALUE = 1\n"
    assert git(repo, "rev-parse", "HEAD") == base


@pytest.mark.parametrize("extra", [
    ["--allow", "../x.py"],
    ["--allow", "/abs.py"],
])
def test_bad_allow_exit_2(repo, tmp_path, extra):
    args = ["apply", "--repo", str(repo), "--edits", write_edits(tmp_path, FIX), *extra]
    assert main(args) == 2


def test_missing_required_args_exit_2(repo):
    assert main(["apply", "--repo", str(repo)]) == 2
    assert main([]) == 2
    assert main(["edit", "--repo", str(repo), "--goal", "g", "--allow", "calc.py"]) == 2


def test_bad_edits_file_exit_2(repo, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(apply_args(repo, str(bad))) == 2
    assert main(apply_args(repo, str(tmp_path / "missing.json"))) == 2


def test_not_a_git_repo_exit_2(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert main(apply_args(plain, write_edits(tmp_path, FIX))) == 2


def test_dirty_tree_exit_2(repo, tmp_path):
    (repo / "util.py").write_text("VALUE = 5\n", encoding="utf-8")
    assert main(apply_args(repo, write_edits(tmp_path, FIX))) == 2
    assert (repo / "calc.py").read_text() == ORIG


def test_commit_failure_restores_files(repo, tmp_path):
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    base = git(repo, "rev-parse", "HEAD")
    edits = write_edits(tmp_path, {"edits": [
        {"path": "calc.py", "old": "return a - b", "new": "return a + b"},
        {"path": "new.py", "content": "N = 1\n"},
    ]})
    assert main(apply_args(repo, edits, allow=("calc.py", "new.py"))) == 2
    assert (repo / "calc.py").read_text() == ORIG
    assert not (repo / "new.py").exists()
    assert git(repo, "rev-parse", "HEAD") == base


# ---------------------------------------------------------------- edit

@pytest.mark.parametrize("openai_shape", [False, True])
def test_edit_end_to_end(repo, fake_model, capsys, openai_shape):
    with fake_model(FIX, openai_shape=openai_shape) as srv:
        url = srv.url + "/v1" if openai_shape else srv.url
        rc = main(edit_args(repo, url, "--json"))
    assert rc == 0
    data = receipt(capsys)
    assert data["status"] == "applied" and data["files_changed"] == ["calc.py"]
    assert data["commit_sha"] == git(repo, "rev-parse", "HEAD")
    assert data["metrics"]["http_status"] == 200
    assert (repo / "calc.py").read_text() == FIXED
    _, body = srv.requests[0]
    user = body["messages"][1]["content"]
    assert "## Goal" in user and "'calc.py'" in user and "return a - b" in user
    assert "laf" not in json.dumps(body).lower()


def test_edit_prompt_lists_missing_allowed_file(repo, fake_model):
    reply = {"edits": [{"path": "tests/test_calc.py", "content": "def test_x():\n    assert True\n"}]}
    with fake_model(reply) as srv:
        assert main(edit_args(repo, srv.url, allow=("tests/test_calc.py",))) == 0
    user = srv.requests[0][1]["messages"][1]["content"]
    assert "do not exist yet" in user
    assert (repo / "tests/test_calc.py").exists()


def test_edit_dry_run(repo, fake_model, capsys):
    with fake_model(FIX) as srv:
        assert main(edit_args(repo, srv.url, "--dry-run", "--json")) == 0
    assert receipt(capsys)["status"] == "dry_run"
    assert (repo / "calc.py").read_text() == ORIG


def test_edit_no_think_ollama(repo, fake_model):
    with fake_model(FIX) as srv:
        assert main(edit_args(repo, srv.url, "--no-think")) == 0
    assert srv.requests[0][1]["think"] is False


def test_edit_no_think_openai_omitted(repo, fake_model):
    with fake_model(FIX, openai_shape=True) as srv:
        assert main(edit_args(repo, srv.url + "/v1", "--no-think")) == 0
    assert "think" not in srv.requests[0][1]


@pytest.mark.parametrize("url", ["http://192.0.2.10:11434", "http://example.com:11434", "http://10.0.0.1:11434",
                                 "http://192.168.0.1:11434", "https://127.0.0.1:11434"])
def test_edit_disallowed_url_exit_2_without_request(repo, url, capsys):
    assert main(edit_args(repo, url, "--json")) == 2
    assert receipt(capsys)["status"] == "error"
    assert (repo / "calc.py").read_text() == ORIG


def test_edit_allow_lan_still_rejects_public_exit_2(repo):
    assert main(edit_args(repo, "http://192.0.2.10:11434", "--allow-lan")) == 2
    assert main(edit_args(repo, "http://example.com:11434", "--allow-lan")) == 2


def test_edit_model_http_error_exit_3(repo, fake_model, capsys):
    with fake_model(FIX, status=503) as srv:
        assert main(edit_args(repo, srv.url, "--json")) == 3
    data = receipt(capsys)
    assert data["status"] == "model_error" and data["metrics"]["http_status"] == 503


def test_edit_model_timeout_exit_3(repo, fake_model):
    with fake_model(FIX, delay=1.0) as srv:
        assert main(edit_args(repo, srv.url, "--timeout", "0.2")) == 3


def test_edit_connection_refused_exit_3(repo):
    assert main(edit_args(repo, "http://127.0.0.1:9", "--timeout", "2")) == 3


def test_edit_non_json_content_exit_3(repo, fake_model, capsys):
    with fake_model("I cannot help with that.") as srv:
        assert main(edit_args(repo, srv.url, "--json")) == 3
    assert receipt(capsys)["status"] == "model_error"


def test_edit_malformed_envelope_exit_3(repo, fake_model):
    with fake_model(raw_body=b"[]") as srv:
        assert main(edit_args(repo, srv.url)) == 3


def test_edit_rejected_edits_exit_1(repo, fake_model, capsys):
    bad = {"edits": [{"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 2"}]}
    base = git(repo, "rev-parse", "HEAD")
    with fake_model(bad) as srv:
        assert main(edit_args(repo, srv.url, "--json")) == 1
    assert receipt(capsys)["status"] == "rejected"
    assert git(repo, "rev-parse", "HEAD") == base


def test_edit_invalid_timeout_exit_2(repo):
    assert main(edit_args(repo, "http://127.0.0.1:9", "--timeout", "0")) == 2


# ---------------------------------------------------------------- help

def run_help(*args) -> str:
    res = subprocess.run([sys.executable, "-m", "hephaestus", *args, "--help"], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "src"}, check=False)
    assert res.returncode == 0
    return res.stdout


def test_help_lists_every_flag():
    top = run_help()
    assert "edit" in top and "apply" in top and "--version" in top
    edit = run_help("edit")
    for flag in ["--repo", "--goal", "--allow", "--model-url", "--model", "--no-think", "--allow-lan", "--dry-run",
                 "--no-commit", "--patch-out", "--timeout", "--json"]:
        assert flag in edit, flag
    apply_ = run_help("apply")
    for flag in ["--repo", "--edits", "--allow", "--goal", "--dry-run", "--no-commit", "--patch-out", "--json"]:
        assert flag in apply_, flag
    assert "--model-url" not in apply_


def test_version():
    res = subprocess.run([sys.executable, "-m", "hephaestus", "--version"], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "src"}, check=False)
    assert res.returncode == 0 and "0.1.0" in res.stdout
