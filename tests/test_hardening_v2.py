"""Tests for reasoning/budget flags, telemetry, CRLF patching, 0-byte edits, --context, and --goal-file."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import git, init_repo

from hephaestus import cli, client, edits, prompt

FIX = {"edits": [{"path": "calc.py", "old": "    return a - b", "new": "    return a + b"}]}
FIXED = "def add(a, b):\n    return a + b\n\n\ndef double(x):\n    return x * 2\n"
ORIG = "def add(a, b):\n    return a - b\n\n\ndef double(x):\n    return x * 2\n"


def write_edits(tmp_path: Path, payload: dict) -> str:
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def apply_args(repo: Path, edits: str, *extra: str, allow=("calc.py",)) -> list[str]:
    return ["apply", "--repo", str(repo), "--edits", edits, "--allow", *allow, *extra]


def edit_args(repo: Path, url: str, *extra: str, allow=("calc.py",), goal: str | None = "make add() add") -> list[str]:
    argv = ["edit", "--repo", str(repo)]
    if goal is not None:
        argv += ["--goal", goal]
    argv += ["--allow", *allow, "--model-url", url, "--model", "fake-model", *extra]
    return argv


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- 1. Reasoning, budgets, and telemetry

def test_default_request_bodies_preserved_byte_for_byte():
    openai_body = client.build_request_body("m", "sys", "usr", is_openai=True, no_think=False)
    expected_openai = {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    assert json.dumps(openai_body) == json.dumps(expected_openai)
    assert type(openai_body["temperature"]) is int

    ollama_body = client.build_request_body("m", "sys", "usr", is_openai=False, no_think=False)
    expected_ollama = {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }
    assert json.dumps(ollama_body) == json.dumps(expected_ollama)
    assert type(ollama_body["options"]["temperature"]) is int


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_openai_reasoning_effort_sets_kwargs_and_default_headroom(repo, fake_model, capsys, effort):
    assert hasattr(client, "DEFAULT_REASONING_MAX_TOKENS")
    with fake_model(FIX, openai_shape=True) as srv:
        rc = cli.main(edit_args(repo, srv.url + "/v1", "--reasoning-effort", effort, "--no-think", "--json"))
    assert rc == 0
    _, body = srv.requests[0]
    assert body["reasoning_effort"] == effort
    assert body["chat_template_kwargs"] == {"reasoning_effort": effort}
    assert body["max_tokens"] == client.DEFAULT_REASONING_MAX_TOKENS
    assert "think" not in body
    assert "num_ctx" not in body
    data = receipt(capsys)
    assert data["metrics"]["reasoning_effort"] == effort
    assert data["metrics"]["api"] == "openai"


def test_openai_explicit_max_tokens_and_temperature(repo, fake_model):
    with fake_model(FIX, openai_shape=True) as srv:
        rc = cli.main(edit_args(
            repo,
            srv.url + "/v1",
            "--reasoning-effort", "high",
            "--max-tokens", "8192",
            "--temperature", "0.25",
        ))
    assert rc == 0
    _, body = srv.requests[0]
    assert body["reasoning_effort"] == "high"
    assert body["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert body["max_tokens"] == 8192
    assert body["temperature"] == 0.25
    assert "think" not in body


def test_ollama_num_ctx_num_predict_and_temperature(repo, fake_model):
    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(
            repo,
            srv.url,
            "--num-ctx", "16384",
            "--max-tokens", "2048",
            "--temperature", "0.3",
        ))
    assert rc == 0
    _, body = srv.requests[0]
    assert body["options"] == {"temperature": 0.3, "num_ctx": 16384, "num_predict": 2048}
    assert "max_tokens" not in body
    assert "reasoning_effort" not in body
    assert "chat_template_kwargs" not in body


@pytest.mark.parametrize("extra", [
    ["--max-tokens", "0"],
    ["--max-tokens", "-10"],
    ["--num-ctx", "0"],
    ["--num-ctx", "-1"],
    ["--temperature", "-0.1"],
    ["--temperature", "nan"],
    ["--temperature", "inf"],
    ["--reasoning-effort", "ultra"],
])
def test_invalid_budget_or_reasoning_flags_exit_2(repo, extra):
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", *extra)) == 2


@pytest.mark.parametrize("empty_content", [None, "", "   \n\t  "])
def test_openai_finish_reason_length_empty_content_diagnosis_and_metrics(repo, fake_model, capsys, empty_content):
    raw = json.dumps({
        "choices": [{"message": {"content": empty_content}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 1024},
    }).encode("utf-8")
    with fake_model(raw_body=raw) as srv:
        rc = cli.main(edit_args(
            repo,
            srv.url + "/v1",
            "--reasoning-effort", "high",
            "--max-tokens", "1024",
            "--json",
        ))
    assert rc == 3
    data = receipt(capsys)
    assert data["status"] == "model_error"
    assert "finish_reason='length'" in data["detail"]
    assert "completion_tokens=1024" in data["detail"]
    assert "--max-tokens" in data["detail"]
    assert "--reasoning-effort" in data["detail"]
    metrics = data["metrics"]
    assert metrics["api"] == "openai"
    assert metrics["http_status"] == 200
    assert metrics["tokens_input"] == 300
    assert metrics["tokens_output"] == 1024
    assert metrics["finish_reason"] == "length"
    assert metrics["reasoning_effort"] == "high"
    assert isinstance(metrics["elapsed_ms"], int) and metrics["elapsed_ms"] >= 0


@pytest.mark.parametrize("empty_content", [None, "", "  \n "])
def test_ollama_done_reason_length_empty_content_diagnosis_and_metrics(repo, fake_model, capsys, empty_content):
    raw = json.dumps({
        "message": {"content": empty_content},
        "done_reason": "length",
        "prompt_eval_count": 210,
        "eval_count": 512,
    }).encode("utf-8")
    with fake_model(raw_body=raw) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--max-tokens", "512", "--json"))
    assert rc == 3
    data = receipt(capsys)
    assert data["status"] == "model_error"
    assert "done_reason='length'" in data["detail"]
    assert "eval_count=512" in data["detail"]
    assert "--max-tokens" in data["detail"]
    assert "--reasoning-effort" in data["detail"]
    metrics = data["metrics"]
    assert metrics["api"] == "ollama"
    assert metrics["http_status"] == 200
    assert metrics["tokens_input"] == 210
    assert metrics["tokens_output"] == 512
    assert metrics["finish_reason"] == "length"
    assert isinstance(metrics["elapsed_ms"], int) and metrics["elapsed_ms"] >= 0


def test_truncated_partial_json_on_length_finish_reason(repo, fake_model, capsys):
    raw = json.dumps({
        "choices": [{"message": {"content": '{"edits": [{"path": "calc.py"'}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 256},
    }).encode("utf-8")
    with fake_model(raw_body=raw) as srv:
        rc = cli.main(edit_args(repo, srv.url + "/v1", "--json"))
    assert rc == 3
    data = receipt(capsys)
    assert data["status"] == "model_error"
    assert "truncated" in data["detail"]
    assert "--max-tokens" in data["detail"]
    assert data["metrics"]["finish_reason"] == "length"
    assert data["metrics"]["tokens_output"] == 256


def test_http_error_body_snippet_sanitized_and_bounded(fake_model):
    secret_body = json.dumps({
        "error": {
            "message": (
                "context exceeded for http://user:topsecret@127.0.0.1:8080/v1/chat "
                "Authorization: Bearer super_secret_jwt_value "
                "X-Api-Key: secret_header_key "
                "sk-abcdefghijkl123456 "
                "password=my_secret_pw "
                + ("x" * 600)
            )
        }
    }).encode("utf-8")
    with fake_model(raw_body=secret_body, status=400) as srv, pytest.raises(client.ModelError) as info:
        client.call_model(srv.url + "/v1", "m", "sys", "usr")
    msg = str(info.value)
    assert info.value.http_status == 400
    assert "HTTP error 400" in msg
    assert "context exceeded" in msg
    assert "[redacted-url]" in msg
    for leaked in ("topsecret", "127.0.0.1:8080", "super_secret_jwt_value", "secret_header_key",
                   "sk-abcdefghijkl123456", "my_secret_pw"):
        assert leaked not in msg
    assert len(msg) < 300


def test_metrics_preserved_on_rejected_and_model_error_outcomes(repo, fake_model, capsys):
    bad = {"edits": [{"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 2"}]}
    raw_ok_envelope = json.dumps({
        "choices": [{"message": {"content": json.dumps(bad)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 150, "completion_tokens": 35},
    }).encode("utf-8")
    with fake_model(raw_body=raw_ok_envelope) as srv:
        rc = cli.main(edit_args(repo, srv.url + "/v1", "--reasoning-effort", "medium", "--json"))
    assert rc == 1
    data = receipt(capsys)
    assert data["status"] == "rejected"
    assert data["metrics"]["api"] == "openai"
    assert data["metrics"]["http_status"] == 200
    assert data["metrics"]["tokens_input"] == 150
    assert data["metrics"]["tokens_output"] == 35
    assert data["metrics"]["finish_reason"] == "stop"
    assert data["metrics"]["reasoning_effort"] == "medium"
    assert isinstance(data["metrics"]["elapsed_ms"], int) and data["metrics"]["elapsed_ms"] >= 0

    err_raw = json.dumps({"error": "model overloaded"}).encode("utf-8")
    with fake_model(raw_body=err_raw, status=503) as srv:
        rc2 = cli.main(edit_args(repo, srv.url + "/v1", "--reasoning-effort", "low", "--json"))
    assert rc2 == 3
    data2 = receipt(capsys)
    assert data2["status"] == "model_error"
    assert "model overloaded" in data2["detail"]
    assert data2["metrics"]["api"] == "openai"
    assert data2["metrics"]["http_status"] == 503
    assert data2["metrics"]["reasoning_effort"] == "low"
    assert isinstance(data2["metrics"]["elapsed_ms"], int) and data2["metrics"]["elapsed_ms"] >= 0


# ---------------------------------------------------------------- 2. CRLF patching & mismatch diagnostics

def test_crlf_multiline_lf_edit_matches_and_preserves_crlf(tmp_path):
    repo = init_repo(tmp_path / "repo", {"seed.txt": "seed\n"})
    target = repo / "win.py"
    target.write_bytes(b"def greet():\r\n    msg = 'old'\r\n    return msg\r\n")
    git(repo, "add", "win.py")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "crlf")

    payload = {"edits": [{
        "path": "win.py",
        "old": "def greet():\n    msg = 'old'\n    return msg",
        "new": "def greet():\n    msg = 'new'\n    return msg",
    }]}
    staged = edits.stage_edits(repo, payload, ("win.py",))
    patch = edits.render_patch(staged)
    edits.write_staged(staged)
    raw = target.read_bytes()
    assert raw == b"def greet():\r\n    msg = 'new'\r\n    return msg\r\n"
    assert b"\n" not in raw.replace(b"\r\n", b"")

    # Verify the rendered patch cleanly reverses on the CRLF file.
    patch_file = tmp_path / "crlf.patch"
    patch_file.write_text(patch, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "apply", "--check", "-R", str(patch_file)], check=True)


def test_crlf_multiline_duplicate_still_rejected_strict_exact_once(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "dup.txt").write_bytes(b"a\r\nb\r\n--\r\na\r\nb\r\n")
    with pytest.raises(edits.EditError, match="matched 2 times"):
        edits.stage_edits(root, {"edits": [{"path": "dup.txt", "old": "a\nb", "new": "x\ny"}]}, ("dup.txt",))


@pytest.mark.parametrize(("text", "old"), [
    ("ababa", "aba"),
    ("repeat\n" * 3, "repeat\nrepeat"),
    ("repeat\r\n" * 3, "repeat\nrepeat"),
])
def test_overlapping_matches_reject_the_whole_batch(tmp_path, capsys, text, old):
    repo = init_repo(tmp_path / "repo", {"first.txt": "before", "second.txt": text})
    payload = {"edits": [
        {"path": "first.txt", "old": "before", "new": "after"},
        {"path": "second.txt", "old": old, "new": "replacement"},
    ]}
    patch = tmp_path / "change.patch"
    args = apply_args(repo, write_edits(tmp_path, payload), "--json", "--no-commit",
                      "--patch-out", str(patch), allow=("first.txt", "second.txt"))

    assert cli.main(args) == 1
    data = receipt(capsys)
    assert data["status"] == "rejected"
    assert "edit[1]" in data["detail"] and "second.txt" in data["detail"]
    assert "overlapping matches" in data["detail"] and "need exactly 1" in data["detail"]
    assert data["edits_applied"] == 0 and data["files_changed"] == []
    assert (repo / "first.txt").read_bytes() == b"before"
    assert (repo / "second.txt").read_bytes() == text.encode()
    assert not patch.exists()
    assert git(repo, "status", "--porcelain") == ""


def test_crlf_repeated_lines_with_a_unique_match_remain_editable(tmp_path):
    target = tmp_path / "lines.txt"
    target.write_bytes(b"start\r\nrepeat\r\nrepeat\r\nend\r\n")
    payload = {"edits": [{"path": target.name, "old": "repeat\nrepeat", "new": "one\ntwo"}]}
    staged = edits.stage_edits(tmp_path, payload, (target.name,))
    edits.write_staged(staged)
    assert target.read_bytes() == b"start\r\none\r\ntwo\r\nend\r\n"


def test_crlf_single_line_old_with_multiline_lf_new_preserves_pure_crlf(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    target = root / "win.txt"
    target.write_bytes(b"first\r\nmiddle\r\nlast\r\n")
    staged = edits.stage_edits(
        root,
        {"edits": [{"path": "win.txt", "old": "middle", "new": "mid1\nmid2"}]},
        ("win.txt",),
    )
    edits.write_staged(staged)
    raw = target.read_bytes()
    assert raw == b"first\r\nmid1\r\nmid2\r\nlast\r\n"
    assert b"\n" not in raw.replace(b"\r\n", b"")


def test_mismatch_diagnostic_detects_copied_line_number_prefixes(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "calc.py").write_text(ORIG, encoding="utf-8")
    with pytest.raises(edits.EditError) as info:
        edits.stage_edits(
            root,
            {"edits": [{
                "path": "calc.py",
                "old": "1: def add(a, b):\n2:     return a - b",
                "new": "def add(a, b):\n    return a + b",
            }]},
            ("calc.py",),
        )
    msg = str(info.value)
    assert "matched 0 times" in msg
    assert "N: " in msg and "line-number" in msg


def test_mismatch_diagnostic_detects_indentation_near_match_with_line_number(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "calc.py").write_text(ORIG, encoding="utf-8")
    with pytest.raises(edits.EditError) as info:
        edits.stage_edits(
            root,
            {"edits": [{"path": "calc.py", "old": "\treturn a - b", "new": "    return a + b"}]},
            ("calc.py",),
        )
    msg = str(info.value)
    assert "matched 0 times" in msg
    assert "line 2" in msg
    assert "indentation" in msg

    with pytest.raises(edits.EditError) as info2:
        edits.stage_edits(
            root,
            {"edits": [{
                "path": "calc.py",
                "old": "def add(a, b):\n  return a - b",
                "new": "def add(a, b):\n    return a + b",
            }]},
            ("calc.py",),
        )
    msg2 = str(info2.value)
    assert "matched 0 times" in msg2
    assert "line 1" in msg2
    assert "indentation" in msg2


def test_system_prompt_uses_language_neutral_placeholders():
    assert "path/to/file" in prompt.SYSTEM_PROMPT
    assert "path/to/new_file" in prompt.SYSTEM_PROMPT
    assert "relative/path.py" not in prompt.SYSTEM_PROMPT
    assert "relative/new_file.py" not in prompt.SYSTEM_PROMPT


# ---------------------------------------------------------------- 3. Existing 0-byte file & missing-file hints

def test_content_edit_populates_existing_zero_byte_file_and_preserves_mode_and_patch(tmp_path):
    repo = init_repo(tmp_path / "repo", {"pkg/__init__.py": ""})
    init_file = repo / "pkg" / "__init__.py"
    init_file.chmod(0o755)
    git(repo, "add", "pkg/__init__.py")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "mode")

    patch_path = tmp_path / "empty.patch"
    edits_file = write_edits(tmp_path, {"edits": [{"path": "pkg/__init__.py", "content": "VERSION = '1'\n"}]})
    rc = cli.main(apply_args(
        repo,
        edits_file,
        "--dry-run",
        "--patch-out", str(patch_path),
        allow=("pkg/__init__.py",),
    ))
    assert rc == 0
    patch_text = patch_path.read_text(encoding="utf-8")
    assert "--- a/pkg/__init__.py\n+++ b/pkg/__init__.py\n" in patch_text
    assert "/dev/null" not in patch_text
    subprocess.run(["git", "-C", str(repo), "apply", "--check", str(patch_path)], check=True)

    rc2 = cli.main(apply_args(repo, edits_file, allow=("pkg/__init__.py",)))
    assert rc2 == 0
    assert init_file.read_text(encoding="utf-8") == "VERSION = '1'\n"
    assert stat.S_IMODE(init_file.stat().st_mode) == 0o755


def test_zero_byte_file_empty_content_rejected_as_noop(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "empty.txt").write_bytes(b"")
    with pytest.raises(edits.EditError, match="no change"):
        edits.stage_edits(root, {"edits": [{"path": "empty.txt", "content": ""}]}, ("empty.txt",))


def test_zero_byte_file_rollback_restores_file_instead_of_deleting(tmp_path):
    repo = init_repo(tmp_path / "repo", {"empty.txt": ""})
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    edits_file = write_edits(tmp_path, {"edits": [{"path": "empty.txt", "content": "hello\n"}]})
    assert cli.main(apply_args(repo, edits_file, allow=("empty.txt",))) == 2
    assert (repo / "empty.txt").exists()
    assert (repo / "empty.txt").read_bytes() == b""
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_symlink_to_zero_byte_file_still_rejected(tmp_path):
    outside = tmp_path / "outside_empty.txt"
    outside.write_bytes(b"")
    root = tmp_path / "wt"
    root.mkdir()
    (root / "link.txt").symlink_to(outside)
    with pytest.raises(edits.EditError, match="symlinked"):
        edits.stage_edits(root, {"edits": [{"path": "link.txt", "content": "hack\n"}]}, ("link.txt",))
    assert outside.read_bytes() == b""


def test_content_edit_rejects_non_empty_existing_file_with_old_new_hint(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / "nonempty.txt").write_text("hi\n", encoding="utf-8")
    with pytest.raises(edits.EditError) as info:
        edits.stage_edits(root, {"edits": [{"path": "nonempty.txt", "content": "overwrite\n"}]}, ("nonempty.txt",))
    msg = str(info.value)
    assert "already exists" in msg
    assert "'old'/'new'" in msg


def test_missing_file_old_new_error_and_prompt_hint(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    with pytest.raises(edits.EditError) as info:
        edits.stage_edits(root, {"edits": [{"path": "missing.py", "old": "a", "new": "b"}]}, ("missing.py",))
    assert "use 'content' instead of 'old'/'new' to create a new file" in str(info.value)

    (root / "empty.py").write_bytes(b"")
    preloaded, missing = prompt.preload_files(root, ("empty.py", "missing.py"))
    assert missing == ["missing.py"]
    assert "(empty 0-byte file)" in preloaded
    user_text = prompt.build_user_prompt("create missing", ("empty.py", "missing.py"),
                                         preloaded=preloaded, missing=missing)
    assert "must be created with a 'content' edit; omit 'old'/'new'" in user_text


# ---------------------------------------------------------------- 4. --context and --goal-file

def test_context_preloads_read_only_and_rejects_edits_to_context_files(repo, fake_model, capsys):
    # First: valid edit to allowed file while reading context files.
    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--context", "util.py", "pkg/mod.py", "--json"))
    assert rc == 0
    assert receipt(capsys)["status"] == "applied"
    user_prompt = srv.requests[0][1]["messages"][1]["content"]
    assert "## Reference files (read-only — do NOT edit)" in user_prompt
    assert "### File: util.py" in user_prompt
    assert "VALUE = 1" in user_prompt
    assert "### File: pkg/mod.py" in user_prompt
    assert "Only change these exact files: 'calc.py'" in user_prompt
    assert (repo / "calc.py").read_text(encoding="utf-8") == FIXED

    # Second: model tries to edit a --context-only file -> MUST be rejected as out-of-scope!
    bad = {"edits": [{"path": "util.py", "old": "VALUE = 1", "new": "VALUE = 999"}]}
    with fake_model(bad) as srv:
        rc2 = cli.main(edit_args(repo, srv.url, "--context", "util.py", "--json"))
    assert rc2 == 1
    data = receipt(capsys)
    assert data["status"] == "rejected"
    assert "not in --allow" in data["detail"]
    assert (repo / "util.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_context_overlapping_allow_is_not_duplicated_as_read_only(repo, fake_model):
    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--context", "calc.py", "util.py"))
    assert rc == 0
    user_prompt = srv.requests[0][1]["messages"][1]["content"]
    ref_idx = user_prompt.index("## Reference files (read-only — do NOT edit)")
    ref_section = user_prompt[ref_idx:]
    assert "### File: util.py" in ref_section
    assert "### File: calc.py" not in ref_section


@pytest.mark.parametrize("bad_ctx", [
    "../outside.py",
    "/etc/passwd",
    ".git/config",
    "missing.py",
    "pkg",
])
def test_context_rejects_unsafe_or_missing_paths_exit_2(repo, fake_model, bad_ctx):
    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--context", bad_ctx))
    assert rc == 2
    assert srv.requests == []


def test_context_rejects_symlink_file_and_symlink_dir_exit_2(repo, tmp_path, fake_model):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    (repo / "sym.py").symlink_to(outside)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "x.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "linked").symlink_to(outside_dir, target_is_directory=True)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "symlinks")

    with fake_model(FIX) as srv:
        assert cli.main(edit_args(repo, srv.url, "--context", "sym.py")) == 2
        assert cli.main(edit_args(repo, srv.url, "--context", "linked/x.py")) == 2
    assert srv.requests == []


def test_goal_file_multiline_and_stdin(repo, tmp_path, fake_model):
    goal_path = tmp_path / "goal.txt"
    multiline_goal = "Fix subtraction bug in add()\n\nTraceback:\n  assert add(2, 3) == 5\n  AssertionError: -1 != 5\n"
    goal_path.write_text(multiline_goal, encoding="utf-8")

    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--goal-file", str(goal_path), goal=None))
    assert rc == 0
    user_prompt = srv.requests[0][1]["messages"][1]["content"]
    assert "Traceback:\n  assert add(2, 3) == 5" in user_prompt
    assert (repo / "calc.py").read_text(encoding="utf-8") == FIXED


def test_goal_file_stdin_dash(repo, fake_model, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("Fix add() from stdin\nLine 2\n"))
    with fake_model(FIX) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--goal-file", "-", goal=None))
    assert rc == 0
    user_prompt = srv.requests[0][1]["messages"][1]["content"]
    assert "Fix add() from stdin\nLine 2" in user_prompt


def test_goal_and_goal_file_mutually_exclusive_and_validated(repo, tmp_path):
    goal_path = tmp_path / "goal.txt"
    goal_path.write_text("fix it\n", encoding="utf-8")
    # Both --goal and --goal-file -> exit 2
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", "--goal-file", str(goal_path))) == 2
    # Neither --goal nor --goal-file -> exit 2
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", goal=None)) == 2
    # Empty --goal-file -> exit 2
    empty_goal = tmp_path / "empty.txt"
    empty_goal.write_text("   \n\t\n", encoding="utf-8")
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", "--goal-file", str(empty_goal), goal=None)) == 2
    # Missing --goal-file -> exit 2
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", "--goal-file", str(tmp_path / "no_such.txt"), goal=None)) == 2
    # Directory --goal-file -> exit 2
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", "--goal-file", str(tmp_path), goal=None)) == 2
    # NUL byte --goal-file -> exit 2
    nul_goal = tmp_path / "nul.txt"
    nul_goal.write_bytes(b"fix\x00it\n")
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", "--goal-file", str(nul_goal), goal=None)) == 2


def test_edit_help_lists_new_flags():
    res = subprocess.run(
        [sys.executable, "-m", "hephaestus", "edit", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
    )
    assert res.returncode == 0
    for flag in ("--goal-file", "--context", "--reasoning-effort", "--max-tokens", "--num-ctx", "--temperature"):
        assert flag in res.stdout


def test_error_snippet_truncation_stays_within_max_chars():
    from hephaestus import client

    raw = "a" * (client.MAX_ERROR_SNIPPET_CHARS + 50)
    snippet = client._sanitize_error_snippet(raw)
    assert snippet.endswith("...")
    assert len(snippet) == client.MAX_ERROR_SNIPPET_CHARS


def test_edit_rejects_zero_timeout(repo, capsys):
    rc = cli.main(edit_args(repo, "http://127.0.0.1:9", "--timeout", "0"))
    assert rc == 2
    assert "--timeout must be positive" in capsys.readouterr().err


def test_mismatch_hint_reports_raw_indentation_and_anchor_on_partial_or_missing_snippet(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    baseline = (
        '{\n'
        ' "server": {\n'
        '  "names": [\n'
        '   "playtest_proxy",\n'
        '   "pref_key",\n'
        '   "project_sort",\n'
        '   "queue_counts"\n'
        '  ]\n'
        ' }\n'
        '}\n'
    )
    (root / "surface_baseline.json").write_text(baseline, encoding="utf-8")

    # 1. Tab-indented 'old' against a non-JSON file is not repaired by the fallback, so the
    #    rejection still reveals the exact raw line
    (root / "surface_baseline.txt").write_text(baseline, encoding="utf-8")
    with pytest.raises(edits.EditError) as info_ws:
        edits.stage_edits(
            root,
            {"edits": [{"path": "surface_baseline.txt", "old": '\t"playtest_proxy",', "new": '    "x",'}]},
            ("surface_baseline.txt",),
        )
    msg_ws = str(info_ws.value)
    assert "line 4" in msg_ws
    assert "indentation" in msg_ws
    assert 'actual=\'   "playtest_proxy",\'' in msg_ws

    # 2. Skipped intermediate line (partial mismatch) anchors on matching line with actual text
    with pytest.raises(edits.EditError) as info_skip:
        edits.stage_edits(
            root,
            {
                "edits": [{
                    "path": "surface_baseline.json",
                    "old": '   "playtest_proxy",\n   "project_sort",',
                    "new": '   "playtest_proxy",\n   "promote_site_proxy",\n   "project_sort",',
                }]
            },
            ("surface_baseline.json",),
        )
    msg_skip = str(info_skip.value)
    assert "matched 0 times" in msg_skip
    assert "line 4" in msg_skip
    assert 'actual=\'   "playtest_proxy",\'' in msg_skip

    # 3. Line 1 absent, line 2 matches -> falls back to line 2 anchor
    with pytest.raises(edits.EditError) as info_second:
        edits.stage_edits(
            root,
            {
                "edits": [{
                    "path": "surface_baseline.json",
                    "old": '   "nonexistent_key",\n   "project_sort",',
                    "new": '   "project_sort",',
                }]
            },
            ("surface_baseline.json",),
        )
    msg_second = str(info_second.value)
    assert "line 6" in msg_second
    assert 'actual=\'   "project_sort",\'' in msg_second

    # 4. No line exists anywhere -> reports bounded preview of rejected 'old'
    long_missing = "x" * 100
    with pytest.raises(edits.EditError) as info_none:
        edits.stage_edits(
            root,
            {"edits": [{"path": "surface_baseline.json", "old": long_missing, "new": "y"}]},
            ("surface_baseline.json",),
        )
    msg_none = str(info_none.value)
    assert "not found in file" in msg_none
    assert ("x" * 57 + "...") in msg_none
    assert ("x" * 58) not in msg_none
    # Boundary: exact 60-char missing line is NOT clipped
    exact_missing = "z" * 60
    with pytest.raises(edits.EditError) as info_exact:
        edits.stage_edits(
            root,
            {"edits": [{"path": "surface_baseline.json", "old": exact_missing, "new": "y"}]},
            ("surface_baseline.json",),
        )
    msg_exact = str(info_exact.value)
    assert exact_missing in msg_exact
    assert "..." not in msg_exact


def test_json_indent_fallback_preserves_indent_and_handles_edge_cases(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    baseline = (
        '{\n'
        ' "server": {\n'
        '  "names": [\n'
        '   "playtest_proxy",\n'
        '   "pref_key",\n'
        '   "project_sort"\n'
        '  ]\n'
        ' }\n'
        '}\n'
    )
    (root / "surface_baseline.json").write_text(baseline, encoding="utf-8")

    # 1-space JSON (3-space array entries) edited with 4-space old/new keeps 3-space indent
    staged = edits.stage_edits(
        root,
        {
            "edits": [{
                "path": "surface_baseline.json",
                "old": '    "playtest_proxy",\n    "pref_key",',
                "new": '    "playtest_proxy",\n    "promote_site_proxy",\n    "pref_key",',
            }]
        },
        ("surface_baseline.json",),
    )
    edits.write_staged(staged)
    updated = (root / "surface_baseline.json").read_text(encoding="utf-8")
    assert json.loads(updated)["server"]["names"] == [
        "playtest_proxy",
        "promote_site_proxy",
        "pref_key",
        "project_sort",
    ]
    assert '\n   "promote_site_proxy",\n' in updated
    assert '\n    "promote_site_proxy",\n' not in updated

    # Positive delta (2-space old/new against 3-space file) + uppercase .JSON suffix
    (root / "UPPER.JSON").write_text(baseline, encoding="utf-8")
    staged_upper = edits.stage_edits(
        root,
        {
            "edits": [{
                "path": "UPPER.JSON",
                "old": '  "playtest_proxy",\n  "pref_key",',
                "new": '  "playtest_proxy",\n  "pref_key",\n  "extra_key",',
            }]
        },
        ("UPPER.JSON",),
    )
    edits.write_staged(staged_upper)
    upper_text = (root / "UPPER.JSON").read_text(encoding="utf-8")
    assert '\n   "extra_key",\n' in upper_text
    assert json.loads(upper_text)["server"]["names"][2] == "extra_key"

    # Clamping when new has less leading indent than old (delta=-3, new line has 2sp -> 0sp)
    (root / "clamp.json").write_text('{\n "a": 1,\n "b": 2\n}\n', encoding="utf-8")
    staged_clamp = edits.stage_edits(
        root,
        {
            "edits": [{
                "path": "clamp.json",
                "old": '    "a": 1,',
                "new": '  "a": 10,\n    "c": 3,',
            }]
        },
        ("clamp.json",),
    )
    edits.write_staged(staged_clamp)
    clamp_text = (root / "clamp.json").read_text(encoding="utf-8")
    assert json.loads(clamp_text) == {"a": 10, "c": 3, "b": 2}
    assert '\n"a": 10,\n "c": 3,\n' in clamp_text

    # CRLF preservation through JSON indentation fallback
    crlf_path = root / "crlf.json"
    crlf_path.write_bytes(b'{\r\n "k": [\r\n  "one",\r\n  "two"\r\n ]\r\n}\r\n')
    staged_crlf = edits.stage_edits(
        root,
        {
            "edits": [{
                "path": "crlf.json",
                "old": '    "one",',
                "new": '    "one",\n    "one_half",',
            }]
        },
        ("crlf.json",),
    )
    edits.write_staged(staged_crlf)
    raw = crlf_path.read_bytes()
    assert b'\r\n  "one_half",\r\n' in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")
    assert json.loads(raw.decode("utf-8")) == {"k": ["one", "one_half", "two"]}

    # Exact match on .json is still preferred without re-indentation
    (root / "exact.json").write_text('{\n  "k": 1\n}\n', encoding="utf-8")
    staged_exact = edits.stage_edits(
        root,
        {"edits": [{"path": "exact.json", "old": '  "k": 1', "new": '    "k": 2'}]},
        ("exact.json",),
    )
    edits.write_staged(staged_exact)
    assert (root / "exact.json").read_text(encoding="utf-8") == '{\n    "k": 2\n}\n'

    # Preserves missing trailing newline and blank lines in new
    (root / "noeol.json").write_text('{\n "x": 1\n}', encoding="utf-8")
    staged_noeol = edits.stage_edits(
        root,
        {"edits": [{"path": "noeol.json", "old": '    "x": 1\n  }', "new": '    "x": 2,\n\n    "y": 3\n  }'}]},
        ("noeol.json",),
    )
    edits.write_staged(staged_noeol)
    noeol_text = (root / "noeol.json").read_text(encoding="utf-8")
    assert not noeol_text.endswith("\n")
    assert '\n "x": 2,\n\n "y": 3\n}' in noeol_text
    assert json.loads(noeol_text) == {"x": 2, "y": 3}


def test_json_indent_fallback_rejects_ambiguous_invalid_and_non_json(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()

    # 1. Ambiguous stripped match (len(matches) > 1) is rejected with mismatch hint
    ambig = '{\n "a": {\n  "flag": false\n },\n "b": {\n  "flag": false\n }\n}\n'
    (root / "ambig.json").write_text(ambig, encoding="utf-8")
    with pytest.raises(edits.EditError) as info_ambig:
        edits.stage_edits(
            root,
            {"edits": [{"path": "ambig.json", "old": '    "flag": false', "new": '    "flag": true'}]},
            ("ambig.json",),
        )
    assert "matched 0 times" in str(info_ambig.value)
    assert "lines 3, 6" in str(info_ambig.value)
    assert (root / "ambig.json").read_text(encoding="utf-8") == ambig

    # 2. Fallback edit producing invalid JSON (missing comma) is rejected and file stays untouched
    valid = '{\n "items": [\n  "alpha",\n  "beta"\n ]\n}\n'
    (root / "broken.json").write_text(valid, encoding="utf-8")
    with pytest.raises(edits.EditError) as info_bad:
        edits.stage_edits(
            root,
            {
                "edits": [{
                    "path": "broken.json",
                    "old": '    "alpha",',
                    "new": '    "alpha"\n    "gamma",',
                }]
            },
            ("broken.json",),
        )
    assert "invalid JSON" in str(info_bad.value)
    assert (root / "broken.json").read_text(encoding="utf-8") == valid

    # 3. Whitespace-only old snippet on .json is rejected
    with pytest.raises(edits.EditError) as info_ws_only:
        edits.stage_edits(
            root,
            {"edits": [{"path": "broken.json", "old": "   \n   ", "new": "  "}]},
            ("broken.json",),
        )
    assert "matched 0 times" in str(info_ws_only.value)

    # 4. Non-.json (.py) indentation mismatch is STILL rejected with indentation hint
    py_src = "def greet():\n    return 'hi'\n"
    (root / "app.py").write_text(py_src, encoding="utf-8")
    with pytest.raises(edits.EditError) as info_py:
        edits.stage_edits(
            root,
            {
                "edits": [{
                    "path": "app.py",
                    "old": "def greet():\n  return 'hi'",
                    "new": "def greet():\n  return 'bye'",
                }]
            },
            ("app.py",),
        )
    msg_py = str(info_py.value)
    assert "matched 0 times" in msg_py
    assert "line 1" in msg_py
    assert "indentation" in msg_py
    assert (root / "app.py").read_text(encoding="utf-8") == py_src
