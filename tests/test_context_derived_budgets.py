"""Tests for context-derived preload budgets, strict --allow preloading, dynamic reasoning max_tokens, and MAX_EDITS."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import git, init_repo

from hephaestus import cli, client, edits, prompt

FIX = {"edits": [{"path": "calc.py", "old": "    return a - b", "new": "    return a + b"}]}


def edit_args(repo: Path, url: str, *extra: str, allow=("calc.py",), goal: str = "update target") -> list[str]:
    return [
        "edit", "--repo", str(repo),
        "--goal", goal,
        "--allow", *allow,
        "--model-url", url,
        "--model", "fake-model",
        *extra,
    ]


def receipt(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def make_sized_python_file(target_bytes: int, marker: str = "TARGET_VALUE = 1") -> str:
    """Build valid UTF-8 Python text with exact byte length >= target_bytes and a unique final marker."""
    tail = f"\n{marker}\n"
    line = "# " + ("a" * 76) + "\n"
    body_needed = max(0, target_bytes - len(tail))
    repeats = (body_needed + len(line) - 1) // len(line)
    return (line * repeats) + tail


# ---------------------------------------------------------------- 1. derive_preload_budget


def test_derive_preload_budget_defaults_and_explicit_override():
    assert hasattr(prompt, "derive_preload_budget")
    assert prompt.derive_preload_budget(None) == (prompt.PRELOAD_MAX_FILE_BYTES, prompt.PRELOAD_MAX_TOTAL_BYTES)
    assert prompt.derive_preload_budget(None, max_preload_bytes=100_000) == (100_000, 100_000)
    assert prompt.derive_preload_budget(32768, max_preload_bytes=12_345) == (12_345, 12_345)


def test_derive_preload_budget_scales_with_num_ctx_and_reserves_goal_and_output():
    assert hasattr(prompt, "derive_preload_budget")
    file_32k, total_32k = prompt.derive_preload_budget(32768)
    file_64k, total_64k = prompt.derive_preload_budget(65536)

    assert file_32k == total_32k
    assert file_64k == total_64k
    assert total_32k > prompt.PRELOAD_MAX_TOTAL_BYTES
    assert total_64k > total_32k

    _, total_with_goal = prompt.derive_preload_budget(32768, goal_bytes=9000)
    assert total_with_goal < total_32k

    _, total_large_out = prompt.derive_preload_budget(32768, max_tokens=16384)
    _, total_small_out = prompt.derive_preload_budget(32768, max_tokens=2048)
    assert total_large_out < total_32k < total_small_out


def test_derive_preload_budget_floors_safely_and_validates_inputs():
    assert hasattr(prompt, "derive_preload_budget")
    for kwargs in (
        {"num_ctx": 1},
        {"num_ctx": 128},
        {"num_ctx": 512},
        {"num_ctx": 4096, "max_tokens": 8192},
        {"num_ctx": 4096, "goal_bytes": 100_000},
    ):
        file_b, total_b = prompt.derive_preload_budget(**kwargs)
        assert file_b == total_b >= 0

    for bad_kwargs in (
        {"num_ctx": 0},
        {"num_ctx": -10},
        {"num_ctx": True},
        {"num_ctx": None, "max_preload_bytes": 0},
        {"num_ctx": None, "max_preload_bytes": -1},
        {"num_ctx": None, "max_preload_bytes": True},
        {"num_ctx": 4096, "max_tokens": 0},
        {"num_ctx": 4096, "max_tokens": True},
        {"num_ctx": 4096, "goal_bytes": -1},
        {"num_ctx": 4096, "goal_bytes": True},
    ):
        with pytest.raises(ValueError):
            prompt.derive_preload_budget(**bad_kwargs)


# ---------------------------------------------------------------- 2. Strict --allow preload & shared budget


def test_edit_fails_fast_on_oversized_allow_target_without_calling_model(tmp_path, fake_model, capsys):
    big_text = make_sized_python_file(30 * 1024, "BIG_MARKER = 1")
    big_size = len(big_text.encode("utf-8"))
    repo = init_repo(tmp_path / "repo", {"big.py": big_text})
    reply = {"edits": [{"path": "big.py", "old": "BIG_MARKER = 1", "new": "BIG_MARKER = 2"}]}

    with fake_model(reply) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--json", allow=("big.py",)))

    assert rc == 2
    assert srv.requests == []
    data = receipt(capsys)
    assert data["status"] == "error"
    assert "big.py" in data["detail"]
    assert str(big_size) in data["detail"]
    assert "--num-ctx" in data["detail"]
    assert "--max-preload-bytes" in data["detail"]
    assert (repo / "big.py").read_text(encoding="utf-8") == big_text


def test_edit_allows_large_single_target_with_num_ctx_or_max_preload_bytes(tmp_path, fake_model):
    big_text = make_sized_python_file(30 * 1024, "BIG_MARKER = 1")
    reply = {"edits": [{"path": "big.py", "old": "BIG_MARKER = 1", "new": "BIG_MARKER = 2"}]}

    repo1 = init_repo(tmp_path / "repo1", {"big.py": big_text})
    with fake_model(reply) as srv:
        rc1 = cli.main(edit_args(repo1, srv.url, "--num-ctx", "32768", allow=("big.py",)))
    assert rc1 == 0
    user1 = srv.requests[0][1]["messages"][1]["content"]
    assert "BIG_MARKER = 1" in user1
    assert "(omitted: exceeds preload size limit)" not in user1
    assert "BIG_MARKER = 2" in (repo1 / "big.py").read_text(encoding="utf-8")

    repo2 = init_repo(tmp_path / "repo2", {"big.py": big_text})
    with fake_model(reply) as srv:
        rc2 = cli.main(edit_args(repo2, srv.url, "--max-preload-bytes", "40000", allow=("big.py",)))
    assert rc2 == 0
    user2 = srv.requests[0][1]["messages"][1]["content"]
    assert "BIG_MARKER = 1" in user2
    assert "(omitted: exceeds preload size limit)" not in user2
    assert "BIG_MARKER = 2" in (repo2 / "big.py").read_text(encoding="utf-8")


def test_edit_fails_fast_when_multiple_allow_targets_exceed_total_budget(tmp_path, fake_model, capsys):
    a_text = make_sized_python_file(18 * 1024, "A_VAL = 1")
    b_text = make_sized_python_file(18 * 1024, "B_VAL = 1")
    c_text = make_sized_python_file(18 * 1024, "C_VAL = 1")
    c_size = len(c_text.encode("utf-8"))
    repo = init_repo(tmp_path / "repo", {"a.py": a_text, "b.py": b_text, "c.py": c_text})
    reply = {"edits": [{"path": "c.py", "old": "C_VAL = 1", "new": "C_VAL = 2"}]}

    with fake_model(reply) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--json", allow=("a.py", "b.py", "c.py")))
    assert rc == 2
    assert srv.requests == []
    data = receipt(capsys)
    assert data["status"] == "error"
    assert "c.py" in data["detail"]
    assert str(c_size) in data["detail"]
    assert "--num-ctx" in data["detail"]
    assert "--max-preload-bytes" in data["detail"]

    with fake_model(reply) as srv:
        rc2 = cli.main(edit_args(repo, srv.url, "--max-preload-bytes", "65536", allow=("a.py", "b.py", "c.py")))
    assert rc2 == 0
    user = srv.requests[0][1]["messages"][1]["content"]
    assert "A_VAL = 1" in user and "B_VAL = 1" in user and "C_VAL = 1" in user


def test_shared_preload_budget_prioritizes_allow_before_context(tmp_path, fake_model):
    # Default budget (48 KiB) must be shared across --allow and --context, not doubled to 96 KiB.
    a_text = make_sized_python_file(20 * 1024, "ALLOW_A = 1")
    b_text = make_sized_python_file(20 * 1024, "ALLOW_B = 1")
    ctx_text = make_sized_python_file(15 * 1024, "CTX_ONLY = 1")
    repo = init_repo(tmp_path / "repo1", {"a.py": a_text, "b.py": b_text, "ctx.py": ctx_text})
    reply = {"edits": [{"path": "a.py", "old": "ALLOW_A = 1", "new": "ALLOW_A = 2"}]}

    with fake_model(reply) as srv:
        rc = cli.main(edit_args(repo, srv.url, "--context", "ctx.py", allow=("a.py", "b.py")))
    assert rc == 0
    user = srv.requests[0][1]["messages"][1]["content"]
    assert "ALLOW_A = 1" in user
    assert "ALLOW_B = 1" in user
    ref_section = user[user.index("## Reference files (read-only — do NOT edit)"):]
    assert "### File: ctx.py\n(omitted: exceeds preload size limit)" in ref_section
    assert "CTX_ONLY = 1" not in ref_section

    # Explicit --max-preload-bytes shared budget: --allow loaded first, first --context fits, second omits gracefully.
    t_text = make_sized_python_file(20 * 1024, "TARGET_X = 1")
    c1_text = make_sized_python_file(10 * 1024, "CTX_ONE = 1")
    c2_text = make_sized_python_file(10 * 1024, "CTX_TWO = 1")
    repo2 = init_repo(tmp_path / "repo2", {"target.py": t_text, "c1.py": c1_text, "c2.py": c2_text})
    reply2 = {"edits": [{"path": "target.py", "old": "TARGET_X = 1", "new": "TARGET_X = 2"}]}

    with fake_model(reply2) as srv:
        rc2 = cli.main(edit_args(
            repo2,
            srv.url,
            "--max-preload-bytes", "35000",
            "--context", "c1.py", "c2.py",
            allow=("target.py",),
        ))
    assert rc2 == 0
    user2 = srv.requests[0][1]["messages"][1]["content"]
    assert "TARGET_X = 1" in user2
    ref2 = user2[user2.index("## Reference files (read-only — do NOT edit)"):]
    assert "CTX_ONE = 1" in ref2
    assert "### File: c2.py\n(omitted: exceeds preload size limit)" in ref2
    assert "CTX_TWO = 1" not in ref2


def test_preload_files_strict_false_vs_strict_true(tmp_path):
    assert hasattr(prompt, "PreloadBudgetError")
    root = tmp_path / "wt"
    root.mkdir()
    big = make_sized_python_file(30 * 1024, "BIG = 1")
    (root / "big.py").write_text(big, encoding="utf-8")
    (root / "empty.py").write_bytes(b"")

    # Default strict=False keeps omission marker for backward compatibility.
    sections, missing = prompt.preload_files(root, ("big.py", "empty.py", "new.py"))
    assert "### File: big.py\n(omitted: exceeds preload size limit)" in sections
    assert "(empty 0-byte file)" in sections
    assert missing == ["new.py"]

    # strict=True raises PreloadBudgetError (ValueError) on oversized target.
    with pytest.raises(prompt.PreloadBudgetError) as info:
        prompt.preload_files(root, ("big.py",), strict=True)
    assert isinstance(info.value, ValueError)
    assert "big.py" in str(info.value)
    assert str(len(big.encode("utf-8"))) in str(info.value)

    # strict=True still allows empty 0-byte and missing (to-be-created) files.
    ok_sections, ok_missing = prompt.preload_files(root, ("empty.py", "new.py"), max_total_bytes=0, max_file_bytes=0,
                                                   strict=True)
    assert "(empty 0-byte file)" in ok_sections
    assert ok_missing == ["new.py"]


def test_edit_fails_fast_on_binary_and_non_utf8_allow_targets(tmp_path, fake_model, capsys):
    repo = init_repo(tmp_path / "repo", {"ok.py": "x = 1\n"})
    (repo / "bin.dat").write_bytes(b"hello\x00world\n")
    (repo / "bad.txt").write_bytes(b"\xff\xfe\xfd\n")
    git(repo, "add", "bin.dat", "bad.txt")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "bin")

    with fake_model(FIX) as srv:
        rc1 = cli.main(edit_args(repo, srv.url, "--json", allow=("bin.dat",)))
        d1 = receipt(capsys)
        rc2 = cli.main(edit_args(repo, srv.url, "--json", allow=("bad.txt",)))
        d2 = receipt(capsys)
    assert rc1 == 2 and d1["status"] == "error" and "NUL" in d1["detail"]
    assert rc2 == 2 and d2["status"] == "error" and "UTF-8" in d2["detail"]
    assert srv.requests == []


@pytest.mark.parametrize("extra,expected_msg", [
    (["--max-preload-bytes", "0"], "--max-preload-bytes must be positive"),
    (["--max-preload-bytes", "-100"], "--max-preload-bytes must be positive"),
    (["--max-preload-bytes", "notanint"], "invalid int value"),
])
def test_invalid_max_preload_bytes_exit_2(repo, capsys, extra, expected_msg):
    assert cli.main(edit_args(repo, "http://127.0.0.1:9", *extra)) == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" not in err
    assert expected_msg in err


def test_edit_help_lists_max_preload_bytes():
    res = subprocess.run(
        [sys.executable, "-m", "hephaestus", "edit", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
    )
    assert res.returncode == 0
    assert "--max-preload-bytes" in res.stdout


# ---------------------------------------------------------------- 3. Dynamic OpenAI reasoning max_tokens


def test_derive_reasoning_max_tokens_behavior_and_validation():
    assert hasattr(client, "derive_reasoning_max_tokens")

    # Explicit max_tokens always wins.
    assert client.derive_reasoning_max_tokens(3000, max_tokens=2048) == 2048
    assert client.derive_reasoning_max_tokens(3000, num_ctx=32768, max_tokens=6000) == 6000

    # No num_ctx -> fallback to DEFAULT_REASONING_MAX_TOKENS.
    assert client.derive_reasoning_max_tokens(3000) == client.DEFAULT_REASONING_MAX_TOKENS

    # Context-aware headroom scales above 4096 for large num_ctx and shrinks with prompt size.
    m32_small = client.derive_reasoning_max_tokens(1500, num_ctx=32768)
    m32_large = client.derive_reasoning_max_tokens(60_000, num_ctx=32768)
    m64_small = client.derive_reasoning_max_tokens(1500, num_ctx=65536)
    assert client.DEFAULT_REASONING_MAX_TOKENS < m32_small < 32768
    assert m32_large < m32_small
    assert m64_small > m32_small

    # Small num_ctx or oversized prompt stays bounded in [1, num_ctx].
    m_small_ctx = client.derive_reasoning_max_tokens(3000, num_ctx=2048)
    assert 1 <= m_small_ctx < 2048
    m_overflow = client.derive_reasoning_max_tokens(50_000, num_ctx=1024)
    assert 1 <= m_overflow <= 1024

    for bad_args, bad_kwargs in (
        ((-1,), {}),
        ((True,), {}),
        ((100,), {"num_ctx": 0}),
        ((100,), {"num_ctx": -5}),
        ((100,), {"num_ctx": True}),
        ((100,), {"max_tokens": 0}),
        ((100,), {"max_tokens": True}),
    ):
        with pytest.raises(ValueError):
            client.derive_reasoning_max_tokens(*bad_args, **bad_kwargs)


def test_openai_reasoning_effort_scales_max_tokens_with_num_ctx(repo, fake_model):
    assert hasattr(client, "derive_reasoning_max_tokens")
    with fake_model(FIX, openai_shape=True) as srv:
        rc = cli.main(edit_args(
            repo,
            srv.url + "/v1",
            "--reasoning-effort", "high",
            "--num-ctx", "32768",
            "--dry-run",
        ))
    assert rc == 0
    _, body = srv.requests[0]
    assert body["reasoning_effort"] == "high"
    assert body["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert client.DEFAULT_REASONING_MAX_TOKENS < body["max_tokens"] < 32768
    assert "num_ctx" not in body

    # Explicit --max-tokens still overrides derived value.
    with fake_model(FIX, openai_shape=True) as srv:
        rc2 = cli.main(edit_args(
            repo,
            srv.url + "/v1",
            "--reasoning-effort", "high",
            "--num-ctx", "32768",
            "--max-tokens", "6000",
            "--dry-run",
        ))
    assert rc2 == 0
    _, body2 = srv.requests[0]
    assert body2["max_tokens"] == 6000
    assert "num_ctx" not in body2

    # Without --reasoning-effort or --max-tokens, OpenAI body omits max_tokens even with --num-ctx.
    with fake_model(FIX, openai_shape=True) as srv:
        rc3 = cli.main(edit_args(repo, srv.url + "/v1", "--num-ctx", "32768", "--dry-run"))
    assert rc3 == 0
    _, body3 = srv.requests[0]
    assert "max_tokens" not in body3
    assert "num_ctx" not in body3


# ---------------------------------------------------------------- 4. Single source of truth for MAX_EDITS


def test_prompt_max_edits_single_source_of_truth():
    assert hasattr(prompt, "MAX_EDITS")
    assert prompt.MAX_EDITS is edits.MAX_EDITS
    assert f"Return at most {edits.MAX_EDITS} edits." in prompt.SYSTEM_PROMPT
    src = inspect.getsource(prompt)
    assert "Return at most 32 edits" not in src
    assert "MAX_EDITS" in src


def test_reasoning_margin_subtracts_and_preload_error_distinguishes_shared_vs_per_file(tmp_path):
    assert hasattr(client, "derive_reasoning_max_tokens")
    assert hasattr(prompt, "PreloadBudgetError")
    assert hasattr(prompt, "preload_files")

    # m1: safety margin must be subtracted from num_ctx, never added
    derived = client.derive_reasoning_max_tokens(0, num_ctx=1000)
    assert 1 <= derived < 1000

    # m4: equal file/total budget reports "the preload budget of N bytes"
    target = tmp_path / "big.py"
    target.write_text("x" * 200, encoding="utf-8")
    with pytest.raises(prompt.PreloadBudgetError) as exc_shared:
        prompt.preload_files(tmp_path, ["big.py"], max_file_bytes=100, max_total_bytes=100, strict=True)
    assert "the preload budget of 100 bytes" in str(exc_shared.value)

    with pytest.raises(prompt.PreloadBudgetError) as exc_per_file:
        prompt.preload_files(tmp_path, ["big.py"], max_file_bytes=100, max_total_bytes=500, strict=True)
    assert "the per-file preload limit of 100 bytes" in str(exc_per_file.value)
