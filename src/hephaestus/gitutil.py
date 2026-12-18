"""Small git helpers. Every call is an argv list (no shell)."""
from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

GIT_TIMEOUT = 120
COMMIT_IDENTITY = ("-c", "user.name=hephaestus", "-c", "user.email=hephaestus@localhost",
                   "-c", "commit.gpgsign=false")


class GitError(RuntimeError):
    """A git command failed or could not run, or the repository state is unsuitable."""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    return env


def git(repo: Path | None, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    argv = ["git", *(["-C", str(repo)] if repo is not None else []), *args]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, env=_env(), timeout=GIT_TIMEOUT,
                                stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git could not run: {type(exc).__name__}") from exc
    if check and result.returncode != 0:
        raise GitError(f"git {args[0] if args else ''} failed: {' '.join(result.stderr.split())[:300]}")
    return result


def repo_root(path: Path) -> Path:
    """Return the top level of the git work tree containing path."""
    path = Path(path).expanduser()
    if not path.is_dir():
        raise GitError(f"repository path is not a directory: {path}")
    res = git(path, "rev-parse", "--show-toplevel", check=False)
    if res.returncode != 0 or not res.stdout.strip():
        raise GitError(f"not a git repository: {path}")
    return Path(res.stdout.strip()).resolve()


def require_clean(root: Path) -> None:
    status = git(root, "status", "--porcelain", "--untracked-files=all").stdout
    if status.strip():
        raise GitError("working tree is not clean; commit or stash existing changes first")


def head_sha(root: Path) -> str | None:
    res = git(root, "rev-parse", "--verify", "-q", "HEAD", check=False)
    return res.stdout.strip() or None


def commit_files(root: Path, files: Sequence[str], message: str) -> str:
    """Stage and commit only the listed files. Returns the new commit SHA."""
    git(root, "add", "--", *files)
    git(root, *COMMIT_IDENTITY, "commit", "--quiet", "-m", message, "--", *files)
    sha = head_sha(root)
    if sha is None:
        raise GitError("commit did not produce a HEAD")
    return sha


def commit_message(goal: str) -> str:
    first = " ".join(goal.split()) or "apply edits"
    return "hephaestus: " + (first if len(first) <= 60 else first[:57] + "...")
