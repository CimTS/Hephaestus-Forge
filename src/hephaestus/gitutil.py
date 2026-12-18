"""Small git helpers. Every call is an argv list (no shell)."""
from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

GIT_TIMEOUT = 120
COMMIT_IDENTITY = ("-c", "user.name=hephaestus", "-c", "user.email=hephaestus@localhost",
                   "-c", "commit.gpgsign=false")


class GitError(RuntimeError):
    """A git command failed or could not run, or the repository state is unsuitable."""


@dataclass(frozen=True)
class TargetState:
    exists: bool
    is_symlink: bool = False
    is_dir: bool = False
    is_file: bool = False
    raw_bytes: bytes | None = None
    dev: int | None = None
    ino: int | None = None
    size: int | None = None
    mtime_ns: int | None = None
    mode: int | None = None


@dataclass(frozen=True)
class WorktreeSnapshot:
    head: str | None
    tree: str
    targets: dict[str, TargetState] = field(default_factory=dict)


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


def git_bytes(repo: Path | None, *args: str, check: bool = True,
              env: dict[str, str] | None = None) -> subprocess.CompletedProcess[bytes]:
    argv = ["git", *(["-C", str(repo)] if repo is not None else []), *args]
    try:
        result = subprocess.run(argv, capture_output=True, env=env if env is not None else _env(),
                                timeout=GIT_TIMEOUT, stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git could not run: {type(exc).__name__}") from exc
    if check and result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise GitError(f"git {args[0] if args else ''} failed: {' '.join(stderr.split())[:300]}")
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


def git_dirs(root: Path) -> tuple[Path, ...]:
    """Return resolved git metadata directories (.git dir and common dir)."""
    found: list[Path] = []
    for flag in ("--git-dir", "--git-common-dir"):
        res = git(root, "rev-parse", flag, check=False)
        if res.returncode == 0 and res.stdout.strip():
            raw = Path(res.stdout.strip())
            resolved = (raw if raw.is_absolute() else (root / raw)).resolve()
            if resolved not in found:
                found.append(resolved)
    return tuple(found)


def require_clean(root: Path) -> None:
    status = git(root, "status", "--porcelain", "--untracked-files=all").stdout
    if status.strip():
        raise GitError("working tree is not clean; commit or stash existing changes first")


def head_sha(root: Path) -> str | None:
    res = git(root, "rev-parse", "--verify", "-q", "HEAD", check=False)
    return res.stdout.strip() or None


def index_tree(root: Path) -> str:
    return git(root, "write-tree").stdout.strip()


def _inspect_target(root: Path, rel: str) -> TargetState:
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            return TargetState(exists=True, is_symlink=True)
    if not cur.exists():
        return TargetState(exists=False)
    if cur.is_dir():
        return TargetState(exists=True, is_dir=True)
    if cur.is_file():
        st = cur.lstat()
        return TargetState(
            exists=True,
            is_file=True,
            raw_bytes=cur.read_bytes(),
            dev=st.st_dev,
            ino=st.st_ino,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            mode=stat.S_IMODE(st.st_mode),
        )
    return TargetState(exists=True)


def snapshot_worktree(root: Path, allowed: Sequence[str]) -> WorktreeSnapshot:
    """Verify the worktree is clean and capture HEAD, index tree, and allowed-target identities."""
    require_clean(root)
    targets = {rel: _inspect_target(root, rel) for rel in allowed}
    return WorktreeSnapshot(head=head_sha(root), tree=index_tree(root), targets=targets)


def verify_snapshot(root: Path, snapshot: WorktreeSnapshot) -> None:
    """Refuse to proceed if HEAD, index, status, or any allowed target changed since snapshot."""
    if git(root, "status", "--porcelain", "--untracked-files=all").stdout.strip():
        raise GitError("repository changed during run; refusing stale edit plan")
    if head_sha(root) != snapshot.head:
        raise GitError("repository changed during run; refusing stale edit plan")
    if index_tree(root) != snapshot.tree:
        raise GitError("repository changed during run; refusing stale edit plan")
    for rel, expected in snapshot.targets.items():
        if _inspect_target(root, rel) != expected:
            raise GitError("repository changed during run; refusing stale edit plan")


def restore_index(root: Path, base_head: str | None, files: Sequence[str]) -> None:
    """Restore only the listed paths in the git index back to base_head."""
    if not files:
        return
    if base_head is not None:
        git(root, "reset", "-q", base_head, "--", *files)
    else:
        git(root, "rm", "--cached", "-q", "-f", "--ignore-unmatch", "--", *files)


def _committed_files(root: Path, base_head: str | None, sha: str) -> list[str]:
    if base_head is not None:
        out = git_bytes(root, "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", base_head, sha).stdout
    else:
        out = git_bytes(root, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "-z", sha).stdout
    return sorted(part.decode("utf-8", errors="surrogateescape") for part in out.split(b"\x00") if part)


def _rollback_divergent_commit(root: Path, base_head: str, paths: Sequence[str]) -> None:
    git(root, "reset", "--mixed", "-q", base_head)
    for rel in sorted(set(paths)):
        in_base = git(root, "cat-file", "-e", f"{base_head}:{rel}", check=False).returncode == 0
        if in_base:
            git(root, "checkout", base_head, "--", rel)
        else:
            target = root / rel
            if target.exists() or target.is_symlink():
                target.unlink(missing_ok=True)
            cur = target.parent
            while cur != root and cur.is_dir() and not any(cur.iterdir()):
                cur.rmdir()
                cur = cur.parent


def commit_files(root: Path, files: Sequence[str], message: str, *,
                 base_head: str | None = None,
                 expected_bytes: dict[str, bytes] | None = None) -> str:
    """Stage and commit only the listed files, verifying hooks did not widen scope or mutate content."""
    git(root, "add", "--", *files)
    git(root, *COMMIT_IDENTITY, "commit", "--quiet", "-m", message, "--", *files)
    sha = head_sha(root)
    if sha is None:
        raise GitError("commit did not produce a HEAD")

    if expected_bytes is not None:
        planned = sorted(files)
        committed = _committed_files(root, base_head, sha)
        problems: list[str] = []
        if committed != planned:
            extra = sorted(set(committed) - set(planned))
            missing = sorted(set(planned) - set(committed))
            if extra:
                problems.append(f"unexpected committed files: {', '.join(extra)}")
            if missing:
                problems.append(f"missing planned files: {', '.join(missing)}")
        else:
            mutated = [
                rel for rel in planned
                if git_bytes(root, "show", f"{sha}:{rel}").stdout != expected_bytes[rel]
            ]
            if mutated:
                problems.append(f"committed content differed from planned edits: {', '.join(mutated)}")
        if git(root, "status", "--porcelain", "--untracked-files=all").stdout.strip():
            problems.append("working tree or index left dirty after commit")

        if problems:
            reason = "; ".join(problems)
            if base_head is not None:
                _rollback_divergent_commit(root, base_head, [*committed, *planned])
                raise GitError(
                    f"commit rejected: git hook diverged from planned scope ({reason}); "
                    f"rolled back to {base_head[:12]}"
                )
            raise GitError(f"commit {sha[:12]} diverged from planned scope ({reason})")
    return sha


def commit_message(goal: str) -> str:
    first = " ".join(goal.split()) or "apply edits"
    return "hephaestus: " + (first if len(first) <= 60 else first[:57] + "...")
