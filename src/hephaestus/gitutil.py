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
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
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
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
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


class IncompleteRollback(GitError):
    """Rollback after a failed or divergent commit could not be verified as complete."""

    def __init__(self, detail: str, residual_paths: list[str], commit_sha: str | None,
                 head_restored: bool):
        super().__init__(detail)
        self.residual_paths = residual_paths
        self.commit_sha = commit_sha
        self.head_restored = head_restored


def status_paths(root: Path) -> list[str]:
    """Sorted paths reported by git status --porcelain --untracked-files=all (rename sources included)."""
    out = git_bytes(root, "status", "--porcelain", "-z", "--untracked-files=all").stdout
    records = [rec for rec in out.split(b"\x00")]
    paths: set[str] = set()
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if len(rec) < 4:
            continue
        paths.add(rec[3:].decode("utf-8", errors="surrogateescape"))
        if rec[0:1] in (b"R", b"C") and i < len(records) and records[i]:
            paths.add(records[i].decode("utf-8", errors="surrogateescape"))
            i += 1
    return sorted(paths)


def staged_paths(root: Path) -> list[str]:
    """Paths whose index entry differs from HEAD (compared with the empty tree on an unborn HEAD)."""
    out = git_bytes(root, "diff", "--cached", "--name-only", "-z").stdout
    return sorted(part.decode("utf-8", errors="surrogateescape") for part in out.split(b"\x00") if part)


def check_rollback(root: Path, base_head: str | None) -> tuple[bool, list[str], str | None]:
    """Return (complete, residual_paths, current HEAD). Complete only if HEAD is back at base_head
    (unborn when base_head is None), the index matches HEAD, and the worktree status is empty."""
    head = head_sha(root)
    residual = status_paths(root)
    staged = staged_paths(root)
    complete = head == base_head and not staged and not residual
    return complete, sorted(set(residual) | set(staged)), head


def rollback_head(root: Path, base_head: str | None, landed: str | None) -> None:
    """Move HEAD back to base_head and reset the index to it, without touching the working tree.

    Only acts when HEAD is still the commit this run landed, so a concurrent HEAD change is left alone.
    """
    if landed is None or head_sha(root) != landed:
        return
    if base_head is not None:
        git(root, "reset", "--mixed", "-q", base_head, check=False)
    else:
        git(root, "update-ref", "-d", "HEAD", check=False)
        if head_sha(root) is None:
            git(root, "read-tree", "--empty", check=False)


def _rollback_planned_worktree(root: Path, base_head: str | None, planned: Sequence[str]) -> None:
    """Restore working-tree content of planned paths only; never touch paths outside the plan."""
    for rel in sorted(set(planned)):
        target = root / rel
        in_base = base_head is not None and git(
            root, "cat-file", "-e", f"{base_head}:{rel}", check=False).returncode == 0
        if in_base:
            git(root, "checkout", base_head, "--", rel, check=False)
        else:
            if target.is_symlink() or target.is_file():
                target.unlink(missing_ok=True)
            cur = target.parent
            while cur != root and cur.is_dir() and not any(cur.iterdir()):
                cur.rmdir()
                cur = cur.parent


def finish_rollback(root: Path, base_head: str | None, planned: Sequence[str], landed: str | None,
                    reason: str) -> None:
    """Roll back HEAD (if this run moved it) and planned paths, then verify the rollback completely.

    Raises IncompleteRollback unless HEAD, index and worktree are all back at the pre-run state.
    """
    rollback_head(root, base_head, landed)
    if head_sha(root) == base_head:
        _rollback_planned_worktree(root, base_head, planned)
        restore_index(root, base_head, planned)
    complete, residual, head = check_rollback(root, base_head)
    if complete:
        return
    base_label = base_head[:12] if base_head is not None else "the unborn HEAD"
    if head == base_head:
        state = f"HEAD is back at {base_label}"
    else:
        state = f"HEAD is still at commit {head[:12] if head else 'none'} (not restored to {base_label})"
    listed = ", ".join(residual) if residual else "none"
    raise IncompleteRollback(
        f"{reason}; rollback incomplete: {state}, but residual paths remain outside the planned "
        f"scope and were left untouched: {listed}" if residual else
        f"{reason}; rollback incomplete: {state}",
        residual, None if head == base_head else head, head == base_head,
    )


def commit_files(root: Path, files: Sequence[str], message: str, *,
                 base_head: str | None = None,
                 expected_bytes: dict[str, bytes] | None = None) -> str:
    """Stage and commit only the listed files, verifying hooks did not widen scope or mutate content."""
    try:
        git(root, "add", "--", *files)
        git(root, *COMMIT_IDENTITY, "commit", "--quiet", "-m", message, "--", *files)
    except (GitError, ValueError) as exc:
        landed = head_sha(root)
        finish_rollback(root, base_head, files, landed if landed != base_head else None,
                        f"commit failed: {exc}")
        if isinstance(exc, GitError):
            raise
        raise GitError(f"commit failed: {exc}") from exc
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
            reason = f"commit rejected: git hook diverged from planned scope ({'; '.join(problems)})"
            finish_rollback(root, base_head, planned, sha, reason)
            base_label = base_head[:12] if base_head is not None else "unborn HEAD"
            raise GitError(f"{reason}; rolled back to {base_label}")
    return sha


def commit_message(goal: str) -> str:
    first = " ".join(goal.split()) or "apply edits"
    return "hephaestus: " + (first if len(first) <= 60 else first[:57] + "...")
