"""Strict parsing, validation and atomic application of structured search/replace edits."""
from __future__ import annotations

import difflib
import json
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MAX_EDITS = 32
FENCE_RE = re.compile(r"\x60\x60\x60(?:json)?\s*(\{.*?\})\s*\x60\x60\x60", re.DOTALL)


class EditError(ValueError):
    """The edit set is invalid or violates a safety rule."""


def extract_json_object(text: str) -> dict | None:
    """Parse a JSON object from raw model output (tolerating markdown fences or surrounding prose)."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    for candidate in (s, *(m.group(1) for m in FENCE_RE.finditer(s))):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def normalize_allowlist(root: Path, allowed: Sequence[str]) -> tuple[str, ...]:
    """Validate --allow entries: repo-relative, no traversal, no .git. Returns normalized posix paths."""
    if not allowed:
        raise EditError("at least one --allow path is required")
    out: list[str] = []
    for raw in allowed:
        if not isinstance(raw, str):
            raise EditError("allowed paths must be strings")
        clean = raw.strip().replace("\\", "/")
        p = PurePosixPath(clean)
        if not clean or clean.startswith("/") or Path(clean).is_absolute() or ".." in p.parts:
            raise EditError(f"invalid --allow path: {raw!r} (must be relative to the repository root)")
        parts = tuple(part for part in p.parts if part != ".")
        if not parts:
            raise EditError(f"invalid --allow path: {raw!r}")
        if ".git" in parts:
            raise EditError(f"invalid --allow path inside .git: {raw!r}")
        norm = "/".join(parts)
        if norm not in out:
            out.append(norm)
    return tuple(out)


def safe_target_path(root: Path, rel: str, allowed_files: Sequence[str]) -> Path:
    clean = rel.strip().replace("\\", "/")
    parts = tuple(part for part in PurePosixPath(clean).parts if part != ".")
    if not clean or clean.startswith("/") or Path(clean).is_absolute() or not parts or ".." in parts:
        raise EditError(f"unsafe path: {rel!r}")
    if ".git" in parts:
        raise EditError(f"refused edit inside .git: {rel!r}")
    norm = "/".join(parts)
    if norm not in set(allowed_files):
        raise EditError(f"path not in --allow list: {norm}")
    cur = root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise EditError(f"refused symlinked path: {norm}")
    target = (root / norm).resolve()
    if target == root or not target.is_relative_to(root):
        raise EditError(f"path escapes repository: {norm}")
    return target


def _check_fs_conflicts(root: Path, targets: list[Path]) -> None:
    target_set = set(targets)
    for target in targets:
        rel = target.relative_to(root).as_posix()
        if target.exists() and target.is_dir():
            raise EditError(f"target is a directory: {rel}")
        cur = target.parent
        while cur != root:
            if cur in target_set:
                raise EditError(f"file/directory conflict within edit batch: {rel}")
            if cur.exists() and not cur.is_dir():
                raise EditError(f"parent path is not a directory: {cur.relative_to(root).as_posix()}")
            if cur.is_symlink():
                raise EditError(f"refused symlinked path: {rel}")
            cur = cur.parent


def _read_text(path: Path, label: str) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EditError(f"{label} is not UTF-8 text") from exc


@dataclass
class StagedEdits:
    root: Path
    staged: dict[Path, str] = field(default_factory=dict)      # target -> new text
    originals: dict[Path, str | None] = field(default_factory=dict)  # target -> old text (None = new file)
    edits: int = 0

    @property
    def changed(self) -> list[Path]:
        return [t for t, text in self.staged.items() if self.originals.get(t) != text]

    def files_changed(self) -> list[str]:
        return sorted(t.relative_to(self.root).as_posix() for t in self.changed)


def stage_edits(root: Path, payload: object, allowed_files: Sequence[str]) -> StagedEdits:
    """Validate the whole edit set against the current tree without writing anything."""
    if not isinstance(payload, dict):
        raise EditError("edits payload must be a JSON object")
    edits = payload.get("edits")
    if not isinstance(edits, list) or not edits:
        raise EditError("no edits provided")
    if len(edits) > MAX_EDITS:
        raise EditError(f"too many edits ({len(edits)} > {MAX_EDITS})")
    root = Path(root).resolve()
    result = StagedEdits(root)
    staged = result.staged
    for idx, item in enumerate(edits):
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise EditError(f"edit[{idx}] missing string 'path'")
        target = safe_target_path(root, item["path"], allowed_files)
        if target.is_dir():
            raise EditError(f"edit[{idx}] target is a directory: {item['path']}")
        has_content = item.get("content") is not None
        has_old = item.get("old") is not None
        has_new = item.get("new") is not None
        if has_content and (has_old or has_new):
            raise EditError(f"edit[{idx}] ambiguous: cannot combine 'content' with 'old'/'new'")
        if has_content:
            if not isinstance(item["content"], str):
                raise EditError(f"edit[{idx}] 'content' must be a string")
            if target in staged:
                raise EditError(f"edit[{idx}] duplicate creation: {item['path']} is already staged")
            if target.exists():
                raise EditError(f"edit[{idx}] 'content' is for new files only; target already exists: {item['path']}")
            staged[target] = item["content"]
            result.originals[target] = None
        elif has_old or has_new:
            if not isinstance(item.get("old"), str) or not isinstance(item.get("new"), str):
                raise EditError(f"edit[{idx}] requires string 'old' and 'new'")
            if target in staged:
                current = staged[target]
            elif target.is_file():
                current = _read_text(target, item["path"])
                result.originals[target] = current
            else:
                raise EditError(f"edit[{idx}] target file does not exist: {item['path']}")
            old = item["old"]
            if not old:
                raise EditError(f"edit[{idx}] 'old' snippet is empty")
            count = current.count(old)
            if count != 1:
                raise EditError(f"edit[{idx}] 'old' matched {count} times in {item['path']} (need exactly 1)")
            staged[target] = current.replace(old, item["new"], 1)
        else:
            raise EditError(f"edit[{idx}] needs either ('old', 'new') or 'content'")
    _check_fs_conflicts(root, list(staged))
    result.edits = len(edits)
    if not result.changed:
        raise EditError("edits produced no change")
    return result


def render_patch(staged: StagedEdits) -> str:
    """Unified diff of the staged result (works for dry runs, before anything is written)."""
    chunks: list[str] = []
    for target in sorted(staged.changed, key=lambda p: p.relative_to(staged.root).as_posix()):
        rel = target.relative_to(staged.root).as_posix()
        old = staged.originals.get(target)
        new = staged.staged[target]
        chunks.append(f"diff --git a/{rel} b/{rel}\n")
        if old is None:
            chunks.append("new file mode 100644\n")
        old_lines = [] if old is None else old.splitlines(keepends=True)
        new_lines = new.splitlines(keepends=True)
        diff = list(difflib.unified_diff(old_lines, new_lines, fromfile="/dev/null" if old is None else f"a/{rel}",
                                         tofile=f"b/{rel}", lineterm="\n"))
        for line in diff:
            chunks.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(chunks)


def _write_temp_sibling(target: Path, data: bytes, mode: int | None) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=".hephaestus-", suffix=".tmp", dir=target.parent)
    tmp = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if mode is not None:
            os.chmod(tmp, mode)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_staged(staged: StagedEdits) -> None:
    """Write validated edits with rollback on any OSError.

    Existing targets' bytes and permission bits are snapshotted first. On failure, replaced targets are
    restored, newly created files/dirs/temp files are removed, and unrelated files are never touched.
    A failed rollback is reported explicitly. SIGKILL or power loss cannot be rolled back.
    """
    root = staged.root
    targets = {t: staged.staged[t] for t in staged.changed}
    originals: dict[Path, tuple[bytes, int]] = {}
    for target in targets:
        if target.is_file():
            originals[target] = (target.read_bytes(), stat.S_IMODE(target.stat().st_mode))
    created_dirs: list[Path] = []
    prepared: list[tuple[Path, Path]] = []
    applied: list[Path] = []
    try:
        for target, text in targets.items():
            missing: list[Path] = []
            cur = target.parent
            while cur != root and not cur.exists():
                missing.append(cur)
                cur = cur.parent
            for directory in reversed(missing):
                directory.mkdir()
                created_dirs.append(directory)
            mode = originals[target][1] if target in originals else None
            prepared.append((target, _write_temp_sibling(target, text.encode("utf-8"), mode)))
        for target, tmp in prepared:
            os.replace(tmp, target)
            applied.append(target)
    except OSError as exc:
        rollback_errors: list[str] = []
        applied_set = set(applied)
        for target, tmp in prepared:
            if target not in applied_set:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    rollback_errors.append(f"cleanup {tmp.name}: {cleanup_exc}")
        for target in reversed(applied):
            try:
                if target in originals:
                    orig_bytes, orig_mode = originals[target]
                    rb_tmp = _write_temp_sibling(target, orig_bytes, orig_mode)
                    try:
                        os.replace(rb_tmp, target)
                    except OSError:
                        rb_tmp.unlink(missing_ok=True)
                        raise
                else:
                    target.unlink(missing_ok=True)
            except OSError as rb_exc:
                rollback_errors.append(f"restore {target.relative_to(root).as_posix()}: {rb_exc}")
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError as dir_exc:
                rollback_errors.append(f"rmdir {directory.relative_to(root).as_posix()}: {dir_exc}")
        if rollback_errors:
            raise OSError(f"write failed ({exc}); rollback failed: {'; '.join(rollback_errors)}") from exc
        raise


def restore_originals(staged: StagedEdits) -> None:
    """Undo written edits (used when a later step such as the commit fails)."""
    undo = StagedEdits(staged.root)
    for target in staged.changed:
        old = staged.originals.get(target)
        if old is None:
            target.unlink(missing_ok=True)
            cur = target.parent
            while cur != staged.root and cur.is_dir() and not any(cur.iterdir()):
                cur.rmdir()
                cur = cur.parent
        else:
            undo.staged[target] = old
            undo.originals[target] = staged.staged[target]
    if undo.staged:
        write_staged(undo)
