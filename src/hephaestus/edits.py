"""Strict parsing, validation and atomic application of structured search/replace edits."""
from __future__ import annotations

import io
import json
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from hephaestus import gitutil

MAX_EDITS = 32
_LINE_NUM_PREFIX_RE = re.compile(r"^\d+: ")
_GIT_SHORT_NAME_RE = re.compile(r"^\.?git~\d+$", re.IGNORECASE)


def is_git_metadata_part(part: str) -> bool:
    """True for `.git` and platform aliases such as `.GIT`, `.git.`, and `git~1`."""
    stripped = part.rstrip(" .")
    if stripped.lower() == ".git":
        return True
    return _GIT_SHORT_NAME_RE.fullmatch(stripped) is not None


def default_create_mode() -> int:
    """Permission bits for a newly created regular file: 0o666 with the process umask cleared."""
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


class EditError(ValueError):
    """The edit set is invalid or violates a safety rule."""


def extract_json_object(text: str) -> dict | None:
    """Parse a JSON object from raw model output (tolerating markdown fences or surrounding prose)."""
    if not isinstance(text, str):
        return None
    # Parse the entire object span once. Picking a fence independently can
    # silently select one of several competing edit sets.
    opening = re.search(r"[\[{]", text)
    if not opening:
        return None
    end = max(text.rfind("}"), text.rfind("]"))
    try:
        obj = json.loads(text[opening.start() : end + 1])
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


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
        if any(is_git_metadata_part(part) for part in parts):
            raise EditError(f"invalid --allow path inside .git: {raw!r}")
        norm = "/".join(parts)
        if norm not in out:
            out.append(norm)
    return tuple(out)


def normalize_context_paths(root: Path, paths: Sequence[str]) -> tuple[str, ...]:
    """Validate read-only --context entries with repo-root, non-symlink and non-.git guards."""
    if not paths:
        return ()
    root = Path(root).resolve()
    out: list[str] = []
    for raw in paths:
        if not isinstance(raw, str):
            raise EditError("--context paths must be strings")
        clean = raw.strip().replace("\\", "/")
        p = PurePosixPath(clean)
        if not clean or clean.startswith("/") or Path(clean).is_absolute() or ".." in p.parts:
            raise EditError(f"invalid --context path: {raw!r} (must be relative to the repository root)")
        parts = tuple(part for part in p.parts if part != ".")
        if not parts:
            raise EditError(f"invalid --context path: {raw!r}")
        if any(is_git_metadata_part(part) for part in parts):
            raise EditError(f"invalid --context path inside .git: {raw!r}")
        norm = "/".join(parts)
        cur = root
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                raise EditError(f"refused symlinked --context path: {norm}")
        target = (root / norm).resolve()
        if target == root or not target.is_relative_to(root):
            raise EditError(f"--context path escapes repository: {norm}")
        if not cur.exists():
            raise EditError(f"--context file does not exist: {norm}")
        if cur.is_dir():
            raise EditError(f"--context path is a directory: {norm}")
        if not cur.is_file():
            raise EditError(f"--context path is not a regular file: {norm}")
        if norm not in out:
            out.append(norm)
    return tuple(out)


def safe_target_path(root: Path, rel: str, allowed_files: Sequence[str]) -> Path:
    clean = rel.strip().replace("\\", "/")
    parts = tuple(part for part in PurePosixPath(clean).parts if part != ".")
    if not clean or clean.startswith("/") or Path(clean).is_absolute() or not parts or ".." in parts:
        raise EditError(f"unsafe path: {rel!r}")
    if any(is_git_metadata_part(part) for part in parts):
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


def _verify_no_symlinks(root: Path, target: Path) -> None:
    rel = target.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise EditError(f"refused symlinked path: {rel.as_posix()}")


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


def _validate_text(text: str, label: str) -> bytes:
    if "\x00" in text:
        raise EditError(f"{label} contains NUL bytes (binary files are not supported)")
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise EditError(f"{label} contains invalid Unicode that cannot be encoded as UTF-8") from exc


def _read_text(path: Path, label: str) -> tuple[str, bytes, int]:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise EditError(f"{label} contains NUL bytes (binary files are not supported)")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise EditError(f"{label} is not UTF-8 text") from exc
    return text, raw, stat.S_IMODE(path.stat().st_mode)


@dataclass
class StagedEdits:
    root: Path
    staged: dict[Path, str] = field(default_factory=dict)            # target -> new text
    originals: dict[Path, str | None] = field(default_factory=dict)  # target -> old text (None = new file)
    staged_bytes: dict[Path, bytes] = field(default_factory=dict)    # target -> validated UTF-8 bytes
    original_bytes: dict[Path, bytes] = field(default_factory=dict)  # target -> original raw bytes
    original_modes: dict[Path, int] = field(default_factory=dict)    # target -> original file mode
    deleted: set[Path] = field(default_factory=set)                  # targets marked for deletion
    edits: int = 0
    created_dirs: list[Path] = field(default_factory=list)

    @property
    def changed(self) -> list[Path]:
        modified = [t for t, text in self.staged.items() if self.originals.get(t) != text]
        return modified + sorted(self.deleted, key=lambda p: p.as_posix())

    def files_changed(self) -> list[str]:
        return sorted(t.relative_to(self.root).as_posix() for t in self.changed)


def _is_pure_crlf(text: str) -> bool:
    return "\r\n" in text and "\n" not in text.replace("\r\n", "")


_HINT_PREVIEW_CHARS = 60


def _clip_hint_text(text: str) -> str:
    if len(text) <= _HINT_PREVIEW_CHARS:
        return text
    return text[: _HINT_PREVIEW_CHARS - 3] + "..."


def file_lines(text: str) -> list[str]:
    """Only LF and CRLF are file line endings. Other separators are content."""
    return text.replace("\r\n", "\n").removesuffix("\n").split("\n") if text else []


def _mismatch_hint(current: str, old: str) -> str:
    """Return an actionable diagnostic suffix when an 'old' snippet matches 0 times."""
    cur_norm = current.replace("\r\n", "\n")
    old_norm = old.replace("\r\n", "\n")
    old_lines = file_lines(old)
    cur_lines = file_lines(current)
    if not old_lines:
        return ""

    if any(_LINE_NUM_PREFIX_RE.match(line) for line in old_lines):
        stripped = "\n".join(_LINE_NUM_PREFIX_RE.sub("", line, count=1) for line in old_lines)
        non_empty = [line for line in old_lines if line.strip()]
        if (stripped and stripped != old_norm and stripped in cur_norm) or (
            non_empty and all(_LINE_NUM_PREFIX_RE.match(line) for line in non_empty)
        ):
            return (
                "; hint: 'old' appears to include 'N: ' line-number prefixes from the prompt — "
                "omit them and copy raw file text"
            )

    if any(line.strip() for line in old_lines):
        old_stripped = [line.strip() for line in old_lines]
        cur_stripped = [line.strip() for line in cur_lines]
        window = len(old_lines)
        if window <= len(cur_lines):
            matches = [
                idx + 1
                for idx in range(len(cur_stripped) - window + 1)
                if cur_stripped[idx : idx + window] == old_stripped
            ]
            if not matches:
                old_ws = [" ".join(line.split()) for line in old_lines]
                cur_ws = [" ".join(line.split()) for line in cur_lines]
                matches = [
                    idx + 1
                    for idx in range(len(cur_ws) - window + 1)
                    if cur_ws[idx : idx + window] == old_ws
                ]
            if len(matches) == 1:
                actual = _clip_hint_text(cur_lines[matches[0] - 1])
                return (
                    f"; hint: whitespace/indentation differs near line {matches[0]} "
                    f"(actual={actual!r}; copy exact indentation and spacing)"
                )
            if len(matches) > 1:
                listed = ", ".join(str(ln) for ln in matches[:3])
                return (
                    f"; hint: whitespace/indentation differs near lines {listed} "
                    "(copy exact indentation and spacing)"
                )
        for candidate in old_stripped:
            if not candidate:
                continue
            if candidate in cur_stripped:
                ln = cur_stripped.index(candidate) + 1
                actual = _clip_hint_text(cur_lines[ln - 1])
                return (
                    f"; hint: snippet diverged near line {ln} "
                    f"(actual={actual!r}; copy exact consecutive lines)"
                )
        first_non_empty = next(line for line in old_stripped if line)
        return f"; hint: line {_clip_hint_text(first_non_empty)!r} not found in file"
    return ""



def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _apply_uniform_indent_fallback(
    current: str, old: str, new: str, *, legacy_json: bool = False
) -> str | None:
    """Strictly fail-closed unique line-stripped uniform indentation fallback for text files.

    JSON callers pass legacy_json=True to keep the historical .json behavior: the shift is
    taken from the first non-empty line only and an underflowing line is clamped to column
    zero (JSON ignores indentation, and the result must still parse). Every other file
    requires one uniform shift and rejects a line pushed below column zero.
    """
    old_lines = file_lines(old)
    if not any(line.strip() for line in old_lines):
        return None
    cur_lines_keep = io.StringIO(current).readlines()
    cur_lines = file_lines(current)
    window = len(old_lines)
    old_stripped = [line.strip() for line in old_lines]
    cur_stripped = [line.strip() for line in cur_lines]
    matches = [
        idx
        for idx in range(len(cur_stripped) - window + 1)
        if cur_stripped[idx : idx + window] == old_stripped
    ]
    if len(matches) != 1:
        return None
    start = matches[0]
    matched_lines = cur_lines[start : start + window]
    new_lines = file_lines(new)
    checked = matched_lines + old_lines + new_lines
    if any("\t" in _leading_ws(line) for line in checked):
        return None
    if not legacy_json and any(actual.lstrip(" ") != expected.lstrip(" ")
                               for actual, expected in zip(matched_lines, old_lines)):
        return None
    deltas = [
        len(_leading_ws(cur_lines[start + i])) - len(_leading_ws(line))
        for i, line in enumerate(old_lines)
        if line.strip()
    ]
    if not legacy_json and len(set(deltas)) != 1:
        return None
    delta = deltas[0]
    matched_slice = cur_lines_keep[start : start + window]
    eol = "\r\n" if any(line.endswith("\r\n") for line in matched_slice) else "\n"
    last_has_eol = matched_slice[-1].endswith(("\r\n", "\n"))
    reindented: list[str] = []
    for i, line in enumerate(new_lines):
        if line.strip(" "):
            lead = len(_leading_ws(line)) + delta
            if lead < 0:
                if not legacy_json:
                    return None
                lead = 0
            body = (" " * lead) + line.lstrip(" ")
        else:
            body = ""
        suffix = eol if (i < len(new_lines) - 1 or last_has_eol) else ""
        reindented.append(body + suffix)
    return "".join(cur_lines_keep[:start]) + "".join(reindented) + "".join(cur_lines_keep[start + window :])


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
        has_delete = item.get("delete") is not None
        has_content = item.get("content") is not None
        has_old = item.get("old") is not None
        has_new = item.get("new") is not None
        if has_delete and (has_content or has_old or has_new):
            raise EditError(f"edit[{idx}] ambiguous: cannot combine 'delete' with 'content' or 'old'/'new'")
        if has_content and (has_old or has_new):
            raise EditError(f"edit[{idx}] ambiguous: cannot combine 'content' with 'old'/'new'")
        if has_delete:
            if item["delete"] is not True:
                raise EditError(f"edit[{idx}] 'delete' must be true")
            if target in result.deleted:
                raise EditError(f"edit[{idx}] duplicate delete: {item['path']} is already marked for deletion")
            if target in staged:
                raise EditError(f"edit[{idx}] cannot delete {item['path']} after modifying it in the same edit batch")
            if not target.exists():
                raise EditError(f"edit[{idx}] target file does not exist: {item['path']}")
            if target.is_symlink() or not target.is_file():
                raise EditError(f"edit[{idx}] target is not a regular file: {item['path']}")
            st = target.lstat()
            result.deleted.add(target)
            result.original_bytes[target] = target.read_bytes()
            result.original_modes[target] = stat.S_IMODE(st.st_mode)
        elif has_content:
            if not isinstance(item["content"], str):
                raise EditError(f"edit[{idx}] 'content' must be a string")
            if target in result.deleted:
                raise EditError(
                    f"edit[{idx}] cannot create {item['path']} after deleting it in the same edit batch "
                    "(use 'old'/'new' to modify an existing file)"
                )
            if target in staged:
                raise EditError(f"edit[{idx}] duplicate creation: {item['path']} is already staged")
            if target.exists():
                if target.is_symlink() or not target.is_file():
                    raise EditError(f"edit[{idx}] target is not a regular file: {item['path']}")
                st = target.lstat()
                if st.st_size != 0:
                    raise EditError(
                        f"edit[{idx}] 'content' is for new or empty files only; target already exists: "
                        f"{item['path']} (use 'old'/'new' to edit an existing non-empty file)"
                    )
                _validate_text(item["content"], item["path"])
                staged[target] = item["content"]
                result.originals[target] = ""
                result.original_bytes[target] = b""
                result.original_modes[target] = stat.S_IMODE(st.st_mode)
            else:
                _validate_text(item["content"], item["path"])
                staged[target] = item["content"]
                result.originals[target] = None
        elif has_old or has_new:
            if not isinstance(item.get("old"), str) or not isinstance(item.get("new"), str):
                raise EditError(f"edit[{idx}] requires string 'old' and 'new'")
            _validate_text(item["old"], item["path"])
            _validate_text(item["new"], item["path"])
            if target in result.deleted:
                raise EditError(f"edit[{idx}] cannot edit {item['path']} after deleting it in the same edit batch")
            if target in staged:
                current = staged[target]
            elif target.is_file():
                current, raw_orig, mode = _read_text(target, item["path"])
                result.originals[target] = current
                result.original_bytes[target] = raw_orig
                result.original_modes[target] = mode
            elif target.exists():
                raise EditError(f"edit[{idx}] target is not a regular file: {item['path']}")
            else:
                raise EditError(
                    f"edit[{idx}] target file does not exist: {item['path']} "
                    "(use 'content' instead of 'old'/'new' to create a new file)"
                )
            old = item["old"]
            new = item["new"]
            if not old:
                raise EditError(f"edit[{idx}] 'old' snippet is empty")
            snippet = old
            count = current.count(snippet)
            if count == 0 and "\r\n" in current and "\r" not in old and "\n" in old:
                snippet = old.replace("\n", "\r\n")
                count = current.count(snippet)
            if count == 0:
                is_json = target.suffix.lower() == ".json"
                candidate = _apply_uniform_indent_fallback(current, old, new, legacy_json=is_json)
                if candidate is not None:
                    if is_json:
                        try:
                            json.loads(candidate)
                        except ValueError as exc:
                            raise EditError(
                                f"edit[{idx}] JSON indentation fallback produced invalid JSON in {item['path']}: {exc}"
                            ) from exc
                    staged[target] = candidate
                    continue
            if count != 1:
                hint = _mismatch_hint(current, old) if count == 0 else ""
                raise EditError(
                    f"edit[{idx}] 'old' matched {count} times in {item['path']} (need exactly 1){hint}"
                )
            # str.count only counts disjoint matches. A second start can lie inside the first.
            if current.find(snippet) != current.rfind(snippet):
                raise EditError(f"edit[{idx}] 'old' has overlapping matches in {item['path']} (need exactly 1)")
            preserve_crlf = snippet != old or _is_pure_crlf(current)
            if preserve_crlf and "\n" in new and "\r" not in new:
                new = new.replace("\n", "\r\n")
            staged[target] = current.replace(snippet, new, 1)
        else:
            raise EditError(f"edit[{idx}] needs ('old', 'new'), 'content', or 'delete': true")
    _check_fs_conflicts(root, list(staged) + list(result.deleted))
    for target, text in staged.items():
        rel = target.relative_to(root).as_posix()
        result.staged_bytes[target] = _validate_text(text, rel)
    result.edits = len(edits)
    if not result.changed:
        raise EditError("edits produced no change")
    return result


def _clean_git_diff_header(raw: bytes, is_new: bool, is_deleted: bool = False) -> bytes:
    """Normalize git diff --no-index header (fix /dev/null a/ or b/ prefix and strip index line)."""
    lines = raw.split(b"\n")
    out: list[bytes] = []
    in_header = True
    for idx, line in enumerate(lines):
        if in_header:
            if idx == 0 and line.startswith(b"diff --git "):
                rest = line[len(b"diff --git "):]
                if is_new:
                    if rest.startswith(b'"b/'):
                        line = b'diff --git "a/' + rest[3:]
                    elif rest.startswith(b"b/"):
                        line = b"diff --git a/" + rest[2:]
                elif is_deleted and len(rest) % 2 == 1:
                    mid = len(rest) // 2
                    left, sep, right = rest[:mid], rest[mid : mid + 1], rest[mid + 1 :]
                    if sep == b" " and left == right:
                        if right.startswith(b'"a/'):
                            line = b"diff --git " + left + b' "b/' + right[3:]
                        elif right.startswith(b"a/"):
                            line = b"diff --git " + left + b" b/" + right[2:]
            if line.startswith(b"index "):
                continue
            if line.startswith((b"--- ", b"@@ ")):
                in_header = False
        out.append(line)
    return b"\n".join(out)


def render_patch(staged: StagedEdits) -> str:
    """Git-compatible unified diff of the staged result (side-effect-free for dry runs)."""
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "LC_ALL": "C",
    }
    chunks: list[bytes] = []
    with tempfile.TemporaryDirectory(prefix="hephaestus-diff-") as td:
        tmp_root = Path(td)
        for target in sorted(staged.changed, key=lambda p: p.relative_to(staged.root).as_posix()):
            rel = target.relative_to(staged.root).as_posix()
            is_deleted = target in staged.deleted
            old = staged.originals.get(target)
            if is_deleted:
                old_bytes = staged.original_bytes[target]
                src_path = tmp_root / "a" / rel
                src_path.parent.mkdir(parents=True, exist_ok=True)
                src_path.write_bytes(old_bytes)
                if target in staged.original_modes:
                    os.chmod(src_path, staged.original_modes[target])
                src_arg = f"a/{rel}"
                dst_arg = "/dev/null"
            else:
                new_bytes = staged.staged_bytes.get(target)
                if new_bytes is None:
                    new_bytes = _validate_text(staged.staged[target], rel)
                dst_path = tmp_root / "b" / rel
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                dst_path.write_bytes(new_bytes)
                if old is None:
                    src_arg = "/dev/null"
                else:
                    old_bytes = staged.original_bytes.get(target)
                    if old_bytes is None:
                        old_bytes = old.encode("utf-8", errors="strict")
                    src_path = tmp_root / "a" / rel
                    src_path.parent.mkdir(parents=True, exist_ok=True)
                    src_path.write_bytes(old_bytes)
                    if target in staged.original_modes:
                        os.chmod(src_path, staged.original_modes[target])
                        os.chmod(dst_path, staged.original_modes[target])
                    src_arg = f"a/{rel}"
                dst_arg = f"b/{rel}"
            res = gitutil.git_bytes(
                tmp_root,
                "diff", "--no-index", "--no-ext-diff", "--no-color",
                "--src-prefix=", "--dst-prefix=", "--", src_arg, dst_arg,
                check=False,
                env=env,
            )
            if res.returncode not in (0, 1):
                stderr = res.stderr.decode("utf-8", errors="replace").strip()
                raise EditError(f"failed to render diff for {rel}: {stderr[:200]}")
            chunks.append(_clean_git_diff_header(res.stdout, is_new=(not is_deleted and old is None),
                                                 is_deleted=is_deleted))
    return b"".join(chunks).decode("utf-8", errors="strict")


def _write_temp_sibling(target: Path, data: bytes, mode: int | None) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=".hephaestus-", suffix=".tmp", dir=target.parent)
    tmp = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, default_create_mode() if mode is None else mode)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_staged(staged: StagedEdits) -> None:
    """Write validated edits with rollback on any failure.

    All payloads are validated and encoded before any filesystem mutation. Existing targets' bytes
    and permission bits are snapshotted first. On failure, replaced targets are restored, newly
    created files/dirs and temp siblings are removed, and rollback failures are surfaced explicitly.
    """
    root = staged.root
    write_targets = {t: staged.staged[t] for t in staged.changed if t not in staged.deleted}
    delete_targets = [t for t in staged.changed if t in staged.deleted]
    if not write_targets and not delete_targets:
        return
    encoded: dict[Path, bytes] = {}
    for target, text in write_targets.items():
        rel = target.relative_to(root).as_posix()
        _verify_no_symlinks(root, target)
        encoded[target] = staged.staged_bytes[target] if target in staged.staged_bytes else _validate_text(text, rel)
    for target in delete_targets:
        rel = target.relative_to(root).as_posix()
        _verify_no_symlinks(root, target)
        if not target.exists():
            raise EditError(f"target file does not exist: {rel}")
        if target.is_dir():
            raise EditError(f"target is a directory: {rel}")
        if not target.is_file():
            raise EditError(f"target is not a regular file: {rel}")

    originals: dict[Path, tuple[bytes, int]] = {}
    for target in (*write_targets, *delete_targets):
        if target.is_file():
            orig_bytes = staged.original_bytes[target] if target in staged.original_bytes else target.read_bytes()
            orig_mode = (
                staged.original_modes[target]
                if target in staged.original_modes
                else stat.S_IMODE(target.stat().st_mode)
            )
            originals[target] = (orig_bytes, orig_mode)
    created_dirs: list[Path] = []
    prepared: list[tuple[Path, Path]] = []
    applied: list[Path] = []
    try:
        for target, data in encoded.items():
            _verify_no_symlinks(root, target)
            missing: list[Path] = []
            cur = target.parent
            while cur != root and not cur.exists():
                missing.append(cur)
                cur = cur.parent
            for directory in reversed(missing):
                directory.mkdir()
                created_dirs.append(directory)
            mode = originals[target][1] if target in originals else None
            prepared.append((target, _write_temp_sibling(target, data, mode)))
        for target, tmp in prepared:
            _verify_no_symlinks(root, target)
            os.replace(tmp, target)
            applied.append(target)
        for target in delete_targets:
            _verify_no_symlinks(root, target)
            target.unlink()
            applied.append(target)
    except Exception as exc:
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

    staged.created_dirs = created_dirs


def restore_originals(staged: StagedEdits) -> list[str]:
    """Restore the pre-write snapshot. Attempt every target and return any failed paths."""
    failed: list[str] = []
    for target in staged.changed:
        try:
            _verify_no_symlinks(staged.root, target.parent)
            if target not in staged.deleted and staged.originals.get(target) is None:
                target.unlink(missing_ok=True)
            else:
                tmp = _write_temp_sibling(target, staged.original_bytes[target], staged.original_modes[target])
                try:
                    os.replace(tmp, target)
                finally:
                    tmp.unlink(missing_ok=True)
        except (EditError, OSError):
            failed.append(target.relative_to(staged.root).as_posix())
    for directory in reversed(staged.created_dirs):
        try:
            _verify_no_symlinks(staged.root, directory)
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        except (EditError, OSError):
            failed.append(directory.relative_to(staged.root).as_posix())
    return failed
