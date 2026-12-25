"""Prompt construction: the system contract and the user message with preloaded target files."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hephaestus.edits import MAX_EDITS, file_lines, is_git_metadata_part

PRELOAD_MAX_FILE_BYTES = 24 * 1024
PRELOAD_MAX_TOTAL_BYTES = 48 * 1024
PRELOAD_BYTES_PER_TOKEN = 3

SYSTEM_PROMPT = (
    "You are a precise code-editing worker. Respond with a single JSON object and nothing else.\n"
    "Schema:\n"
    '{"edits": [{"path": "path/to/file", "old": "exact existing snippet", "new": "replacement snippet"}]}\n'
    "Rules:\n"
    "- Every 'old' string must match the target file EXACTLY ONCE (verbatim, including indentation and whitespace).\n"
    "- To create a new file that does not exist yet (or populate an existing empty 0-byte file), omit 'old' and 'new' "
    "and provide 'content' instead:\n"
    '  {"path": "path/to/new_file", "content": "full file contents"}\n'
    "- To delete an existing file, omit 'old', 'new', and 'content' and set 'delete' to true:\n"
    '  {"path": "path/to/file", "delete": true}\n'
    "- Only touch files listed in the Allowed files section.\n"
    "- Make the smallest, cleanest change that satisfies the Goal.\n"
    f"- Return at most {MAX_EDITS} edits.\n"
    "- Do NOT create helper scripts, shell files, or temporary test runners.\n"
)


class PreloadBudgetError(ValueError):
    """An editable --allow target could not be preloaded within the active budget."""


def normalize_rel(rel: str) -> str:
    return rel.strip().replace("\\", "/")


def _prompt_framing_bytes() -> int:
    sample_user = build_user_prompt("", (), preloaded="x", missing=("x",), context_preloaded="x")
    return len(SYSTEM_PROMPT.encode("utf-8")) + len(sample_user.encode("utf-8"))


def derive_preload_budget(
    num_ctx: int | None,
    *,
    goal_bytes: int = 0,
    max_tokens: int | None = None,
    max_preload_bytes: int | None = None,
) -> tuple[int, int]:
    """Derive (max_file_bytes, max_total_bytes) for preloading target and context files."""
    if isinstance(goal_bytes, bool) or not isinstance(goal_bytes, int) or goal_bytes < 0:
        raise ValueError("goal_bytes must be a non-negative integer")
    if max_preload_bytes is not None and (
        isinstance(max_preload_bytes, bool) or not isinstance(max_preload_bytes, int) or max_preload_bytes <= 0
    ):
        raise ValueError("max_preload_bytes must be a positive integer")
    if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0):
        raise ValueError("num_ctx must be a positive integer")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0):
        raise ValueError("max_tokens must be a positive integer")

    if max_preload_bytes is not None:
        return max_preload_bytes, max_preload_bytes
    if num_ctx is None:
        return PRELOAD_MAX_FILE_BYTES, PRELOAD_MAX_TOTAL_BYTES

    output_reserve = max_tokens if max_tokens is not None else (num_ctx // 4)
    overhead_bytes = _prompt_framing_bytes() + goal_bytes
    overhead_tokens = (overhead_bytes + PRELOAD_BYTES_PER_TOKEN - 1) // PRELOAD_BYTES_PER_TOKEN
    remaining_tokens = max(0, num_ctx - output_reserve - overhead_tokens)
    budget_bytes = remaining_tokens * PRELOAD_BYTES_PER_TOKEN
    return budget_bytes, budget_bytes


def _budget_exceeded_error(
    norm: str,
    size: int,
    total: int,
    max_file_bytes: int,
    max_total_bytes: int,
) -> PreloadBudgetError:
    if size > max_file_bytes:
        limit_desc = (
            f"the preload budget of {max_total_bytes} bytes"
            if max_file_bytes == max_total_bytes
            else f"the per-file preload limit of {max_file_bytes} bytes"
        )
        return PreloadBudgetError(
            f"allowed target '{norm}' is {size} bytes, exceeding {limit_desc}; "
            "increase --num-ctx or --max-preload-bytes"
        )
    return PreloadBudgetError(
        f"allowed target '{norm}' ({size} bytes) pushes preloaded total to {total + size} bytes, "
        f"exceeding the preload budget of {max_total_bytes} bytes; increase --num-ctx or --max-preload-bytes"
    )


def _preload_files_with_usage(
    root: Path,
    allowed_files: Sequence[str],
    *,
    max_total_bytes: int = PRELOAD_MAX_TOTAL_BYTES,
    max_file_bytes: int = PRELOAD_MAX_FILE_BYTES,
    strict: bool = False,
) -> tuple[str, list[str], int]:
    """Read regular text files safely. Returns (sections, files_not_yet_existing, bytes_used)."""
    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or max_total_bytes < 0:
        raise ValueError("max_total_bytes must be a non-negative integer")
    if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) or max_file_bytes < 0:
        raise ValueError("max_file_bytes must be a non-negative integer")

    root = Path(root).resolve()
    sections: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    total = 0
    for raw_rel in allowed_files:
        rel = normalize_rel(raw_rel)
        parts = Path(rel).parts
        if not rel or rel.startswith("/") or not parts or ".." in parts:
            continue
        if any(is_git_metadata_part(part) for part in parts):
            continue
        norm = Path(*parts).as_posix()
        if norm in seen:
            continue
        seen.add(norm)
        cur = root
        symlinked = False
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                symlinked = True
                break
        if symlinked:
            if strict:
                raise ValueError(f"refused symlinked allowed target: {norm}")
            continue
        if not cur.exists():
            missing.append(norm)
            continue
        if not cur.is_file():
            if strict:
                raise ValueError(f"allowed target '{norm}' is not a regular file")
            continue
        try:
            resolved = cur.resolve(strict=True)
            if not resolved.is_relative_to(root):
                if strict:
                    raise ValueError(f"allowed target '{norm}' escapes repository")
                continue
            size = resolved.stat().st_size
        except OSError as exc:
            if strict:
                raise PreloadBudgetError(f"cannot inspect allowed target '{norm}': {type(exc).__name__}") from exc
            continue
        if size > max_file_bytes or total + size > max_total_bytes:
            if strict:
                raise _budget_exceeded_error(norm, size, total, max_file_bytes, max_total_bytes)
            sections.append(f"### File: {norm}\n(omitted: exceeds preload size limit)")
            continue
        try:
            raw = resolved.read_bytes()
        except OSError as exc:
            if strict:
                raise PreloadBudgetError(f"cannot read allowed target '{norm}': {type(exc).__name__}") from exc
            continue
        if len(raw) > max_file_bytes or total + len(raw) > max_total_bytes:
            if strict:
                raise _budget_exceeded_error(norm, len(raw), total, max_file_bytes, max_total_bytes)
            sections.append(f"### File: {norm}\n(omitted: exceeds preload size limit)")
            continue
        if b"\x00" in raw:
            if strict:
                raise ValueError(f"allowed target '{norm}' contains NUL bytes (binary files are not supported)")
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            if strict:
                raise ValueError(f"allowed target '{norm}' is not valid UTF-8 text") from exc
            continue
        total += len(raw)
        if not raw:
            sections.append(f"### File: {norm}\n(empty 0-byte file)")
            continue
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(file_lines(text), start=1))
        sections.append(f"### File: {norm}\n{numbered}")
    return "\n\n".join(sections), missing, total


def preload_files(
    root: Path,
    allowed_files: Sequence[str],
    *,
    max_total_bytes: int = PRELOAD_MAX_TOTAL_BYTES,
    max_file_bytes: int = PRELOAD_MAX_FILE_BYTES,
    strict: bool = False,
) -> tuple[str, list[str]]:
    """Read allowed regular text files safely. Returns (sections, files_not_yet_existing)."""
    sections, missing, _used = _preload_files_with_usage(
        root,
        allowed_files,
        max_total_bytes=max_total_bytes,
        max_file_bytes=max_file_bytes,
        strict=strict,
    )
    return sections, missing


def preload_edit_files(
    root: Path,
    allowed_files: Sequence[str],
    context_files: Sequence[str] = (),
    *,
    max_total_bytes: int = PRELOAD_MAX_TOTAL_BYTES,
    max_file_bytes: int = PRELOAD_MAX_FILE_BYTES,
) -> tuple[str, list[str], str]:
    """Preload --allow files strictly first, then give remaining shared budget to --context."""
    preloaded, missing, used_bytes = _preload_files_with_usage(
        root,
        allowed_files,
        max_total_bytes=max_total_bytes,
        max_file_bytes=max_file_bytes,
        strict=True,
    )
    context_preloaded = ""
    if context_files:
        remaining = max(0, max_total_bytes - used_bytes)
        context_preloaded, _, _ = _preload_files_with_usage(
            root,
            context_files,
            max_total_bytes=remaining,
            max_file_bytes=min(max_file_bytes, remaining),
            strict=False,
        )
    return preloaded, missing, context_preloaded


def build_user_prompt(
    goal: str,
    allowed_files: Sequence[str],
    *,
    preloaded: str = "",
    missing: Sequence[str] = (),
    context_preloaded: str = "",
) -> str:
    allowed = [Path(*Path(normalize_rel(f)).parts).as_posix() for f in allowed_files if normalize_rel(f)]
    lines = ["## Goal", goal.strip(), "", "## Allowed files",
             "Only change these exact files: " + ", ".join(f"'{f}'" for f in allowed)]
    if missing:
        lines.append("These allowed files do not exist yet and must be created with a 'content' edit; "
                     "omit 'old'/'new': " + ", ".join(f"'{f}'" for f in missing))
    if preloaded:
        lines += ["", "## Target files (already loaded)",
                  ("These allowed files are shown below with a 'N: ' line-number prefix on each line. "
                   "Copy exact file text without the leading 'N: ' prefix. For existing non-empty files, "
                   "use 'old'/'new' edits to modify (never 'content') or '\"delete\": true' to delete the file. "
                   "For existing empty 0-byte files, use a 'content' edit or '\"delete\": true'."),
                  "", preloaded]
    if context_preloaded:
        lines += ["", "## Reference files (read-only — do NOT edit)",
                  ("These files are provided for read-only reference only and are NOT in the Allowed files list. "
                   "Do NOT emit edits for them."),
                  "", context_preloaded]
    lines += ["", "## Response", 'Reply with the JSON object {"edits": [...]} only.']
    return "\n".join(lines) + "\n"
