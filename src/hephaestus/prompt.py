"""Prompt construction: the system contract and the user message with preloaded target files."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

PRELOAD_MAX_FILE_BYTES = 24 * 1024
PRELOAD_MAX_TOTAL_BYTES = 48 * 1024

SYSTEM_PROMPT = (
    "You are a precise code-editing worker. Respond with a single JSON object and nothing else.\n"
    "Schema:\n"
    '{"edits": [{"path": "path/to/file", "old": "exact existing snippet", "new": "replacement snippet"}]}\n'
    "Rules:\n"
    "- Every 'old' string must match the target file EXACTLY ONCE (verbatim, including indentation and whitespace).\n"
    "- To create a new file that does not exist yet (or populate an existing empty 0-byte file), omit 'old' and 'new' "
    "and provide 'content' instead:\n"
    '  {"path": "path/to/new_file", "content": "full file contents"}\n'
    "- Only touch files listed in the Allowed files section.\n"
    "- Make the smallest, cleanest change that satisfies the Goal.\n"
    "- Return at most 32 edits.\n"
    "- Do NOT create helper scripts, shell files, or temporary test runners.\n"
)


def normalize_rel(rel: str) -> str:
    return rel.strip().replace("\\", "/")


def preload_files(root: Path, allowed_files: Sequence[str], *,
                  max_total_bytes: int = PRELOAD_MAX_TOTAL_BYTES,
                  max_file_bytes: int = PRELOAD_MAX_FILE_BYTES) -> tuple[str, list[str]]:
    """Read allowed regular text files safely. Returns (sections, files_not_yet_existing)."""
    root = Path(root).resolve()
    sections: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    total = 0
    for raw_rel in allowed_files:
        rel = normalize_rel(raw_rel)
        parts = Path(rel).parts
        if not rel or rel in seen or rel.startswith("/") or not parts or ".." in parts:
            continue
        seen.add(rel)
        if ".git" in parts:
            continue
        cur = root
        symlinked = False
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                symlinked = True
                break
        if symlinked:
            continue
        norm = Path(*parts).as_posix()
        if not cur.exists():
            missing.append(norm)
            continue
        if not cur.is_file():
            continue
        try:
            resolved = cur.resolve(strict=True)
            if not resolved.is_relative_to(root):
                continue
            size = resolved.stat().st_size
        except OSError:
            continue
        if size > max_file_bytes or total + size > max_total_bytes:
            sections.append(f"### File: {norm}\n(omitted: exceeds preload size limit)")
            continue
        try:
            raw = resolved.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            continue
        total += len(raw)
        if not raw:
            sections.append(f"### File: {norm}\n(empty 0-byte file)")
            continue
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(text.splitlines(), start=1))
        sections.append(f"### File: {norm}\n{numbered}")
    return "\n\n".join(sections), missing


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
                   "always use 'old'/'new' edits (never 'content'). For existing empty 0-byte files, "
                   "use a 'content' edit."),
                  "", preloaded]
    if context_preloaded:
        lines += ["", "## Reference files (read-only — do NOT edit)",
                  ("These files are provided for read-only reference only and are NOT in the Allowed files list. "
                   "Do NOT emit edits for them."),
                  "", context_preloaded]
    lines += ["", "## Response", 'Reply with the JSON object {"edits": [...]} only.']
    return "\n".join(lines) + "\n"
