"""Command-line interface: hephaestus edit / hephaestus apply."""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

from hephaestus import __version__, gitutil
from hephaestus.client import (
    DEFAULT_TIMEOUT_S,
    REASONING_EFFORTS,
    ModelError,
    UnsafeURL,
    call_model,
    validate_model_url,
)
from hephaestus.edits import (
    EditError,
    default_create_mode,
    extract_json_object,
    is_git_metadata_part,
    normalize_allowlist,
    normalize_context_paths,
    render_patch,
    restore_originals,
    stage_edits,
    write_staged,
)
from hephaestus.prompt import (
    SYSTEM_PROMPT,
    build_user_prompt,
    derive_preload_budget,
    preload_edit_files,
)

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_USAGE = 2
EXIT_MODEL = 3
MAX_GOAL_BYTES = 256 * 1024


class UsageError(ValueError):
    """Bad CLI input or repository state."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        print(f"hephaestus: error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo", default=".", help="path inside the git repository to edit (default: .)")
    p.add_argument("--allow", nargs="+", required=True, metavar="PATH",
                   help="repository-relative file paths the edits may touch (required)")
    p.add_argument("--dry-run", action="store_true",
                   help="validate and preview only; write nothing to the repository and do not commit")
    p.add_argument("--no-commit", action="store_true", help="apply the edits but leave them uncommitted")
    p.add_argument("--patch-out", metavar="FILE",
                   help="write the unified diff to FILE (must be outside the target repository and not a symlink)")
    p.add_argument("--json", action="store_true", help="print a JSON receipt on stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="hephaestus",
                     description="Zero-dependency single-shot local-LLM patch worker with strict file-scope guards.")
    parser.add_argument("--version", action="version", version=f"hephaestus {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    edit = sub.add_parser("edit", help="ask a local model for edits and apply them")
    _add_common(edit)
    goal_group = edit.add_mutually_exclusive_group(required=True)
    goal_group.add_argument("--goal", help="plain-English description of the change")
    goal_group.add_argument(
        "--goal-file",
        metavar="FILE",
        help="read the change description from FILE, or '-' for stdin (mutually exclusive with --goal)",
    )
    edit.add_argument(
        "--context",
        nargs="+",
        default=None,
        metavar="PATH",
        help="repository-relative read-only reference files to preload into the prompt (never editable)",
    )
    edit.add_argument("--model-url", required=True,
                      help="model base URL, e.g. http://127.0.0.1:11434 (Ollama) or http://127.0.0.1:8080/v1 (OpenAI-compatible)")
    edit.add_argument("--model", required=True, help="model name to send to the endpoint")
    edit.add_argument("--no-think", action="store_true",
                      help='send "think": false to native Ollama /api/chat (no effect on OpenAI-compatible endpoints)')
    edit.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=None,
        help="reasoning effort level for OpenAI-compatible reasoning models (low, medium, high, xhigh)",
    )
    edit.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="maximum completion tokens (OpenAI max_tokens / Ollama options.num_predict)",
    )
    edit.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        metavar="N",
        help="context window size in tokens (sent as options.num_ctx to Ollama; also sizes preload and reasoning budgets)",
    )
    edit.add_argument(
        "--max-preload-bytes",
        type=int,
        default=None,
        metavar="N",
        help="maximum total bytes of preloaded target and context files (overrides default and --num-ctx derived budget)",
    )
    edit.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        metavar="FLOAT",
        help="sampling temperature (default: 0.0)",
    )
    edit.add_argument("--allow-lan", action="store_true",
                      help="also allow private LAN, link-local and unique-local IP addresses (public hosts stay refused)")
    edit.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="SEC",
                      help=f"model request timeout in seconds (default: {DEFAULT_TIMEOUT_S:g})")

    apply_ = sub.add_parser("apply", help="apply a saved JSON edit set offline (no model call)")
    _add_common(apply_)
    apply_.add_argument("--edits", required=True, metavar="FILE", help='JSON file containing {"edits": [...]}')
    apply_.add_argument("--goal", default="apply edits", help="summary used in the commit message (default: 'apply edits')")
    return parser


def _receipt(command: str, status: str, **kw) -> dict:
    base = {"command": command, "status": status, "edits_applied": 0, "files_changed": [], "commit_sha": None,
            "patch_out": None, "detail": "", "metrics": {}}
    base.update(kw)
    return base


def _emit(receipt: dict, as_json: bool, code: int) -> int:
    if as_json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        stream = sys.stdout if code == EXIT_OK else sys.stderr
        print(f"hephaestus: {receipt['status']}: {receipt['detail']}", file=stream)
        if code == EXIT_OK:
            for f in receipt["files_changed"]:
                print(f"  {f}")
            if receipt["commit_sha"]:
                print(f"commit: {receipt['commit_sha']}")
            if receipt["patch_out"]:
                print(f"patch: {receipt['patch_out']}")
    return code


def _require_regular_file(path: Path, flag: str) -> None:
    """Reject FIFOs, devices, and other non-regular files before opening them."""
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        raise UsageError(f"cannot read {flag}: {type(exc).__name__}") from exc
    if not stat.S_ISREG(mode):
        raise UsageError(f"{flag} must be a regular file")


def _validate_goal_text(goal: object, flag: str, *, require_nonempty: bool = True) -> str:
    if not isinstance(goal, str) or (require_nonempty and not goal.strip()):
        raise UsageError(f"{flag} must not be empty")
    if "\x00" in goal:
        raise UsageError(f"{flag} contains NUL bytes")
    if len(goal.encode("utf-8")) > MAX_GOAL_BYTES:
        raise UsageError(f"{flag} exceeds size limit")
    return goal


def _load_edits_file(path: str) -> dict:
    target = Path(path).expanduser()
    _require_regular_file(target, "--edits")
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise UsageError(f"cannot read --edits file: {type(exc).__name__}") from exc
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise UsageError("--edits file is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise UsageError("--edits file must contain a JSON object")
    return payload


def _resolve_goal(args: argparse.Namespace) -> str:
    goal_file = getattr(args, "goal_file", None)
    if goal_file is not None:
        if goal_file == "-":
            try:
                text = sys.stdin.read(MAX_GOAL_BYTES + 1)
            except (OSError, UnicodeDecodeError) as exc:
                raise UsageError(f"cannot read --goal-file from stdin: {type(exc).__name__}") from exc
            if len(text.encode("utf-8", errors="replace")) > MAX_GOAL_BYTES:
                raise UsageError("--goal-file exceeds size limit")
            if "\x00" in text:
                raise UsageError("--goal-file contains NUL bytes")
        else:
            path = Path(goal_file).expanduser()
            if path.is_dir():
                raise UsageError("--goal-file points at a directory")
            _require_regular_file(path, "--goal-file")
            try:
                with path.open("rb") as handle:
                    raw = handle.read(MAX_GOAL_BYTES + 1)
            except OSError as exc:
                raise UsageError(f"cannot read --goal-file: {type(exc).__name__}") from exc
            if len(raw) > MAX_GOAL_BYTES:
                raise UsageError("--goal-file exceeds size limit")
            if b"\x00" in raw:
                raise UsageError("--goal-file contains NUL bytes")
            try:
                text = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise UsageError("--goal-file is not valid UTF-8") from exc
        if not text.strip():
            raise UsageError("--goal-file must not be empty")
        return text
    return _validate_goal_text(args.goal, "--goal")


def _validate_patch_out(root: Path, raw_path: str) -> tuple[Path, str]:
    """Validate --patch-out before any model call or repository mutation."""
    if not raw_path or not raw_path.strip():
        raise UsageError("--patch-out must not be empty")
    expanded = Path(raw_path).expanduser()
    display = str(expanded)
    target = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    if target.is_symlink():
        raise UsageError("--patch-out refuses symlink destinations")
    if target.is_dir():
        raise UsageError("--patch-out points at a directory")
    if any(is_git_metadata_part(part) for part in target.parts):
        raise UsageError("--patch-out refuses paths inside .git")
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise UsageError(f"--patch-out parent directory does not exist: {parent}")
    try:
        resolved_parent = parent.resolve(strict=True)
    except OSError as exc:
        raise UsageError(f"cannot resolve --patch-out parent directory: {type(exc).__name__}") from exc
    resolved_target = resolved_parent / target.name
    if any(is_git_metadata_part(part) for part in resolved_target.parts):
        raise UsageError("--patch-out refuses paths inside .git")
    if resolved_target == root or resolved_target.is_relative_to(root):
        raise UsageError("--patch-out must be outside the target repository")
    for gd in gitutil.git_dirs(root):
        if resolved_target == gd or resolved_target.is_relative_to(gd):
            raise UsageError("--patch-out refuses paths inside git metadata")
    if resolved_target.is_symlink():
        raise UsageError("--patch-out refuses symlink destinations")
    return resolved_target, display


def _stage_patch_file(dest: Path, patch: str) -> Path:
    """Write patch bytes into a temp file beside dest before mutating the repository."""
    data = patch.encode("utf-8", errors="strict")
    try:
        fd, raw_tmp = tempfile.mkstemp(prefix=".hephaestus-patch-", suffix=".tmp", dir=dest.parent)
    except OSError as exc:
        raise UsageError(f"could not write --patch-out file: {type(exc).__name__}") from exc
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if dest.exists() and dest.is_file() and not dest.is_symlink():
            os.chmod(tmp, stat.S_IMODE(dest.stat().st_mode))
        else:
            os.chmod(tmp, default_create_mode())
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise UsageError(f"could not write --patch-out file: {type(exc).__name__}") from exc
    return tmp


def run(args: argparse.Namespace, *, _metrics: dict | None = None) -> tuple[dict, int]:
    started = time.monotonic()
    command = args.command
    root = gitutil.repo_root(Path(args.repo))
    try:
        allowed = normalize_allowlist(root, args.allow)
    except EditError as exc:
        raise UsageError(str(exc)) from exc

    context_only: tuple[str, ...] = ()
    if command == "edit" and getattr(args, "context", None):
        try:
            context_paths = normalize_context_paths(root, args.context)
        except EditError as exc:
            raise UsageError(str(exc)) from exc
        allowed_set = set(allowed)
        context_only = tuple(p for p in context_paths if p not in allowed_set)

    patch_dest: Path | None = None
    patch_display: str | None = None
    if args.patch_out:
        patch_dest, patch_display = _validate_patch_out(root, args.patch_out)

    snapshot = gitutil.snapshot_worktree(root, (*allowed, *context_only))

    metrics = _metrics if _metrics is not None else {}
    if command == "edit":
        if not (math.isfinite(args.timeout) and args.timeout > 0):
            raise UsageError("--timeout must be positive")
        if args.max_tokens is not None and args.max_tokens <= 0:
            raise UsageError("--max-tokens must be positive")
        if args.num_ctx is not None and args.num_ctx <= 0:
            raise UsageError("--num-ctx must be positive")
        max_preload_bytes = getattr(args, "max_preload_bytes", None)
        if max_preload_bytes is not None and max_preload_bytes <= 0:
            raise UsageError("--max-preload-bytes must be positive")
        if not (math.isfinite(args.temperature) and args.temperature >= 0):
            raise UsageError("--temperature must be a non-negative finite number")
        goal = _resolve_goal(args)
        validate_model_url(args.model_url, allow_lan=args.allow_lan)
        max_file_bytes, max_total_bytes = derive_preload_budget(
            args.num_ctx,
            goal_bytes=len(goal.encode("utf-8")),
            max_tokens=args.max_tokens,
            max_preload_bytes=max_preload_bytes,
        )
        preloaded, missing, context_preloaded = preload_edit_files(
            root,
            allowed,
            context_only,
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
        )
        user = build_user_prompt(
            goal,
            allowed,
            preloaded=preloaded,
            missing=missing,
            context_preloaded=context_preloaded,
        )
        content, call_metrics = call_model(
            args.model_url,
            args.model,
            SYSTEM_PROMPT,
            user,
            timeout_s=args.timeout,
            no_think=args.no_think,
            allow_lan=args.allow_lan,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            num_ctx=args.num_ctx,
            temperature=args.temperature,
        )
        metrics.update(call_metrics)
        gitutil.verify_snapshot(root, snapshot)
        payload = extract_json_object(content)
        if payload is None:
            if metrics.get("finish_reason") == "length":
                detail = (
                    f"model output was truncated (finish_reason='length', "
                    f"tokens_output={metrics.get('tokens_output', 0)}) and did not form a valid JSON object; "
                    "increase --max-tokens or lower --reasoning-effort"
                )
            else:
                detail = "model did not return a valid JSON object"
            raise ModelError(detail, metrics.get("http_status", 0), metrics=metrics)
    else:
        goal = _validate_goal_text(args.goal, "--goal", require_nonempty=False)
        payload = _load_edits_file(args.edits)

    staged = stage_edits(root, payload, allowed)
    patch = render_patch(staged)
    files = staged.files_changed()
    metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)

    staged_patch_tmp: Path | None = None
    if patch_dest is not None:
        staged_patch_tmp = _stage_patch_file(patch_dest, patch)

    patch_written = None
    if args.dry_run:
        if staged_patch_tmp is not None and patch_dest is not None:
            try:
                if patch_dest.is_symlink():
                    raise OSError("symlink destination")
                os.replace(staged_patch_tmp, patch_dest)
                patch_written = patch_display
            except OSError as exc:
                staged_patch_tmp.unlink(missing_ok=True)
                raise UsageError(f"could not write --patch-out file: {type(exc).__name__}") from exc
            detail = (f"validated {staged.edits} edit(s) in {len(files)} file(s); "
                      f"repository unchanged; wrote patch to {patch_written}")
        else:
            detail = f"validated {staged.edits} edit(s) in {len(files)} file(s); repository unchanged"
        return _receipt(command, "dry_run", edits_applied=staged.edits, files_changed=files,
                        patch_out=patch_written, detail=detail, metrics=metrics), EXIT_OK

    try:
        gitutil.verify_snapshot(root, snapshot)
        write_staged(staged)
    except Exception:
        if staged_patch_tmp is not None:
            staged_patch_tmp.unlink(missing_ok=True)
        raise

    commit_sha = None
    if not args.no_commit:
        expected_bytes = {t.relative_to(root).as_posix(): staged.staged_bytes[t] for t in staged.changed}
        try:
            commit_sha = gitutil.commit_files(
                root, files, gitutil.commit_message(goal),
                base_head=snapshot.head, expected_bytes=expected_bytes,
            )
        except gitutil.IncompleteRollback as exc:
            if staged_patch_tmp is not None:
                staged_patch_tmp.unlink(missing_ok=True)
            metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            if exc.head_restored:
                applied, changed = 0, []
            else:
                applied, changed = staged.edits, files
            return _receipt(
                command, "incomplete_rollback",
                edits_applied=applied,
                files_changed=changed,
                commit_sha=exc.commit_sha,
                residual_paths=exc.residual_paths,
                detail=str(exc),
                metrics=metrics,
            ), EXIT_USAGE
        except (gitutil.GitError, ValueError):
            if staged_patch_tmp is not None:
                staged_patch_tmp.unlink(missing_ok=True)
            if gitutil.head_sha(root) == snapshot.head:
                restore_originals(staged)
                gitutil.restore_index(root, snapshot.head, files)
                complete, residual, _head = gitutil.check_rollback(root, snapshot.head)
                if not complete:
                    metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
                    listed = ", ".join(residual)
                    return _receipt(
                        command, "incomplete_rollback",
                        edits_applied=0,
                        files_changed=[],
                        commit_sha=None,
                        residual_paths=residual,
                        detail=f"commit failed and rollback incomplete: residual paths remain outside the "
                               f"planned scope and were left untouched: {listed}",
                        metrics=metrics,
                    ), EXIT_USAGE
            raise

    if staged_patch_tmp is not None and patch_dest is not None:
        try:
            if patch_dest.is_symlink():
                raise OSError("symlink destination")
            os.replace(staged_patch_tmp, patch_dest)
            patch_written = patch_display
        except OSError as exc:
            staged_patch_tmp.unlink(missing_ok=True)
            if commit_sha is None:
                restore_originals(staged)
                raise UsageError(
                    f"could not write --patch-out file: {type(exc).__name__}; rolled back working tree edits"
                ) from exc
            metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            return _receipt(
                command, "partial_error",
                edits_applied=staged.edits,
                files_changed=files,
                commit_sha=commit_sha,
                patch_out=None,
                detail=f"commit {commit_sha[:12]} succeeded, but --patch-out export failed: {type(exc).__name__}",
                metrics=metrics,
            ), EXIT_USAGE

    metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
    return _receipt(command, "applied", edits_applied=staged.edits, files_changed=files, commit_sha=commit_sha,
                    patch_out=patch_written,
                    detail=f"applied {staged.edits} edit(s) to {len(files)} file(s)"
                           + ("" if commit_sha else " (not committed)"),
                    metrics=metrics), EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0) if exc.code != EXIT_USAGE else EXIT_USAGE
    as_json = bool(getattr(args, "json", False))
    metrics: dict = {}
    started = time.monotonic()
    try:
        receipt, code = run(args, _metrics=metrics)
    except UsageError as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except UnsafeURL as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except gitutil.GitError as exc:
        if metrics:
            metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        receipt, code = _receipt(args.command, "error", detail=str(exc), metrics=metrics), EXIT_USAGE
    except ModelError as exc:
        if exc.metrics:
            metrics.update(exc.metrics)
        metrics.setdefault("http_status", exc.http_status)
        metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        receipt, code = _receipt(args.command, "model_error", detail=str(exc), metrics=metrics), EXIT_MODEL
    except EditError as exc:
        metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        receipt, code = _receipt(args.command, "rejected", detail=str(exc), metrics=metrics), EXIT_REJECTED
    except ValueError as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except OSError as exc:
        metrics["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        receipt, code = _receipt(args.command, "rejected", detail=f"write failed: {exc}", metrics=metrics), EXIT_REJECTED
    return _emit(receipt, as_json, code)


if __name__ == "__main__":
    raise SystemExit(main())
