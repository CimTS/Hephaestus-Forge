"""Command-line interface: hephaestus edit / hephaestus apply."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from hephaestus import __version__, gitutil
from hephaestus.client import DEFAULT_TIMEOUT_S, ModelError, UnsafeURL, call_model, validate_model_url
from hephaestus.edits import (
    EditError,
    extract_json_object,
    normalize_allowlist,
    render_patch,
    restore_originals,
    stage_edits,
    write_staged,
)
from hephaestus.prompt import SYSTEM_PROMPT, build_user_prompt, preload_files

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_USAGE = 2
EXIT_MODEL = 3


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
    edit.add_argument("--goal", required=True, help="plain-English description of the change")
    edit.add_argument("--model-url", required=True,
                      help="model base URL, e.g. http://127.0.0.1:11434 (Ollama) or http://127.0.0.1:8080/v1 (OpenAI-compatible)")
    edit.add_argument("--model", required=True, help="model name to send to the endpoint")
    edit.add_argument("--no-think", action="store_true",
                      help='send "think": false to native Ollama /api/chat (no effect on OpenAI-compatible endpoints)')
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


def _load_edits_file(path: str) -> dict:
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise UsageError(f"cannot read --edits file: {type(exc).__name__}") from exc
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise UsageError("--edits file is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise UsageError("--edits file must contain a JSON object")
    return payload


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
    if ".git" in target.parts:
        raise UsageError("--patch-out refuses paths inside .git")
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise UsageError(f"--patch-out parent directory does not exist: {parent}")
    try:
        resolved_parent = parent.resolve(strict=True)
    except OSError as exc:
        raise UsageError(f"cannot resolve --patch-out parent directory: {type(exc).__name__}") from exc
    resolved_target = resolved_parent / target.name
    if ".git" in resolved_target.parts:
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
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise UsageError(f"could not write --patch-out file: {type(exc).__name__}") from exc
    return tmp


def run(args: argparse.Namespace) -> tuple[dict, int]:
    started = time.monotonic()
    command = args.command
    root = gitutil.repo_root(Path(args.repo))
    try:
        allowed = normalize_allowlist(root, args.allow)
    except EditError as exc:
        raise UsageError(str(exc)) from exc

    patch_dest: Path | None = None
    patch_display: str | None = None
    if args.patch_out:
        patch_dest, patch_display = _validate_patch_out(root, args.patch_out)

    snapshot = gitutil.snapshot_worktree(root, allowed)

    metrics: dict = {}
    if command == "edit":
        if not (args.timeout > 0):
            raise UsageError("--timeout must be positive")
        if not args.goal.strip():
            raise UsageError("--goal must not be empty")
        validate_model_url(args.model_url, allow_lan=args.allow_lan)
        preloaded, missing = preload_files(root, allowed)
        user = build_user_prompt(args.goal, allowed, preloaded=preloaded, missing=missing)
        content, metrics = call_model(args.model_url, args.model, SYSTEM_PROMPT, user, timeout_s=args.timeout,
                                      no_think=args.no_think, allow_lan=args.allow_lan)
        gitutil.verify_snapshot(root, snapshot)
        payload = extract_json_object(content)
        if payload is None:
            raise ModelError("model did not return a valid JSON object", metrics.get("http_status", 0))
    else:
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
                root, files, gitutil.commit_message(args.goal),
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
        except gitutil.GitError:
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
    try:
        receipt, code = run(args)
    except UsageError as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except UnsafeURL as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except gitutil.GitError as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except ModelError as exc:
        receipt, code = _receipt(args.command, "model_error", detail=str(exc),
                                 metrics={"http_status": exc.http_status}), EXIT_MODEL
    except EditError as exc:
        receipt, code = _receipt(args.command, "rejected", detail=str(exc)), EXIT_REJECTED
    except ValueError as exc:
        receipt, code = _receipt(args.command, "error", detail=str(exc)), EXIT_USAGE
    except OSError as exc:
        receipt, code = _receipt(args.command, "rejected", detail=f"write failed: {exc}"), EXIT_REJECTED
    return _emit(receipt, as_json, code)


if __name__ == "__main__":
    raise SystemExit(main())
