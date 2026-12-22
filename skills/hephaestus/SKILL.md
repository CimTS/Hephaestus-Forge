---
name: hephaestus
description: Make a small, bounded code change with a local LLM through Hephaestus-Forge (hephaestus), which applies exact search/replace edits only to explicitly allowed files, all-or-nothing, and commits them or writes a patch for an external verifier.
license: Apache-2.0
---

# Bounded local-LLM edits with Hephaestus-Forge

`hephaestus` sends one JSON-mode request to a local model (Ollama or an OpenAI-compatible server),
validates the returned search/replace edits, and applies them atomically. It does not explore the
repo, run tests, or retry, so you choose the files and check the result.

## Before you run

- Work in a git repository with a clean working tree (commit or stash other changes first) and exclusive access during the run (concurrent repo edits refuse the stale plan with exit 2).
- Decide exactly which files may change. Pass each one with `--allow` (repository-relative paths).
  Allowed files that do not exist yet may be created.

## Run

```bash
# Ask a local Ollama model for the change and commit it
hephaestus edit --repo . --goal "<plain description of the change>" \
  --allow <file1> <file2> \
  --model-url http://127.0.0.1:11434 --model <model-name> --json

# OpenAI-compatible local server
hephaestus edit --goal "<change>" --allow <file1> \
  --model-url http://127.0.0.1:8080/v1 --model <model-name> --json

# Preview without modifying the repository (writes only the external patch file)
hephaestus edit --goal "<change>" --allow <file1> \
  --model-url http://127.0.0.1:11434 --model <model-name> --dry-run --patch-out /tmp/preview.patch

# Apply a saved edit set offline (no model call)
hephaestus apply --edits edits.json --allow <file1> --no-commit --patch-out /tmp/change.patch
```

Useful flags: `--no-commit` (leave edits uncommitted), `--patch-out FILE` (write a Git-compatible diff to a path outside the repo, not a symlink),
`--no-think` (native Ollama only), `--allow-lan` (allow private LAN IP addresses; public hosts stay
refused), `--timeout SEC` (default 300).

More `edit` flags:

- `--goal` / `--goal-file FILE`: the goal text must be non-empty, without NUL bytes, and at most
  256 KiB. `--goal-file` reads FILE, or stdin with `-`. FILE must be a regular file. Use exactly one
  of `--goal` or `--goal-file`.
- `--context PATH [PATH ...]`: preload existing repository files as read-only reference. They are
  never added to `--allow`; an edit to a context-only file is rejected (exit 1). Bad context paths
  (missing, directory, symlink, outside the repo) exit 2.
- `--reasoning-effort {low,medium,high,xhigh}`: for OpenAI-compatible reasoning models. Sends
  `reasoning_effort` and `chat_template_kwargs.reasoning_effort`. If `--max-tokens` is omitted, sends
  a derived `max_tokens`: `4096` when `--num-ctx` is also omitted, otherwise remaining context after
  the estimated prompt and a safety margin. Not sent to native Ollama.
- `--max-tokens N`: OpenAI `max_tokens` / Ollama `options.num_predict` (positive integer). Always
  overrides the derived reasoning `max_tokens`.
- `--num-ctx N`: context window size in tokens (positive integer). Sent as Ollama `options.num_ctx`;
  not sent to OpenAI-compatible endpoints. Also sizes the preload budget, and with
  `--reasoning-effort` and no `--max-tokens` sizes the derived reasoning `max_tokens`.
- `--max-preload-bytes N`: maximum total bytes of preloaded `--allow` and `--context` files (positive
  integer). Overrides the default 24 KiB / 48 KiB limits and any `--num-ctx` derived budget. Allowed
  files over the per-file limit fail fast (exit 2); context files use the remaining budget after
  allowed files and are omitted if they do not fit.
- `--temperature FLOAT`: sampling temperature (default 0.0, must be non-negative).

## Edit behavior to know

- `content` may create a new file or fill an existing empty 0-byte file; it cannot overwrite an
  existing non-empty file.
- A multi-line `old` written with LF line endings also matches a CRLF file when the CRLF form occurs
  exactly once; the replacement is written with CRLF.
- Copy `old` from raw file text, without the `N: ` line-number prefixes. Exact match is preferred.
  If `old` matches 0 times, a strict uniform-indentation fallback may apply on any text file: the
  stripped lines must match exactly one window, every non-empty line must share one indent shift,
  trailing spaces must match, and leading tabs reject the fallback. JSON files use a slightly more
  lenient historical variant that still requires valid JSON. Only LF and CRLF separate lines.
  If the fallback does not apply, `detail` may add a hint that the prefixes were included or that
  indentation/whitespace differs near specific lines.
- Review indentation changes in the preview. A unique whole-line block may match after shifting
  leading spaces. Preserve trailing whitespace and treat lone carriage returns as content.

## Exit codes

| Exit | Meaning | What you do |
|---|---|---|
| 0 | Edits applied, or valid dry-run preview | Review the diff, then run the project's tests. |
| 1 | Edits rejected (out of scope, unsafe path, `old` not matched exactly once, no-op, write failure rolled back) | Read `detail`; nothing was changed. Rephrase the goal or adjust `--allow` only if the task really needs it. |
| 2 | Usage error, unsafe `--patch-out`, disallowed model URL, dirty/concurrently modified/non-git repo, bad `--edits` file, commit or hook-scope failure, or incomplete rollback | Fix the input or repository state and re-run (if `status` is `partial_error`, check `commit_sha` before retrying). |
| 3 | Model unreachable, timed out, HTTP error, or invalid response | Check the model server and URL; retry or report. |

With `--json`, stdout holds a receipt with `status`, `edits_applied`, `files_changed`, `commit_sha`,
`patch_out`, `detail` and `metrics`. For `edit`, `metrics` includes `finish_reason` and
`reasoning_effort`. On `model_error` and `rejected` outcomes the receipt keeps the model-call
telemetry collected so far; an HTTP 4xx/5xx error puts a sanitized snippet of the error body
(at most 240 characters, secrets and URLs redacted) into `detail`.

On `incomplete_rollback`, inspect `commit_sha`, `residual_paths` and the index before retrying.
Leave unrelated hook changes intact.

If exit 3 comes with a `detail` saying the model exhausted its token budget or the output was
truncated (`finish_reason='length'` or `done_reason='length'`), the model spent its output budget
before returning usable JSON. Retry with a larger `--max-tokens` or a lower `--reasoning-effort`.

## Hooks and rollback

- Repository commit hooks run normally by default. After each commit, Hephaestus verifies the committed files, their bytes, and the worktree status, which catches hook divergence (also for a first commit on an unborn `HEAD`).
- A rollback is claimed complete only after `HEAD` is back at the pre-run commit (or unborn again), `git diff --cached --name-only` is empty, and `git status --porcelain --untracked-files=all` is empty.
- Hephaestus never deletes or reverts files outside its planned `--allow` scope. If a hook leaves unrelated modified, staged, or untracked files behind, it exits 2 with `status: "incomplete_rollback"` and lists those paths in `residual_paths` in the JSON receipt. `commit_sha` is the landed commit if `HEAD` was not restored, otherwise `null`. Report this honestly and inspect the residual paths before re-running.

## Optional verification handoff

Hephaestus-Forge does not verify correctness. To have the change checked independently, give the
commit or patch to an external verifier such as Mark-III-Gate (`mark-skeptic`):

```bash
mark-skeptic --base HEAD~1 --head HEAD --allowed-files <file1> <file2> ...
# or, for an uncommitted patch:
mark-skeptic --base HEAD --patch change.patch --allowed-files <file1> <file2> ...
```

## Rules

- Never widen `--allow` beyond the files the task requires just to make an edit succeed.
- Never report a change as working until the project's tests (or a verifier) confirm it.
- Report rejections and model errors honestly, including the exit code and `detail`.
