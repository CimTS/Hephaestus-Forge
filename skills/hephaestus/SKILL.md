---
name: hephaestus
description: Make a small, bounded code change with a local LLM through Hephaestus-Forge (hephaestus), which applies exact search/replace edits only to explicitly allowed files, all-or-nothing, and commits them or writes a patch for an external verifier.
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

## Exit codes

| Exit | Meaning | What you do |
|---|---|---|
| 0 | Edits applied, or valid dry-run preview | Review the diff, then run the project's tests. |
| 1 | Edits rejected (out of scope, unsafe path, `old` not matched exactly once, no-op, write failure rolled back) | Read `detail`; nothing was changed. Rephrase the goal or adjust `--allow` only if the task really needs it. |
| 2 | Usage error, unsafe `--patch-out`, disallowed model URL, dirty/concurrently modified/non-git repo, bad `--edits` file, commit or hook-scope failure, or incomplete rollback | Fix the input or repository state and re-run (if `status` is `partial_error`, check `commit_sha` before retrying). |
| 3 | Model unreachable, timed out, HTTP error, or invalid response | Check the model server and URL; retry or report. |

With `--json`, stdout holds a receipt with `status`, `edits_applied`, `files_changed`, `commit_sha`,
`patch_out`, `detail` and `metrics`.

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
