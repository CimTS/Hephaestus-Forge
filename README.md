# Hephaestus-Forge (`hephaestus`)

Zero-dependency local-LLM patch worker with strict file-scope guards, atomic rollback, and a clean
handoff to external verifiers.

Hephaestus-Forge makes **one** JSON-mode chat call to a local model (native Ollama `/api/chat` or an
OpenAI-compatible `/v1/chat/completions` server), asks it for a JSON list of exact search/replace
edits, validates every edit against strict safety rules, and applies the edits all-or-nothing to a
git repository. It then commits them (by default) or writes a patch file.

It is **not** an agent loop: it does not explore the repository, call tools, run tests, or retry on
its own. You (or the agent driving it) name the files it may touch with `--allow`, and retries or
verification are up to the caller. It is a strict, auditable patch worker, not a replacement for
full coding agents.

## Install

Requires Python 3.11+ and `git` on `PATH`. No runtime dependencies.

```bash
uv tool install git+https://github.com/CimTS/Hephaestus-Forge
# or
pipx install git+https://github.com/CimTS/Hephaestus-Forge
# or, from a checkout (development)
pip install -e .
```

Run without installing: `uvx --from git+https://github.com/CimTS/Hephaestus-Forge hephaestus --help`

## Quickstart

The repository must be a git work tree with a **clean** working tree (no uncommitted or untracked
files); otherwise the command exits 2.

```bash
# Native Ollama (default endpoint path /api/chat)
hephaestus edit --repo . --goal "make add() return the sum instead of the difference" \
  --allow calc.py --model-url http://127.0.0.1:11434 --model <model-name>

# OpenAI-compatible local server (URL ends in /v1 or /v1/chat/completions)
hephaestus edit --goal "add a docstring to parse()" \
  --allow src/parser.py --model-url http://127.0.0.1:8080/v1 --model <model-name>

# Offline: apply a saved edit set without calling any model
hephaestus apply --edits edits.json --allow calc.py --patch-out /tmp/change.patch --no-commit
```

The model sees the goal, the list of allowed files, and the current contents of the existing allowed
files with `N: ` line-number prefixes (up to 24 KiB per file and 48 KiB in total; larger files are
listed as omitted). Allowed files that do not exist yet are listed as creatable.

### Edit format

```json
{"edits": [
  {"path": "calc.py", "old": "    return a - b", "new": "    return a + b"},
  {"path": "tests/test_new.py", "content": "def test_ok():\n    assert True\n"}
]}
```

- `old`/`new` replaces an exact snippet in an existing file; `old` must occur exactly once at the
  point the edit is applied. Several edits to the same file are applied in order, each against the
  result of the previous one.
- `content` creates a file that does not exist yet. It cannot overwrite an existing file and cannot
  be combined with `old`/`new`.
- At most 32 edits per call. Model output wrapped in a Markdown code fence or surrounded by prose is
  accepted if it contains one JSON object.

## Commands

### `hephaestus edit`

| Option | Meaning |
|---|---|
| `--repo PATH` | Path inside the git repository to edit (default: `.`). Edits are resolved against the repository top level. |
| `--goal TEXT` | Required. Plain-English description of the change. |
| `--allow PATH [PATH ...]` | Required. Repository-relative files the edits may touch. |
| `--model-url URL` | Required. `http://` base URL with an explicit port. A URL ending in `/v1` or `/v1/chat/completions` uses the OpenAI-compatible API; anything else uses native Ollama `/api/chat`. |
| `--model NAME` | Required. Model name sent to the endpoint. |
| `--no-think` | Send `"think": false` to native Ollama. Has no effect on OpenAI-compatible endpoints. |
| `--allow-lan` | Also allow private LAN / link-local / unique-local IP addresses (see below). |
| `--timeout SEC` | Model request timeout in seconds (default: 300). |
| `--dry-run` | Validate and preview only; write nothing to the repository and do not commit. |
| `--no-commit` | Apply the edits but leave them uncommitted in the working tree. |
| `--patch-out FILE` | Also write the edits as a Git-compatible unified diff (without `index` lines) to FILE. Must be outside the target repository, not inside `.git`, and not a symlink. Works with `--dry-run` (writes only FILE; repository stays untouched). |
| `--json` | Print a JSON receipt on stdout. |

### `hephaestus apply`

Applies a saved JSON edit set with exactly the same validation, with no model call.

| Option | Meaning |
|---|---|
| `--repo PATH` | Path inside the git repository (default: `.`). |
| `--edits FILE` | Required. JSON file containing `{"edits": [...]}`. |
| `--allow PATH [PATH ...]` | Required. Repository-relative files the edits may touch. |
| `--goal TEXT` | Summary used in the commit message (default: `apply edits`). |
| `--dry-run`, `--no-commit`, `--patch-out FILE`, `--json` | Same as for `edit`. |

`hephaestus --version` prints the version.

### Commits

Unless `--no-commit` or `--dry-run` is set, the changed files are committed as one commit with author
and committer `hephaestus <hephaestus@localhost>` (signing disabled) and message
`hephaestus: <goal summary>` (first 60 characters of the goal). Repository commit hooks run normally. If the commit fails, both working-tree files (bytes and
permissions) and the git index are restored and the command exits 2. After a successful commit,
Hephaestus verifies that the committed file set, committed bytes, and post-commit worktree status
match the planned edits; if a hook widens scope, mutates content, or leaves the tree dirty, the
commit is rolled back and the command exits 2.

#### Hooks and rollback

Repository commit hooks run normally by default (for example secret or policy guards); they are never
disabled. After every commit, the committed file set, committed bytes, and post-commit worktree
status are checked, so hook divergence is caught. This also applies to the first commit in a
repository whose `HEAD` is still unborn (no commits yet).

When a commit fails or is rejected, only `HEAD` and the planned (`--allow`) paths are rolled back.
Hephaestus never runs `git reset --hard` or `git clean`, and never deletes or reverts files outside
its planned scope, because a hook's side effects on other files cannot be told apart from other work.

A rollback is reported as complete only after all three checks pass:

1. `HEAD` equals the pre-run commit (or is unborn again if it was unborn before the run),
2. `git diff --cached --name-only` is empty (the index matches `HEAD`),
3. `git status --porcelain --untracked-files=all` is empty.

If any check fails, for example because a hook modified, staged, or created a file outside the plan,
the command exits 2 with `status: "incomplete_rollback"`. The JSON receipt then includes
`residual_paths`, the sorted list of paths still dirty, staged, or untracked, and `detail` says the
rollback was incomplete and names those paths. `commit_sha` is `null` if `HEAD` was restored, or the
actual current commit SHA if `HEAD` could not be restored. In that case `edits_applied` and
`files_changed` describe the landed commit. Inspect and clean up the residual paths yourself before
re-running.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Edits applied (and committed unless `--no-commit`), or a valid `--dry-run` preview |
| 1 | Edits rejected: invalid edit set, scope/path violation, `old` not matched exactly once, no-op edits, or a write failure (rolled back) |
| 2 | Usage error, disallowed model URL, repository is not a git work tree or is not clean, unreadable `--edits` file, commit failure, or incomplete rollback (`status: incomplete_rollback`) |
| 3 | Model transport error, timeout, HTTP error, or invalid model response (including content that is not a JSON object) |

## JSON receipt

With `--json`, stdout is one JSON object:

```json
{
  "command": "edit",
  "status": "applied",
  "edits_applied": 1,
  "files_changed": ["calc.py"],
  "commit_sha": "0123abc...",
  "patch_out": null,
  "detail": "applied 1 edit(s) to 1 file(s)",
  "metrics": {"http_status": 200, "api": "ollama", "tokens_input": 812, "tokens_output": 64, "elapsed_ms": 5210}
}
```

`status` is `applied`, `dry_run`, `rejected`, `model_error`, `error` or `partial_error` (only if a
commit already succeeded and final `--patch-out` export failed, in which case `commit_sha` and
`files_changed` report what landed). It is `incomplete_rollback` when a failed or rejected commit could not be rolled back completely (see [Hooks and rollback](#hooks-and-rollback)); that receipt also carries `residual_paths`. `commit_sha` is `null` when nothing
was committed; `patch_out` is the path written by `--patch-out` or `null`. For `apply`, `metrics` only has
`elapsed_ms`. With `--no-think` on native Ollama, `metrics.think` is `false`.

## Safety guarantees

- **Loopback-only by default.** `--model-url` must be `http://` with a port and a host of `localhost`,
  `127.0.0.0/8` or `[::1]`. Userinfo, query strings and fragments are refused. Anything else exits 2.
- **`--allow-lan`** additionally allows IP literals in the RFC 1918 private ranges (10/8, 172.16/12 and
  192.168/16), link-local `169.254.0.0/16` and `fe80::/10`, and unique-local `fc00::/7`. Public addresses and host
  names other than `localhost` are still refused (exit 2). Host names are never resolved, so a LAN
  model host must be given by IP address.
- Requests never use environment proxy settings and never follow redirects.
- **Scope.** Every edited path must be in the `--allow` list.
- **Paths.** Absolute paths, `..` components, any path with a `.git` component, paths escaping the
  repository, and symlinks (the target itself or any parent directory) are refused.
- **Exact-once.** Each `old` must match exactly once; otherwise the whole edit set is rejected.
- **Validate before writing.** All edits are checked and simulated in memory before any file is
  touched.
- **Atomic writes.** Files are written through temporary siblings and replaced. If any write fails,
  already-written files are restored to their original bytes and permissions, and newly created files
  and directories are removed. A failed rollback is reported explicitly. A killed process or power
  loss mid-write cannot be rolled back.
- **Clean tree & exclusive access.** The command refuses to run on a repository with uncommitted or
  untracked changes. It snapshots `HEAD`, the index tree, and all `--allow` target identities at
  start and rechecks them after inference and before writing, refusing stale plans (exit 2) if the
  repository changed concurrently. Exclusive access to the worktree is expected during a run.
- **Safe patch output.** `--patch-out` is validated and staged before any repository mutation,
  refuses destinations inside the target repository or `.git` metadata and symlink targets, and
  generates Git-compatible diffs preserving LF line semantics (including lone CR, `\u2028`, CRLF,
  and special filenames).

## Limitations

- Single-shot: one model call, no retries, no test runs, no repository exploration. If the model
  returns bad edits, the command exits 1 or 3 and the caller decides whether to try again.
- Only valid UTF-8 text files without NUL bytes are supported across both `edit` and `apply` (unpaired
  surrogates and NUL bytes are rejected before any filesystem write); edits replace exact text (no fuzzy matching).
- Files cannot be deleted or renamed.
- `--no-think` only affects native Ollama; thinking output from other servers is not stripped.
- Plain `http://` only; `https://` URLs are refused.

## Pairing with Mark-III-Gate (optional)

Hephaestus-Forge does not verify its edits. You can hand the result to an external verifier such as
[Mark-III-Gate](https://github.com/CimTS/Mark-III-Gate) (`mark-skeptic`), with no coupling between the
two tools:

```bash
# Commit produced by hephaestus
hephaestus edit --goal "..." --allow src/app.py --model-url http://127.0.0.1:11434 --model <model-name> --json
mark-skeptic --base HEAD~1 --head HEAD --allowed-files src/app.py ...

# Or a patch file, leaving the working tree uncommitted
hephaestus edit --goal "..." --allow src/app.py --model-url http://127.0.0.1:11434 --model <model-name> \
  --no-commit --patch-out /tmp/change.patch
mark-skeptic --base HEAD --patch /tmp/change.patch --allowed-files src/app.py ...
```

See the Mark-III-Gate documentation for its full options and verdict exit codes.

## Agent skill

`skills/hephaestus/SKILL.md` teaches coding agents how to call `hephaestus edit` and
`hephaestus apply`, respect `--allow`, interpret exit codes, and optionally hand the result to a
verifier.

## Development

```bash
pip install -e . pytest ruff
python -m pytest -q
ruff check src tests
```

The suite builds throwaway git repositories and local fake model servers; it needs no network and no
model.

## License

Apache-2.0. See `LICENSE`.
