"""Exercise file-scope, rollback and text integrity through offline apply."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hephaestus import cli, edits, gitutil, prompt


class ApplyIntegrity(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.repo = Path(scratch.name) / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.export = self.repo.parent / "result.patch"

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", self.repo, "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True, timeout=10,
        ).stdout

    def baseline(self, files):
        for name, data in files.items():
            (self.repo / name).write_bytes(data)
        self.git("add", "-A")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base")
        return self.git("rev-parse", "HEAD")

    def apply(self, items, *extra):
        request = self.repo.parent / "request.json"
        request.write_text(json.dumps({"edits": items}), encoding="utf-8")
        output = io.StringIO()
        with redirect_stdout(output):
            rc = cli.main(["apply", "--repo", str(self.repo), "--edits", str(request),
                           "--allow", *(item["path"] for item in items),
                           "--patch-out", str(self.export), "--json", *extra])
        return rc, json.loads(output.getvalue())

    def hook(self, body):
        script = self.repo / ".git/hooks/pre-commit"
        script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        script.chmod(0o755)

    def test_literal_colon_path_commits_only_requested_file(self):
        self.baseline({":notes": b"old\n", "notes": b"other\n"})
        rc, data = self.apply([{"path": ":notes", "old": "old", "new": "new"},
                               {"path": ":fresh", "content": "created\n"}])
        self.assertEqual((rc, data["status"]), (0, "applied"), data)
        self.assertEqual(self.git("show", "HEAD::notes"), b"new\n")
        self.assertEqual(self.git("show", "HEAD::fresh"), b"created\n")
        self.assertEqual(self.git("show", "HEAD:notes"), b"other\n")
        self.assertEqual(data["files_changed"], [":fresh", ":notes"])
        self.assertEqual(self.git("status", "--porcelain"), b"")

    def test_index_restore_is_literal_with_and_without_a_base(self):
        for base in (None, "HEAD"):
            with self.subTest(base=base):
                if base:
                    self.baseline({"[id]": b"base", "i": b"other"})
                for name in ("[id]", "i"):
                    (self.repo / name).write_bytes(b"changed")
                self.git("add", "-A")
                gitutil.restore_index(self.repo, base, ["[id]"])
                self.assertEqual(self.git("diff", "--cached", "--name-only"), b"i\n")
                self.assertEqual(self.git("show", ":i"), b"changed")
                self.assertEqual((self.repo / "[id]").read_bytes(), b"changed")

    def test_fallback_requires_real_lines_and_matching_trailing_text(self):
        files = {
            "separator.txt": "prefix\u2028  tail\n".encode(),
            "return.txt": b"prefix\r  tail\n",
            "break.md": b"  tail  \n",
        }
        self.baseline(files)
        for name, raw in files.items():
            with self.subTest(name=name):
                rc, data = self.apply([{"path": name, "old": "    tail", "new": "    changed"}], "--dry-run")
                self.assertEqual((rc, data["status"]), (1, "rejected"))
                self.assertIn("matched 0 times", data["detail"])
                self.assertEqual((self.repo / name).read_bytes(), raw)
                self.assertFalse(self.export.exists())

    def test_preload_uses_the_same_physical_lines_as_edits(self):
        self.baseline({"note": "a\u2028b\rc\r\n\r\nlast".encode()})
        text, missing = prompt.preload_files(self.repo, ["note"])
        self.assertEqual(missing, [])
        self.assertEqual(text, "### File: note\n1: a\u2028b\rc\n2: \n3: last")

    def test_fallback_preserves_embedded_separators_in_replacement(self):
        self.baseline({"note": b"  first\r\n  second\r\n"})
        rc, data = self.apply([{"path": "note", "old": "    first", "new": "    a\u2028b\rc\n    more"}])
        self.assertEqual((rc, data["status"]), (0, "applied"), data)
        self.assertEqual((self.repo / "note").read_bytes(), "  a\u2028b\rc\r\n  more\r\n  second\r\n".encode())

    def test_exact_crlf_snippet_keeps_crlf_for_new_lines(self):
        self.baseline({"note": b"a\r\nb\r\nc\r\n"})
        rc, data = self.apply([{"path": "note", "old": "a\r\nb", "new": "x\ny"}])
        self.assertEqual((rc, data["status"]), (0, "applied"), data)
        self.assertEqual(self.git("show", "HEAD:note"), b"x\r\ny\r\nc\r\n")

    def test_model_output_must_contain_one_object(self):
        first = {"edits": [{"path": "one", "content": "{example}"}]}
        fence = chr(96) * 3
        block = f"{fence}json\n{json.dumps(first)}\n{fence}"
        alternative = block.replace("one", "two")
        self.assertEqual(edits.extract_json_object(f"Result:\n{block}\nDone."), first)
        for response in (block + "\n" + alternative, json.dumps([first]), json.dumps(["]", first]),
                         "[" + json.dumps(first), json.dumps(first) + "]", f"{fence}\n[{json.dumps(first)}]\n{fence}"):
            with self.subTest(response=response):
                self.assertIsNone(edits.extract_json_object(response))

    def test_failed_hook_does_not_revert_a_glob_sibling(self):
        base = self.baseline({"[id].txt": b"old\n", "i.txt": b"keep\n"})
        self.hook("echo unrelated > i.txt\nexit 1")
        rc, data = self.apply([{"path": "[id].txt", "old": "old", "new": "new"}])
        self.assertEqual(rc, 2)
        self.assertEqual((self.repo / "i.txt").read_bytes(), b"unrelated\n")
        self.assertEqual(data["status"], "incomplete_rollback")
        self.assertEqual(data["residual_paths"], ["i.txt"])
        self.assertEqual((self.repo / "[id].txt").read_bytes(), b"old\n")
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertFalse(self.export.exists())

    def test_incomplete_rollback_restores_private_mode_and_original_bytes(self):
        base = self.baseline({"a": b"old\r\n"})
        target = self.repo / "a"
        target.chmod(0o600)
        self.hook("echo keep > residual\nexit 1")
        rc, data = self.apply([{"path": "a", "old": "old", "new": "new"}])
        self.assertEqual((rc, data["status"]), (2, "incomplete_rollback"))
        self.assertEqual(data["residual_paths"], ["residual"])
        self.assertEqual(target.read_bytes(), b"old\r\n")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertEqual(self.git("diff", "--cached"), b"")
        self.assertFalse(self.export.exists())

    def test_failed_commit_preserves_existing_empty_parent(self):
        base = self.baseline({"keep": b"keep\n"})
        parent = self.repo / "existing"
        parent.mkdir()
        self.hook("exit 1")
        rc, data = self.apply([{"path": "existing/new/file", "content": "created"}])
        self.assertEqual((rc, data["status"]), (2, "error"))
        self.assertTrue(parent.is_dir())
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.assertFalse(self.export.exists())

    def test_no_commit_export_failure_preserves_existing_parent(self):
        self.baseline({"keep": b"keep\n"})
        parent = self.repo / "existing"
        parent.mkdir()
        replace = os.replace

        def fail_export(src, dst):
            if dst == self.export:
                raise OSError("export failed")
            replace(src, dst)

        with patch.object(os, "replace", fail_export):
            rc, data = self.apply([{"path": "existing/new/file", "content": "created"}], "--no-commit")
        self.assertEqual((rc, data["status"]), (2, "error"))
        self.assertTrue(parent.is_dir())
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.assertFalse(self.export.exists())

    def test_git_verification_error_cannot_hide_a_landed_commit(self):
        base = self.baseline({"a": b"old\n"})
        with patch.object(gitutil, "_committed_files", side_effect=gitutil.GitError("inspection failed")):
            rc, data = self.apply([{"path": "a", "old": "old", "new": "new"}])
        self.assertEqual((rc, data["status"]), (2, "error"))
        self.assertIn("inspection failed", data["detail"])
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertIsNone(data["commit_sha"])
        self.assertEqual((self.repo / "a").read_bytes(), b"old\n")
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.assertFalse(self.export.exists())
        self.assertEqual(list(self.repo.parent.glob(".hephaestus-*")), [])

    def test_export_and_restore_failures_are_reported_together(self):
        self.baseline({"a": b"old"})
        replace = os.replace

        def fail_export_and_restore(src, dst):
            if dst == self.export or Path(src).read_bytes() == b"old":
                raise OSError("write failed")
            replace(src, dst)

        with patch.object(os, "replace", fail_export_and_restore):
            rc, data = self.apply([{"path": "a", "old": "old", "new": "new"}], "--no-commit")
        self.assertEqual((rc, data["status"]), (2, "incomplete_rollback"))
        self.assertEqual(data["residual_paths"], ["a"])
        self.assertIn("export", data["detail"])
        self.assertEqual((self.repo / "a").read_bytes(), b"new")
        self.assertFalse(self.export.exists())
        self.assertEqual(list(self.repo.glob(".hephaestus-*")), [])

    def test_index_restore_failure_is_not_a_clean_rollback(self):
        base = self.baseline({"a": b"old"})
        self.hook("exit 1")
        with patch.object(gitutil, "restore_index", side_effect=gitutil.GitError("index unavailable")):
            rc, data = self.apply([{"path": "a", "old": "old", "new": "new"}])
        self.assertEqual((rc, data["status"]), (2, "incomplete_rollback"))
        self.assertIn("index unavailable", data["detail"])
        self.assertEqual(data["residual_paths"], ["a"])
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertEqual((self.repo / "a").read_bytes(), b"old")
        self.assertEqual(self.git("diff", "--cached", "--name-only"), b"a\n")
        self.assertFalse(self.export.exists())

    def test_failed_restore_identifies_residual_and_restores_other_targets(self):
        base = self.baseline({"a": b"old", "b": b"old"})
        self.hook("exit 1")
        replace = os.replace

        def fail_one_restore(src, dst):
            if dst == self.repo / "a" and Path(src).read_bytes() == b"old":
                raise OSError("restore failed")
            replace(src, dst)

        with patch.object(os, "replace", fail_one_restore):
            rc, data = self.apply([{"path": name, "old": "old", "new": "new"} for name in ("a", "b")])
        self.assertEqual((rc, data["status"]), (2, "incomplete_rollback"))
        self.assertEqual(data["residual_paths"], ["a"])
        self.assertEqual((self.repo / "b").read_bytes(), b"old")
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertEqual(self.git("diff", "--cached"), b"")
        self.assertFalse(self.export.exists())
        self.assertEqual(list(self.repo.glob(".hephaestus-*")), [])
        self.assertEqual(list(self.repo.parent.glob(".hephaestus-*")), [])
