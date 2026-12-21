"""Uniform indentation fallback for search/replace edits on any text file."""
from __future__ import annotations

import json

import pytest

from hephaestus import edits


def stage(root, name, content: bytes, old: str, new: str) -> str:
    target = root / name
    target.write_bytes(content)
    staged = edits.stage_edits(root, {"edits": [{"path": name, "old": old, "new": new}]}, (name,))
    return staged.staged[target.resolve()]


def reject(root, name, content: bytes, old: str, new: str) -> None:
    target = root / name
    target.write_bytes(content)
    with pytest.raises(edits.EditError, match="matched 0 times"):
        edits.stage_edits(root, {"edits": [{"path": name, "old": old, "new": new}]}, (name,))
    assert target.read_bytes() == content


# --- accepted uniform shifts -------------------------------------------------


def test_python_single_line_inside_triple_quoted_string_shifted_by_one_space(tmp_path):
    src = b'CASES = """\n assert.equal(a, b)\n assert.equal(c, d)\n"""\n'
    out = stage(tmp_path, "cases.py", src, "    assert.equal(a, b)", "    assert.equal(a, b, msg)")
    assert out == 'CASES = """\n assert.equal(a, b, msg)\n assert.equal(c, d)\n"""\n'


def test_python_block_shifted_by_four_spaces_keeps_relative_indent(tmp_path):
    src = b"class A:\n    def f(self):\n        if x:\n            return 1\n        return 2\n"
    out = stage(
        tmp_path,
        "mod.py",
        src,
        "if x:\n    return 1\nreturn 2",
        "if x:\n    return 10\nelse:\n    return 3\nreturn 2",
    )
    assert out == (
        "class A:\n    def f(self):\n        if x:\n            return 10\n"
        "        else:\n            return 3\n        return 2\n"
    )


def test_python_block_shifted_left_by_four_spaces(tmp_path):
    src = b"def f():\n    return 1\n"
    out = stage(tmp_path, "left.py", src, "        return 1", "        return 5")
    assert out == "def f():\n    return 5\n"


def test_javascript_uniform_shift(tmp_path):
    src = b"function f() {\n  if (x) {\n    return 1;\n  }\n}\n"
    out = stage(tmp_path, "app.js", src, "if (x) {\n  return 1;\n}", "if (x) {\n  return 2;\n}")
    assert out == "function f() {\n  if (x) {\n    return 2;\n  }\n}\n"


def test_css_uniform_shift(tmp_path):
    src = b".card {\n    color: red;\n    margin: 0;\n}\n"
    out = stage(tmp_path, "style.css", src, "color: red;\nmargin: 0;", "color: blue;\nmargin: 0;")
    assert out == ".card {\n    color: blue;\n    margin: 0;\n}\n"


def test_html_uniform_shift(tmp_path):
    src = b"<div>\n      <p>old</p>\n      <span>keep</span>\n</div>\n"
    out = stage(tmp_path, "page.html", src, "        <p>old</p>", "        <p>new</p>")
    assert out == "<div>\n      <p>new</p>\n      <span>keep</span>\n</div>\n"


def test_blank_lines_in_old_and_current_do_not_break_uniform_delta(tmp_path):
    src = b"def f():\n        a = 1\n\n        b = 2\n"
    out = stage(tmp_path, "blank.py", src, "a = 1\n\nb = 2", "a = 1\n\nb = 3")
    assert out == "def f():\n        a = 1\n\n        b = 3\n"


def test_crlf_line_endings_preserved_through_fallback(tmp_path):
    src = b"def f():\r\n    x = 1\r\n    y = 2\r\n"
    out = stage(tmp_path, "win.py", src, "x = 1\ny = 2", "x = 1\ny = 3\nz = 4")
    assert out == "def f():\r\n    x = 1\r\n    y = 3\r\n    z = 4\r\n"


def test_missing_trailing_newline_preserved_through_fallback(tmp_path):
    src = b"def f():\n    return 1"
    out = stage(tmp_path, "noeol.py", src, "        return 1", "        return 2")
    assert out == "def f():\n    return 2"


def test_new_without_trailing_newline_keeps_matched_trailing_newline(tmp_path):
    src = b"def f():\n    return 1\n"
    out = stage(tmp_path, "eol.py", src, "        return 1\n", "        return 2")
    assert out == "def f():\n    return 2\n"


def test_exact_match_is_preferred_over_fallback(tmp_path):
    src = b"    x = 1\n        x = 1\n"
    out = stage(tmp_path, "exact.py", src, "        x = 1", "        x = 2")
    assert out == "    x = 1\n        x = 2\n"


def test_json_validity_guard_still_rejects_invalid_json(tmp_path):
    valid = b'{\n "items": [\n  "alpha",\n  "beta"\n ]\n}\n'
    target = tmp_path / "broken.json"
    target.write_bytes(valid)
    with pytest.raises(edits.EditError, match="invalid JSON"):
        edits.stage_edits(
            tmp_path,
            {"edits": [{"path": "broken.json", "old": '    "alpha",', "new": '    "alpha"\n    "gamma",'}]},
            ("broken.json",),
        )
    assert target.read_bytes() == valid


def test_json_underflow_still_clamps_for_json_files(tmp_path):
    out = stage(tmp_path, "clamp.json", b'{\n "a": 1,\n "b": 2\n}\n', '    "a": 1,', '  "a": 10,\n    "c": 3,')
    assert out == '{\n"a": 10,\n "c": 3,\n "b": 2\n}\n'
    assert json.loads(out) == {"a": 10, "c": 3, "b": 2}


def test_uppercase_json_suffix_uses_json_rules(tmp_path):
    out = stage(tmp_path, "UP.JSON", b'{\n "a": 1\n}\n', '  "a": 1', '  "a": 2')
    assert out == '{\n "a": 2\n}\n'


# --- fail-closed rejections --------------------------------------------------


def test_rejects_ambiguous_stripped_matches(tmp_path):
    reject(tmp_path, "ambig.py", b"def a():\n    return 1\ndef b():\n    return 1\n", "        return 1", "        return 2")


def test_rejects_non_uniform_indent_delta(tmp_path):
    # First line shifts by +4, second by +6: not a uniform shift.
    reject(tmp_path, "nonuniform.py", b"def f():\n    if x:\n        return 1\n", "if x:\n  return 1", "if x:\n  return 2")


def test_non_uniform_delta_on_later_line_is_rejected(tmp_path):
    # First two lines agree on +4, the third shifts by +2.
    reject(
        tmp_path,
        "later.py",
        b"    a = 1\n        b = 2\n      c = 3\n",
        "a = 1\n    b = 2\n    c = 3",
        "a = 1\n    b = 2\n    c = 4",
    )


def test_python_single_line_plus_one_space_shift_in_multiline_block(tmp_path):
    src = b'CASES = """\n assert.equal(a, b)\n  assert.equal(c, d)\n"""\n'
    out = stage(tmp_path, "plus1.py", src, "assert.equal(a, b)\n assert.equal(c, d)", "assert.equal(a, x)\n assert.equal(c, d)")
    assert out == 'CASES = """\n assert.equal(a, x)\n  assert.equal(c, d)\n"""\n'


def test_rejects_leading_tab_in_current(tmp_path):
    reject(tmp_path, "Makefile", b"all:\n\techo hi\n", "  echo hi", "  echo bye")


def test_rejects_space_then_tab_indent_in_current(tmp_path):
    reject(tmp_path, "mixed.mk", b"all:\n \techo hi\n", "  echo hi", "  echo bye")


def test_rejects_leading_tab_in_old(tmp_path):
    reject(tmp_path, "old_tab.py", b"def f():\n    return 1\n", "\treturn 1", "\treturn 2")


def test_rejects_leading_tab_in_new(tmp_path):
    reject(tmp_path, "new_tab.py", b"def f():\n    return 1\n", "        return 1", "\treturn 2")


def test_rejects_negative_indent_underflow_in_non_json(tmp_path):
    # delta = -3; new line "  y = 2" would need -1 leading spaces.
    reject(tmp_path, "under.py", b"    x = 1\n", "       x = 1", "       x = 1\n  y = 2")


def test_accepts_underflow_boundary_reaching_exactly_zero(tmp_path):
    out = stage(tmp_path, "zero.py", b"    x = 1\n", "       x = 1", "       x = 1\n   y = 2")
    assert out == "    x = 1\ny = 2\n"


def test_rejects_all_blank_old(tmp_path):
    reject(tmp_path, "blankold.py", b"a\n\n\nb\n", " \n ", "x")


def test_rejects_when_no_stripped_match_exists(tmp_path):
    reject(tmp_path, "nomatch.py", b"def f():\n    return 1\n", "return 9", "return 2")
