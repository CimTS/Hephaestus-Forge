"""Repository hygiene: no internal hostnames, personal paths, usernames, LAN addresses or origin-project references.

Forbidden tokens are assembled from fragments so this file never contains them verbatim.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _j(*parts: str) -> str:
    return "".join(parts)


# Case-insensitive substrings.
FORBIDDEN_SUBSTRINGS = [
    _j("laf", "-lite"), _j("laf", "_lite"), _j("local-", "autonomous"), _j("factory", "-work"),
    _j("hw", "s1"), _j("str", "onk"), _j("white", "-cor", "sair"), _j("lw", "s1"), _j("aur", "ora"),
    _j("caro", "line"), _j("ne", "on"), _j("gate", "_suite"), _j("orches", "trator"),
    _j("cim", "arron"), _j("range", "line"), _j("/ho", "me/"), _j("/Us", "ers/"), _j("C:\\", "Users"),
    _j("qw", "en3"), _j("ske", "ptic_run"), _j("brain", "_loop"),
    _j("192.168.", "1.50"), _j("10.0.", "0.5"),
]
# Case-sensitive whole words.
FORBIDDEN_WORDS = [_j("L", "AF"), _j("D", "9"), _j("jo", "hn"), _j("Jo", "hn"), _j("Ne", "on")]
# Private LAN addresses other than the generic documentation examples used by the --allow-lan tests.
ALLOWED_LAN_LITERALS = {"10.0.0.1", "192.168.0.1", "172.16.0.1"}
LAN_LITERAL_RE = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")

PUBLIC_REPO_SLUGS = ("CimTS/Hephaestus-Forge", "CimTS/Mark-III-Gate")
PUBLIC_COPYRIGHT_OWNER = "CimTS"


def repo_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode()
        names = [n for n in out.split("\0") if n]
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    return [ROOT / n for n in names if (ROOT / n).is_file()]


def scan(text: str) -> list[str]:
    for slug in PUBLIC_REPO_SLUGS:
        text = text.replace(slug, "")
    text = re.sub(rf"\b{re.escape(PUBLIC_COPYRIGHT_OWNER)}\b", "", text)
    low = text.lower()
    hits = [t for t in FORBIDDEN_SUBSTRINGS if t.lower() in low]
    hits += [w for w in FORBIDDEN_WORDS if re.search(rf"\b{re.escape(w)}\b", text)]
    # Network bases written as CIDR ranges (e.g. the RFC 1918 ranges) are documentation, not hosts.
    hits += [m.group(0) for m in LAN_LITERAL_RE.finditer(text)
             if m.group(0) not in ALLOWED_LAN_LITERALS and not text[m.end():].startswith("/")]
    if re.search(r"\b" + _j("cim", "ts") + r"\b", text, re.IGNORECASE):
        hits.append(_j("cim", "ts"))
    return hits


def test_scanner_catches_planted_tokens():
    for token in FORBIDDEN_SUBSTRINGS:
        assert scan(f"x {token.upper()} y"), token
    for word in FORBIDDEN_WORDS:
        assert scan(f"by {word}."), word
    assert scan("host " + "192.168." + "7.7")
    assert scan("host " + "10." + "1.2.3")
    assert not scan("lan hosts 10.0.0.1 192.168.0.1 172.16.0.1 and docs 192.0.2.10")
    assert not scan("the laughing fafnir uses a launcher")
    for slug in PUBLIC_REPO_SLUGS:
        assert not scan("git clone https://github.com/" + slug + ".git")
        assert scan("see " + slug.lower())


def test_no_internal_names_paths_or_addresses_anywhere():
    files = repo_files()
    assert any(f.name == "README.md" for f in files)
    leaks = {}
    for f in files:
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        hits = scan(text) + scan(str(f.relative_to(ROOT)))
        if hits:
            leaks[str(f.relative_to(ROOT))] = sorted(set(hits))
    assert leaks == {}


def test_package_is_stdlib_only():
    for f in (ROOT / "src" / "hephaestus").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                assert top in sys.stdlib_module_names or top == "hephaestus", (f, n)


def test_pyproject_metadata():
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert proj["name"] == "hephaestus-forge"
    assert proj["version"] == "0.1.0"
    assert proj["requires-python"] == ">=3.11"
    assert proj["license"] == "Apache-2.0"
    assert proj["scripts"] == {"hephaestus": "hephaestus.cli:main"}
    assert proj["dependencies"] == []
    assert "Apache License" in (ROOT / "LICENSE").read_text()
    assert "Version 2.0" in (ROOT / "LICENSE").read_text()
    from hephaestus import __version__
    assert __version__ == proj["version"]


def test_skill_frontmatter():
    text = (ROOT / "skills" / "hephaestus" / "SKILL.md").read_text()
    m = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert m, "missing YAML frontmatter"
    fields = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    assert fields["name"] == "hephaestus"
    assert fields["license"] == "Apache-2.0"
    assert len(fields["description"]) > 40
    assert "hephaestus edit" in text and "hephaestus apply" in text
