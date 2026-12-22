"""Throwaway git repositories and local fake model servers for the offline suite."""
from __future__ import annotations

import http.server
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def init_repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    git(path, "init", "-q")
    git(path, "add", "-A")
    git(path, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init")
    return path


@pytest.fixture
def repo(tmp_path):
    return init_repo(tmp_path / "repo", {
        "calc.py": "def add(a, b):\n    return a - b\n\n\ndef double(x):\n    return x * 2\n",
        "util.py": "VALUE = 1\n",
        "pkg/mod.py": "NAME = 'mod'\n",
    })


class FakeModel:
    """Local HTTP server that records requests and replies with a scripted body."""

    def __init__(self, reply=None, *, raw_body: bytes | None = None, openai_shape: bool = False,
                 status: int = 200, delay: float = 0.0):
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                try:
                    outer.requests.append((self.path, json.loads(body)))
                except ValueError:
                    outer.requests.append((self.path, {}))
                if delay:
                    time.sleep(delay)
                if raw_body is not None:
                    payload = raw_body
                else:
                    content = reply if isinstance(reply, str) else json.dumps(reply)
                    if openai_shape:
                        payload = json.dumps({"choices": [{"message": {"content": content}}],
                                              "usage": {"prompt_tokens": 120, "completion_tokens": 45}}).encode()
                    else:
                        payload = json.dumps({"message": {"content": content}, "prompt_eval_count": 110,
                                              "eval_count": 40}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_model():
    return FakeModel
