"""Model endpoint validation and a single JSON-mode chat call (stdlib only)."""
from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_TIMEOUT_S = 300.0
MAX_RESPONSE_BYTES = 2 << 20
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")

_LAN_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10",
))

LOOPBACK_ONLY_MESSAGE = (
    "refused model URL: by default only loopback endpoints are allowed "
    "(http://localhost, http://127.0.0.0/8 or http://[::1], with a port; no userinfo, query or fragment). "
    "Pass --allow-lan to also allow private LAN addresses"
)
LAN_MESSAGE = (
    "refused model URL: with --allow-lan only loopback, private LAN (RFC 1918), link-local and "
    "unique-local addresses given as IP literals are allowed (no userinfo, query or fragment); "
    "public addresses and host names other than localhost are never allowed"
)


class UnsafeURL(ValueError):
    """The model endpoint is not allowed."""


class ModelError(RuntimeError):
    """The model could not be reached, timed out, or returned an unusable response."""

    def __init__(self, message: str, http_status: int = 0):
        super().__init__(message)
        self.http_status = http_status


def _classify_host(host: str) -> str:
    """Return 'loopback', 'lan' or 'other' for a URL host (IP literal or name)."""
    if host == "localhost":
        return "loopback"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "other"
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return "loopback"
    if any(ip.version == net.version and ip in net for net in _LAN_NETWORKS):
        return "lan"
    return "other"


def validate_model_url(url: str, *, allow_lan: bool = False) -> str:
    """Validate the model URL. The URL itself is never echoed (it may hold secrets)."""
    text = url.strip() if isinstance(url, str) else ""
    if not text or any(c.isspace() or ord(c) < 32 or c == "\\" for c in text):
        raise UnsafeURL(LAN_MESSAGE if allow_lan else LOOPBACK_ONLY_MESSAGE)
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
        host = parts.hostname
    except ValueError as exc:
        raise UnsafeURL(LAN_MESSAGE if allow_lan else LOOPBACK_ONLY_MESSAGE) from exc
    bad_shape = (
        parts.scheme != "http" or not host or not port
        or "@" in parts.netloc or parts.username is not None or parts.password is not None
        or parts.query or parts.fragment
    )
    if bad_shape:
        raise UnsafeURL(LAN_MESSAGE if allow_lan else LOOPBACK_ONLY_MESSAGE)
    kind = _classify_host(host or "")
    if kind == "loopback" or (allow_lan and kind == "lan"):
        return text
    raise UnsafeURL(LAN_MESSAGE if allow_lan else LOOPBACK_ONLY_MESSAGE)


def chat_endpoint(base_url: str) -> tuple[str, bool]:
    """Return (endpoint_url, is_openai_compatible)."""
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/v1/chat/completions"):
        return trimmed, True
    if trimmed.endswith("/v1"):
        return trimmed + "/chat/completions", True
    if trimmed.endswith("/api/chat"):
        return trimmed, False
    return trimmed + "/api/chat", False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirects are not followed", headers, fp)


def _opener() -> urllib.request.OpenerDirector:
    # Never use environment proxies: the request must go straight to the validated endpoint.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _safe_token_count(value: object) -> int:
    return value if type(value) is int and value >= 0 else 0


def parse_chat_response(raw: bytes, *, is_openai: bool) -> tuple[str, int, int]:
    """Validate and extract (content, tokens_input, tokens_output) from a chat response."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelError("model response is not valid UTF-8") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ModelError("model response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ModelError(f"model response JSON must be an object, got {type(data).__name__}")
    if is_openai:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelError("model response missing valid 'choices' list")
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise ModelError("model response choice missing 'message' object")
        content = msg.get("content")
        if not isinstance(content, str):
            raise ModelError("model response message 'content' must be a string")
        usage = data.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise ModelError("model response 'usage' must be an object")
        tok_in = _safe_token_count(usage.get("prompt_tokens") if usage else 0)
        tok_out = _safe_token_count(usage.get("completion_tokens") if usage else 0)
        return content, tok_in, tok_out
    msg = data.get("message")
    if not isinstance(msg, dict):
        raise ModelError("model response missing 'message' object")
    content = msg.get("content")
    if not isinstance(content, str):
        raise ModelError("model response message 'content' must be a string")
    return content, _safe_token_count(data.get("prompt_eval_count")), _safe_token_count(data.get("eval_count"))


def build_request_body(model: str, system: str, user: str, *, is_openai: bool, no_think: bool) -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if is_openai:
        # --no-think has no effect on OpenAI-compatible endpoints.
        return {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
    body: dict = {
        "model": model,
        "messages": messages,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }
    if no_think:
        body["think"] = False
    return body


def call_model(model_url: str, model: str, system: str, user: str, *, timeout_s: float = DEFAULT_TIMEOUT_S,
               no_think: bool = False, allow_lan: bool = False) -> tuple[str, dict]:
    """Make one chat call. Returns (assistant_content, metrics). Raises UnsafeURL or ModelError."""
    url = validate_model_url(model_url, allow_lan=allow_lan)
    if not isinstance(model, str) or not MODEL_NAME.fullmatch(model):
        raise ValueError("invalid model name")
    endpoint, is_openai = chat_endpoint(url)
    body = build_request_body(model, system, user, is_openai=is_openai, no_think=no_think)
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _opener().open(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise ModelError(f"model HTTP error {exc.code}", exc.code) from exc
    except TimeoutError as exc:
        raise ModelError(f"model timed out after {timeout_s:g}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ModelError(f"model timed out after {timeout_s:g}s") from exc
        raise ModelError(f"model connection failed: {type(exc.reason).__name__}") from exc
    except (ConnectionError, OSError) as exc:
        raise ModelError(f"model connection failed: {type(exc).__name__}") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ModelError("model response exceeded size limit", status)
    try:
        content, tok_in, tok_out = parse_chat_response(raw, is_openai=is_openai)
    except ModelError as exc:
        exc.http_status = status
        raise
    metrics = {
        "http_status": status,
        "api": "openai" if is_openai else "ollama",
        "tokens_input": tok_in,
        "tokens_output": tok_out,
    }
    if no_think and not is_openai:
        metrics["think"] = False
    return content, metrics
