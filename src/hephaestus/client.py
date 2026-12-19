"""Model endpoint validation and a single JSON-mode chat call (stdlib only)."""
from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_TIMEOUT_S = 300.0
MAX_RESPONSE_BYTES = 2 << 20
MAX_ERROR_BODY_BYTES = 4096
MAX_ERROR_SNIPPET_CHARS = 240
DEFAULT_REASONING_MAX_TOKENS = 4096
_CHARS_PER_TOKEN = 3
_CHAT_TEMPLATE_OVERHEAD_TOKENS = 64
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_URL_RE = re.compile(r"(?i)\b(?:https?|ftp|wss?)://\S+")
_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(authorization|proxy-authorization|x-api-key|api[-_]?key|cookie|set-cookie)"
    r"\s*[:=]\s*(?:(?:bearer|basic|token)\s+)?[^\s,;\"'\}]+",
)
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|secret|access_token|refresh_token|api_token|token)\s*[:=]\s*[^\s,;\"'\}]+",
)
_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|gh[po]_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16})\b")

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

    def __init__(self, message: str, http_status: int = 0, metrics: dict | None = None):
        super().__init__(message)
        self.http_status = http_status
        self.metrics = dict(metrics) if metrics is not None else {}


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


def _sanitize_error_snippet(raw_text: str) -> str:
    """Extract and sanitize a bounded snippet from an HTTP 4xx/5xx error body."""
    text = raw_text.strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            text = err["message"]
        elif isinstance(err, str):
            text = err
        elif isinstance(parsed.get("detail"), str):
            text = parsed["detail"]
        elif isinstance(parsed.get("message"), str):
            text = parsed["message"]
    text = _CONTROL_RE.sub(" ", text)
    text = " ".join(text.split())
    text = _URL_RE.sub("[redacted-url]", text)
    text = _HEADER_SECRET_RE.sub(r"\1=[redacted]", text)
    text = _AUTH_SCHEME_RE.sub(r"\1 [redacted]", text)
    text = _TOKEN_RE.sub("[redacted]", text)
    text = _SECRET_KV_RE.sub(r"\1=[redacted]", text)
    if len(text) > MAX_ERROR_SNIPPET_CHARS:
        text = text[: MAX_ERROR_SNIPPET_CHARS - 3].rstrip() + "..."
    return text


def _read_error_snippet(exc: urllib.error.HTTPError) -> str:
    if not (400 <= exc.code < 600):
        return ""
    try:
        raw = exc.read(MAX_ERROR_BODY_BYTES)
    except (OSError, ValueError):
        return ""
    finally:
        with contextlib.suppress(OSError, ValueError):
            exc.close()
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return ""
    return _sanitize_error_snippet(raw.decode("utf-8", errors="replace"))


def parse_chat_response(raw: bytes, *, is_openai: bool) -> tuple[str, int, int, str | None]:
    """Validate and extract (content, tokens_input, tokens_output, finish_reason) from a chat response."""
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
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict):
            raise ModelError("model response choice missing 'message' object")
        usage = data.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise ModelError("model response 'usage' must be an object")
        tok_in = _safe_token_count(usage.get("prompt_tokens") if usage else 0)
        tok_out = _safe_token_count(usage.get("completion_tokens") if usage else 0)
        raw_fr = choice.get("finish_reason")
        finish_reason = raw_fr if isinstance(raw_fr, str) and raw_fr else None
        parsed_metrics = {
            "tokens_input": tok_in,
            "tokens_output": tok_out,
            "finish_reason": finish_reason,
        }
        content = msg.get("content")
        if finish_reason == "length" and (content is None or (isinstance(content, str) and not content.strip())):
            raise ModelError(
                f"model exhausted token budget (finish_reason='length', completion_tokens={tok_out}) "
                "before producing JSON output; increase --max-tokens or lower --reasoning-effort",
                metrics=parsed_metrics,
            )
        if not isinstance(content, str):
            raise ModelError("model response message 'content' must be a string", metrics=parsed_metrics)
        return content, tok_in, tok_out, finish_reason
    msg = data.get("message")
    if not isinstance(msg, dict):
        raise ModelError("model response missing 'message' object")
    tok_in = _safe_token_count(data.get("prompt_eval_count"))
    tok_out = _safe_token_count(data.get("eval_count"))
    raw_dr = data.get("done_reason")
    finish_reason = raw_dr if isinstance(raw_dr, str) and raw_dr else None
    parsed_metrics = {
        "tokens_input": tok_in,
        "tokens_output": tok_out,
        "finish_reason": finish_reason,
    }
    content = msg.get("content")
    if finish_reason == "length" and (content is None or (isinstance(content, str) and not content.strip())):
        raise ModelError(
            f"model exhausted token budget (done_reason='length', eval_count={tok_out}) "
            "before producing JSON output; increase --max-tokens or lower --reasoning-effort",
            metrics=parsed_metrics,
        )
    if not isinstance(content, str):
        raise ModelError("model response message 'content' must be a string", metrics=parsed_metrics)
    return content, tok_in, tok_out, finish_reason


def derive_reasoning_max_tokens(
    prompt_chars: int,
    *,
    num_ctx: int | None = None,
    max_tokens: int | None = None,
) -> int:
    """Derive max_tokens for OpenAI-compatible reasoning calls from context headroom."""
    if isinstance(prompt_chars, bool) or not isinstance(prompt_chars, int) or prompt_chars < 0:
        raise ValueError("prompt_chars must be a non-negative integer")
    if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0):
        raise ValueError("num_ctx must be a positive integer")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0):
        raise ValueError("max_tokens must be a positive integer")

    if max_tokens is not None:
        return max_tokens
    if num_ctx is None:
        return DEFAULT_REASONING_MAX_TOKENS

    est_prompt_tokens = (prompt_chars + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN
    safety_margin = min(_CHAT_TEMPLATE_OVERHEAD_TOKENS, num_ctx // 4) + (est_prompt_tokens // 10)
    return max(1, num_ctx - est_prompt_tokens - safety_margin)


def build_request_body(
    model: str,
    system: str,
    user: str,
    *,
    is_openai: bool,
    no_think: bool = False,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    num_ctx: int | None = None,
    temperature: float = 0.0,
) -> dict:
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"invalid reasoning_effort: {reasoning_effort!r}")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0):
        raise ValueError("max_tokens must be a positive integer")
    if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0):
        raise ValueError("num_ctx must be a positive integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("temperature must be a non-negative finite number")

    temp_val: int | float = 0 if temperature == 0 else float(temperature)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if is_openai:
        # --no-think has no effect on OpenAI-compatible endpoints.
        body: dict = {
            "model": model,
            "messages": messages,
            "temperature": temp_val,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
            body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
            effective_max_tokens: int | None = derive_reasoning_max_tokens(
                len(system) + len(user),
                num_ctx=num_ctx,
                max_tokens=max_tokens,
            )
        else:
            effective_max_tokens = max_tokens
        if effective_max_tokens is not None:
            body["max_tokens"] = effective_max_tokens
        return body

    options: dict = {"temperature": temp_val}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    body = {
        "model": model,
        "messages": messages,
        "format": "json",
        "stream": False,
        "options": options,
    }
    if no_think:
        body["think"] = False
    return body


def call_model(
    model_url: str,
    model: str,
    system: str,
    user: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    no_think: bool = False,
    allow_lan: bool = False,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    num_ctx: int | None = None,
    temperature: float = 0.0,
) -> tuple[str, dict]:
    """Make one chat call. Returns (assistant_content, metrics). Raises UnsafeURL or ModelError."""
    url = validate_model_url(model_url, allow_lan=allow_lan)
    if not isinstance(model, str) or not MODEL_NAME.fullmatch(model):
        raise ValueError("invalid model name")
    endpoint, is_openai = chat_endpoint(url)
    body = build_request_body(
        model,
        system,
        user,
        is_openai=is_openai,
        no_think=no_think,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        temperature=temperature,
    )
    metrics: dict = {
        "api": "openai" if is_openai else "ollama",
        "http_status": 0,
        "tokens_input": 0,
        "tokens_output": 0,
        "finish_reason": None,
        "reasoning_effort": reasoning_effort,
    }
    if no_think and not is_openai:
        metrics["think"] = False
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _opener().open(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        metrics["http_status"] = exc.code
        snippet = _read_error_snippet(exc)
        detail = f"model HTTP error {exc.code}: {snippet}" if snippet else f"model HTTP error {exc.code}"
        raise ModelError(detail, exc.code, metrics=metrics) from exc
    except TimeoutError as exc:
        raise ModelError(f"model timed out after {timeout_s:g}s", metrics=metrics) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ModelError(f"model timed out after {timeout_s:g}s", metrics=metrics) from exc
        raise ModelError(f"model connection failed: {type(exc.reason).__name__}", metrics=metrics) from exc
    except (ConnectionError, OSError) as exc:
        raise ModelError(f"model connection failed: {type(exc).__name__}", metrics=metrics) from exc
    metrics["http_status"] = status
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ModelError("model response exceeded size limit", status, metrics=metrics)
    try:
        content, tok_in, tok_out, finish_reason = parse_chat_response(raw, is_openai=is_openai)
    except ModelError as exc:
        if exc.metrics:
            metrics.update(exc.metrics)
        exc.http_status = status
        exc.metrics = metrics
        raise
    metrics["tokens_input"] = tok_in
    metrics["tokens_output"] = tok_out
    metrics["finish_reason"] = finish_reason
    return content, metrics
