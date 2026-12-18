"""Model URL policy (loopback-only default, --allow-lan) and request/response handling."""
from __future__ import annotations

import json

import pytest

from hephaestus.client import ModelError, UnsafeURL, call_model, chat_endpoint, validate_model_url

LOOPBACK_OK = [
    "http://127.0.0.1:11434",
    "http://localhost:11434",
    "http://LOCALHOST:11434/v1",
    "http://[::1]:11434",
    "http://127.0.0.2:8080",
    "http://127.255.255.254:80/api/chat",
]
LAN_OK = [
    "http://10.0.0.1:11434",
    "http://192.168.0.1:11434",
    "http://172.16.0.1:11434",
    "http://172.16.0.1:8443",
    "http://169.254.10.10:11434",
    "http://[fd00::1]:11434",
    "http://[fe80::1]:11434",
]
PUBLIC = [
    "http://192.0.2.10:11434",
    "http://198.51.100.7:11434",
    "http://203.0.113.9:11434",
    "http://8.8.8.8:11434",
    "http://example.com:11434",
    "http://model-host:11434",
    "https://api.example.com/v1",
]
BAD_SHAPE = [
    "",
    "ftp://127.0.0.1:11434",
    "https://127.0.0.1:11434",
    "http://127.0.0.1",
    "http://user:pass@127.0.0.1:11434",
    "http://127.0.0.1:11434?x=1",
    "http://127.0.0.1:11434#frag",
    "http://127.0.0.1:99999",
    "http://127.0.0.1:11434/a b",
]


@pytest.mark.parametrize("url", LOOPBACK_OK)
def test_loopback_accepted_by_default(url):
    assert validate_model_url(url) == url


@pytest.mark.parametrize("url", LAN_OK + PUBLIC + BAD_SHAPE)
def test_non_loopback_rejected_by_default(url):
    with pytest.raises(UnsafeURL):
        validate_model_url(url)


@pytest.mark.parametrize("url", LOOPBACK_OK + LAN_OK)
def test_allow_lan_accepts_loopback_and_private(url):
    assert validate_model_url(url, allow_lan=True) == url


@pytest.mark.parametrize("url", PUBLIC + BAD_SHAPE + ["http://user@10.0.0.1:11434", "http://10.0.0.1"])
def test_allow_lan_still_rejects_public_and_bad_shapes(url):
    with pytest.raises(UnsafeURL):
        validate_model_url(url, allow_lan=True)


def test_refusal_message_does_not_echo_url():
    with pytest.raises(UnsafeURL) as info:
        validate_model_url("http://user:secret@192.0.2.10:11434")
    assert "secret" not in str(info.value) and "192.0.2.10" not in str(info.value)


@pytest.mark.parametrize("base,endpoint,openai", [
    ("http://127.0.0.1:11434", "http://127.0.0.1:11434/api/chat", False),
    ("http://127.0.0.1:11434/", "http://127.0.0.1:11434/api/chat", False),
    ("http://127.0.0.1:11434/api/chat", "http://127.0.0.1:11434/api/chat", False),
    ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1/chat/completions", True),
    ("http://127.0.0.1:8080/v1/chat/completions", "http://127.0.0.1:8080/v1/chat/completions", True),
])
def test_chat_endpoint_selection(base, endpoint, openai):
    assert chat_endpoint(base) == (endpoint, openai)


def test_ollama_default_request_shape(fake_model):
    with fake_model({"edits": []}) as srv:
        content, metrics = call_model(srv.url, "m", "sys", "user")
    path, body = srv.requests[0]
    assert path == "/api/chat"
    assert body["format"] == "json" and body["stream"] is False
    assert body["options"] == {"temperature": 0}
    assert "think" not in body
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert json.loads(content) == {"edits": []}
    assert metrics["tokens_input"] == 110 and metrics["tokens_output"] == 40 and metrics["api"] == "ollama"


def test_no_think_sends_think_false_to_ollama(fake_model):
    with fake_model({"edits": []}) as srv:
        _, metrics = call_model(srv.url, "m", "s", "u", no_think=True)
    assert srv.requests[0][1]["think"] is False
    assert metrics["think"] is False


@pytest.mark.parametrize("suffix", ["/v1", "/v1/chat/completions"])
@pytest.mark.parametrize("no_think", [False, True])
def test_openai_request_shape_never_includes_think(fake_model, suffix, no_think):
    with fake_model({"edits": []}, openai_shape=True) as srv:
        _, metrics = call_model(srv.url + suffix, "m", "s", "u", no_think=no_think)
    path, body = srv.requests[0]
    assert path == "/v1/chat/completions"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0 and body["stream"] is False
    assert "think" not in body
    assert metrics["api"] == "openai" and metrics["tokens_input"] == 120


def test_http_error_is_model_error(fake_model):
    with fake_model({"edits": []}, status=500) as srv, pytest.raises(ModelError, match="HTTP error 500") as info:
        call_model(srv.url, "m", "s", "u")
    assert info.value.http_status == 500


def test_timeout_is_model_error(fake_model):
    with fake_model({"edits": []}, delay=1.0) as srv, pytest.raises(ModelError, match="timed out"):
        call_model(srv.url, "m", "s", "u", timeout_s=0.2)


def test_connection_refused_is_model_error():
    with pytest.raises(ModelError, match="connection failed"):
        call_model("http://127.0.0.1:9", "m", "s", "u", timeout_s=2)


def test_invalid_model_name():
    with pytest.raises(ValueError, match="invalid model name"):
        call_model("http://127.0.0.1:9", "bad name!", "s", "u")


def test_public_url_refused_before_any_request():
    with pytest.raises(UnsafeURL):
        call_model("http://192.0.2.10:11434", "m", "s", "u")


@pytest.mark.parametrize("openai_shape,raw_body", [
    (False, b"[]"),
    (False, b'"just a string"'),
    (False, b"123"),
    (False, b"null"),
    (False, b"not json at all"),
    (False, b"\xff\xfe\xfd"),
    (False, json.dumps({"message": "not-a-dict"}).encode()),
    (False, json.dumps({"message": None}).encode()),
    (False, json.dumps({"message": {"content": 123}}).encode()),
    (False, json.dumps({"message": {"content": ["list"]}}).encode()),
    (False, json.dumps({"message": {"content": None}}).encode()),
    (True, b"[]"),
    (True, json.dumps({"choices": "not-a-list"}).encode()),
    (True, json.dumps({"choices": []}).encode()),
    (True, json.dumps({"choices": [123]}).encode()),
    (True, json.dumps({"choices": [{"message": "bad"}]}).encode()),
    (True, json.dumps({"choices": [{"message": None}]}).encode()),
    (True, json.dumps({"choices": [{"message": {"content": 42}}]}).encode()),
    (True, json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": "bad"}).encode()),
])
def test_malformed_model_responses_raise_model_error(fake_model, openai_shape, raw_body):
    with fake_model(raw_body=raw_body) as srv:
        url = srv.url + "/v1" if openai_shape else srv.url
        with pytest.raises(ModelError):
            call_model(url, "m", "s", "u")
