"""The LLM client retries only failures where the request never left this machine."""

import io
import json
import socket
import urllib.error

import pytest

from rag import llm as llm_module
from rag.llm import LLMError, OpenAICompatibleLLM

OK = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fake_urlopen(failures):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        if failures:
            raise failures.pop(0)
        return FakeResponse(json.dumps(OK).encode())

    return urlopen, calls


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)


def test_dns_failure_is_retried(monkeypatch):
    dns = urllib.error.URLError(socket.gaierror(11002, "getaddrinfo failed"))
    urlopen, calls = fake_urlopen([dns, dns])
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", urlopen)
    reply = OpenAICompatibleLLM("http://x/v1", "m").chat([{"role": "user", "content": "q"}])
    assert reply.text == "hi" and len(calls) == 3


def test_gives_up_after_the_retries(monkeypatch):
    refused = urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    urlopen, calls = fake_urlopen([refused] * 5)
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", urlopen)
    with pytest.raises(LLMError, match="Cannot reach"):
        OpenAICompatibleLLM("http://x/v1", "m", connect_retries=2).chat([])
    assert len(calls) == 3


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("read timed out"))],
)
def test_timeouts_are_not_retried(monkeypatch, error):
    """A timed-out request may already be answered and billed upstream."""
    urlopen, calls = fake_urlopen([error])
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", urlopen)
    with pytest.raises(LLMError):
        OpenAICompatibleLLM("http://x/v1", "m").chat([])
    assert len(calls) == 1
