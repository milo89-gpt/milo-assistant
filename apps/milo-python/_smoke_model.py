"""Smoke test for the /model selector (models.py + llm.set_model / probe).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_model.py

Fully offline: llm.requests.post is monkeypatched, the live Groq list is passed
in as literals, and models.MODEL_FILE points at a temp dir -- the real
data/model is asserted untouched at the end.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

import llm
import models

_TMP = Path(tempfile.mkdtemp(prefix="milo-model-smoke-"))
_REAL_FILE = models.MODEL_FILE
_REAL_BEFORE = _REAL_FILE.read_bytes() if _REAL_FILE.exists() else None
models.MODEL_FILE = _TMP / "model"

LIVE = ["allam-2-7b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
_START = (llm.BASE_URL, llm.MODEL, llm.REASONING)


def _restore_llm() -> None:
    llm.set_model(*_START)


def test_live_filter() -> None:
    print("== live filter ==")
    for bad in ("whisper-large-v3", "canopylabs/orpheus-v1-english",
                "meta-llama/llama-prompt-guard-2-22m", "openai/gpt-oss-safeguard-20b"):
        assert not models.is_chat_id(bad), bad
    assert models.is_chat_id("allam-2-7b")
    assert models.from_live("allam-2-7b").reasoning is False
    assert models.from_live("qwen/qwen3.8-27b").alias == "qwen"
    print("  ok")


def test_resolve() -> None:
    print("== resolve tiers ==")
    r = models.resolve
    assert r("1", LIVE)[0].alias == "oss"
    assert r("4", LIVE)[0].alias == "local"
    assert r("5", LIVE)[0].alias == "wiro"
    assert r("wiro", LIVE)[0].provider == "wiro"                       # alias beats provider word
    assert r("9", LIVE) == (None, [])
    assert r("oss20", LIVE)[0].model == "openai/gpt-oss-20b"           # exact alias
    assert r("openai/gpt-oss-120b", LIVE)[0].alias == "oss"            # exact id
    assert r("groq/allam-2-7b", LIVE)[0].model == "allam-2-7b"         # exact ref
    assert r("120b", LIVE)[0].alias == "oss"                           # whole word
    assert r("allam", LIVE)[0].model == "allam-2-7b"                   # whole word, live-only
    c, cands = r("gpt", LIVE)                                          # ambiguous
    assert c is None and {x.alias for x in cands} == {"oss", "oss20"}, cands
    assert r("loc", LIVE)[0].alias == "local"                          # prefix
    assert r("nonesuch", LIVE) == (None, [])
    assert r("", LIVE) == (None, [])
    print("  ok")


def test_wiro() -> None:
    print("== wiro ==")
    ids = ["acme/some-qwen-30b", "acme/other-model"]
    c = models.from_live("acme/some-qwen-30b", "wiro")
    assert c.ref == "wiro/acme/some-qwen-30b" and c.reasoning is False
    assert models.parse_ref(c.ref) == c                                # ref round-trips
    assert models.resolve("some-qwen", LIVE, ids)[0] == c              # live-only wiro id
    assert models.resolve("groq/allam-2-7b", LIVE, ids)[0].provider == "groq"
    saved = (llm.API_KEY, llm.WIRO_API_KEY)
    try:
        llm.API_KEY, llm.WIRO_API_KEY = "g-key", "w-key"
        assert llm._headers(models.WIRO_URL) == {"Authorization": "Bearer w-key"}
        assert llm._headers(models.GROQ_URL) == {"Authorization": "Bearer g-key"}
        assert llm._headers(models.LOCAL_URL) == {}                    # never to local
        llm.set_model(models.WIRO_URL, "acme/some-qwen-30b", True)     # even if flagged
        assert llm._reasoning_params(models.WIRO_URL) == {}
        llm.WIRO_API_KEY = ""
        assert "WIRO_API_KEY" in llm.configured(models.WIRO_URL)
        assert llm.configured(models.GROQ_URL) is None
        assert models.list_live("wiro") == []                          # no key, no request
    finally:
        llm.API_KEY, llm.WIRO_API_KEY = saved
        _restore_llm()
    print("  ok")


def test_persistence() -> None:
    print("== persistence ==")
    saved_env = {k: os.environ.pop(k, None) for k in models.ENV_VARS}
    try:
        assert models.saved() is None and models.source() == "default"
        models.save(models.ALIASES[2])
        assert models.saved() == models.ALIASES[2]
        assert models.source() == "saved"
        assert models.restore() == models.ALIASES[2]
        assert llm.MODEL == "qwen/qwen3.8-27b" and llm.REASONING is True
        models.MODEL_FILE.write_text("bogus/thing\n")
        assert models.saved() is None                                  # corrupt -> ignored
        models.save(models.from_live("allam-2-7b"))
        assert models.restore().model == "allam-2-7b" and llm.REASONING is False
        # Env wins: the saved pick is not applied.
        os.environ["MILO_LLM_MODEL"] = "openai/gpt-oss-20b"
        _restore_llm()
        assert models.restore() is None and llm.MODEL == _START[1]
        assert models.source() == "env"
        del os.environ["MILO_LLM_MODEL"]
        models.reset()
        assert not models.MODEL_FILE.exists() and llm.MODEL == _START[1]
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v
        _restore_llm()
    print("  ok")


def test_reasoning_gate() -> None:
    print("== reasoning gate ==")
    try:
        llm.set_model(models.GROQ_URL, "allam-2-7b", False)
        assert llm._reasoning_params(models.GROQ_URL) == {}
        llm.set_model(models.GROQ_URL, "openai/gpt-oss-120b", True)
        assert llm._reasoning_params(models.GROQ_URL)["reasoning_format"] == "hidden"
        assert llm._reasoning_params(models.LOCAL_URL) == {}
    finally:
        _restore_llm()
    print("  ok")


class _Resp:
    def __init__(self, status: int, body: dict | None = None):
        self.status_code, self._body, self.headers = status, body or {}, {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def close(self):
        pass


def test_probe() -> None:
    print("== probe ==")
    real_post, seen = llm.requests.post, []

    def fake(status, body=None):
        def post(url, **kw):
            seen.append((url, kw["json"]))
            return _Resp(status, body)
        return post

    try:
        llm.requests.post = fake(200)
        assert llm.probe(models.GROQ_URL, "allam-2-7b", False, [{"x": 1}]) is None
        url, payload = seen[-1]
        assert url.startswith(models.GROQ_URL)
        assert "reasoning_format" not in payload and payload["tools"] == [{"x": 1}]
        assert llm.REASONING == _START[2]                              # restored

        llm.requests.post = fake(400, {"error": {"message": "tools not supported"}})
        n = len(seen)
        why = llm.probe(models.GROQ_URL, "x", True)
        assert why == "HTTP 400: tools not supported", why
        assert len(seen) == n + 1, "probe must not retry or fall back"
        assert llm.MODEL == _START[1] and not llm._fallback_turn

        llm.requests.post = fake(401)
        assert llm.probe(models.GROQ_URL, "x", True) == "401 unauthorized"
    finally:
        llm.requests.post = real_post
    print("  ok")


def test_local_30b() -> None:
    print("== local-30b ==")
    c, cands = models.resolve("local-30b", LIVE)
    assert c is not None and not cands, cands
    assert c.ref == "home/qwen3-30b-a3b" and c.base_url == models.HOME_URL
    assert models.resolve("local", LIVE)[0].model == "qwen3.5-4b"     # the 4B keeps its name
    assert models.resolve("5", LIVE)[0].alias == "wiro"                # numbers don't move
    assert models.resolve(str(len(models.ALIASES)), LIVE)[0] == c
    assert models.parse_ref(c.ref) == c and models.from_live(c.model, "home") == c
    # The URL comes from config, so the Mac's address is never in code.
    env = {**os.environ, "MILO_LLM_HOME_URL": "http://192.168.1.20:8083/v1"}
    out = subprocess.run([sys.executable, "-c",
                          "import models, llm; c = models.resolve('local-30b', [])[0];"
                          "print(c.base_url, llm.configured(c.base_url) is None)"],
                         env=env, capture_output=True, text=True, cwd=Path(__file__).parent)
    assert out.stdout.split()[-2:] == ["http://192.168.1.20:8083/v1", "True"], out
    try:
        real_key = llm.API_KEY
        llm.API_KEY = ""
        lan = "http://192.168.1.20:8083/v1"
        assert llm.configured(lan) is None, "the home 30B needs no key"
        llm.set_model(lan, c.model, c.reasoning)
        assert llm._reasoning_params(lan) == {}
        assert models.provider_of(lan) != "groq"
    finally:
        llm.API_KEY = real_key
        _restore_llm()
    print("  ok")


def main() -> int:
    try:
        test_live_filter()
        test_resolve()
        test_wiro()
        test_persistence()
        test_reasoning_gate()
        test_probe()
        test_local_30b()
        after = _REAL_FILE.read_bytes() if _REAL_FILE.exists() else None
        assert after == _REAL_BEFORE, "real data/model was touched"
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    print("[smoke] model selector OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
