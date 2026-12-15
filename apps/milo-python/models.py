"""Which chat model Milo thinks with: the /model command's catalog and memory.

Borrowed from OpenClaw's selector: models are named as ``provider/id`` refs,
a short curated alias list sits on top of the provider's live ``/models``
list, matching is ranked (narrowest tier wins, ambiguity refuses rather than
guesses), and the confirmation always prints the full resolved ref.

The switch itself is ``llm.set_model``. This module only decides *what* to
switch to and remembers it in ``data/model`` across restarts. An env var
(``MILO_LLM_MODEL`` / ``MILO_LLM_BASE_URL``, real or from ``.env``) always
beats the saved pick, the same "real env wins" rule as ``.env`` itself.

Imports only ``llm`` and ``ui``.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

import requests

import llm
import ui

GROQ_URL = "https://api.groq.com/openai/v1"
LOCAL_URL = "http://127.0.0.1:8080/v1"
WIRO_URL = "https://llm.wiro.ai/v1"
# The bigger local model, served by llama-server somewhere on the home network
# (the Mac, later the Milo box). Its address lives in config, not in code.
HOME_URL = os.environ.get("MILO_LLM_HOME_URL", "http://127.0.0.1:8083/v1")
PROVIDERS = {"groq": GROQ_URL, "wiro": WIRO_URL, "local": LOCAL_URL, "home": HOME_URL}
LIVE_PROVIDERS = ("groq", "wiro")   # the ones with a /models list worth fetching

MODEL_FILE = Path(__file__).resolve().parents[2] / "data" / "model"
ENV_VARS = ("MILO_LLM_MODEL", "MILO_LLM_BASE_URL")

# Live ids that aren't chat models: speech, guardrail classifiers.
_NON_CHAT = ("whisper", "orpheus", "tts", "guard", "playai")
# Substrings of a live id that mark a reasoning model (takes reasoning_*).
_REASONING_HINTS = llm.REASONING_HINTS


class Choice(NamedTuple):
    alias: str          # "" for a live-list model with no alias
    provider: str       # key of PROVIDERS
    model: str
    reasoning: bool

    @property
    def ref(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def base_url(self) -> str:
        return PROVIDERS[self.provider]


# Order is the /model numbering. Checked against Groq's live list 2026-10-07.
ALIASES: list[Choice] = [
    Choice("oss", "groq", "openai/gpt-oss-120b", True),
    Choice("oss20", "groq", "openai/gpt-oss-20b", True),
    Choice("qwen", "groq", "qwen/qwen3.8-27b", True),
    Choice("local", "local", "qwen3.5-4b", False),
    # Wiro hosts an ablated Qwen that doesn't refuse desktop agent work. Not a
    # reasoning model as far as the request goes: the gateway takes no reasoning_*.
    Choice("wiro", "wiro", "qwen/qwen3-8-27b-obliterated", False),
    # Last so the /model numbers above don't move.
    # Qwen3 30B-A3B on llama-server (start-llama-server-30b.sh). Local, so no
    # reasoning_* is sent; the server's --reasoning off keeps thinking out of content.
    Choice("local-30b", "home", "qwen3-30b-a3b", False),
]

_live_cache: dict[str, list[str]] = {}
# llm's globals before restore() touches them: env or built-in. What reset() returns to.
_STARTUP = (llm.BASE_URL, llm.MODEL, llm.REASONING)


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #
def is_chat_id(model_id: str) -> bool:
    low = model_id.lower()
    return not any(k in low for k in _NON_CHAT)


def from_live(model_id: str, provider: str = "groq") -> Choice:
    """A live-list id as a Choice, reusing its alias entry if it has one."""
    for c in ALIASES:
        if c.provider == provider and c.model == model_id:
            return c
    if provider == "wiro":
        return Choice("", "wiro", model_id, False)
    low = model_id.lower()
    return Choice("", provider, model_id, any(k in low for k in _REASONING_HINTS))


def list_live(provider: str = "groq", *, refresh: bool = False) -> list[str]:
    """A provider's chat model ids, cached for the process. [] if it can't be
    reached, or (Wiro) if there's no key, so no request is made at all."""
    if provider not in LIVE_PROVIDERS:
        return []
    if provider in _live_cache and not refresh:
        return _live_cache[provider]
    url = PROVIDERS[provider]
    if llm._is_remote(url) and not llm._key_for(url):
        return []
    try:
        r = requests.get(f"{url}/models", headers=llm._headers(url), timeout=(3, 5))
        r.raise_for_status()
        ids = sorted(m["id"] for m in r.json().get("data", []) if is_chat_id(m["id"]))
    except Exception as e:
        ui.note(f"models: {provider} live list failed: {type(e).__name__}: {e}")
        return []
    _live_cache[provider] = ids
    return ids


def catalog(live_ids: list[str], wiro_ids: list[str] = ()) -> list[Choice]:
    """Aliases first, in order, then every live id they don't already cover."""
    out = list(ALIASES)
    seen = {c.ref for c in out}
    for provider, ids in (("groq", live_ids), ("wiro", wiro_ids)):
        for mid in ids:
            c = from_live(mid, provider)
            if c.ref not in seen:
                out.append(c)
                seen.add(c.ref)
    return out


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
def _words(s: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9.]+", s.lower()) if w]


def resolve(query: str, live_ids: list[str],
            wiro_ids: list[str] = ()) -> tuple[Choice | None, list[Choice]]:
    """Ranked match of ``query`` against the catalog.

    Tiers, narrowest non-empty wins: a list number, then exact alias / id /
    ``provider/id``, then every query word being a whole word of the id, then
    prefix, then substring. One match in the winning tier is the answer; two
    or more return ``(None, candidates)`` so the caller lists them instead of
    guessing. No match anywhere is ``(None, [])``. One exception in the prefix
    tier: when one alias starts all the others ("local" inside "local-30b"),
    that shortest alias is the narrowest thing the prefix can mean.
    """
    q = query.strip().lower()
    if not q:
        return None, []
    if q.isdigit():
        n = int(q)
        return (ALIASES[n - 1], []) if 1 <= n <= len(ALIASES) else (None, [])

    cands = catalog(live_ids, wiro_ids)
    fields = {c.ref: {c.alias, c.model.lower(), c.ref.lower()} - {""} for c in cands}
    q_words = _words(q)

    def tier(pred) -> list[Choice]:
        return [c for c in cands if pred(c)]

    tiers = [
        lambda c: q in fields[c.ref],
        lambda c: bool(q_words) and all(w in _words(c.ref + " " + c.alias) for w in q_words),
        lambda c: any(f.startswith(q) for f in fields[c.ref])
                  or any(f.split("/")[-1].startswith(q) for f in fields[c.ref]),
        lambda c: any(q in f for f in fields[c.ref]),
    ]
    for i, pred in enumerate(tiers):
        hits = tier(pred)
        if len(hits) == 1:
            return hits[0], []
        if hits:
            nested = _nested_alias(hits) if i == 2 else None
            return (nested, []) if nested else (None, hits)
    return None, []


def _nested_alias(hits: list[Choice]) -> Choice | None:
    """The hit whose alias starts every other hit's alias, or None."""
    for c in hits:
        if c.alias and all(o is c or o.alias.startswith(c.alias) for o in hits):
            return c
    return None


# --------------------------------------------------------------------------- #
# Current state + persistence
# --------------------------------------------------------------------------- #
def env_pinned() -> bool:
    """True when an env var (real or .env) chose the model, so it beats data/model."""
    return any(os.environ.get(k) for k in ENV_VARS)


def provider_of(base_url: str) -> str:
    for name, url in PROVIDERS.items():
        if base_url.rstrip("/") == url:
            return name
    return urlparse(base_url).netloc or base_url


def current_ref() -> str:
    return f"{provider_of(llm.BASE_URL)}/{llm.MODEL}"


def parse_ref(ref: str) -> Choice | None:
    """``provider/id`` back into a Choice, or None if the provider is unknown."""
    provider, _, model = ref.strip().partition("/")
    if provider not in PROVIDERS or not model:
        return None
    for c in ALIASES:
        if c.provider == provider and c.model == model:
            return c
    if provider in LIVE_PROVIDERS:
        return from_live(model, provider)
    return Choice("", provider, model, False)


def apply(choice: Choice) -> None:
    llm.set_model(choice.base_url, choice.model, choice.reasoning)


def save(choice: Choice) -> None:
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.write_text(choice.ref + "\n", encoding="utf-8")


def clear() -> None:
    try:
        MODEL_FILE.unlink()
    except FileNotFoundError:
        pass


def saved() -> Choice | None:
    try:
        return parse_ref(MODEL_FILE.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def source() -> str:
    """Where the current model came from: "env", "saved", or "default"."""
    if env_pinned():
        return "env"
    return "saved" if saved() is not None else "default"


def restore() -> Choice | None:
    """Apply the saved pick at startup. Env vars win; a bad file is ignored."""
    if env_pinned():
        return None
    c = saved()
    if c is not None:
        apply(c)
    return c


def reset() -> str:
    """Forget the saved pick and go back to the env / built-in model. Returns its ref."""
    clear()
    llm.set_model(*_STARTUP)
    return current_ref()
