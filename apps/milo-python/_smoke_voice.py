"""Offline smoke for /voice: resolution, persistence, and synth routing.

No network, no audio, no models: _eleven/_kitten are monkeypatched and
speak.VOICE_FILE is redirected to a temp dir.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import loop
import speak


def check(label: str, cond: bool) -> None:
    print(("  OK  " if cond else "  FAIL ") + label)
    if not cond:
        sys.exit(1)


def test_resolve() -> None:
    print("== resolve ==")
    r = lambda q: loop._resolve_voice(q)[0]
    check("number", r("2").ref == "eleven/adam")
    check("number out of range", r("7") is None)
    check("name", r("Bruno").ref == "kitten/bruno")
    check("ref", r("eleven/rachel").ref == "eleven/rachel")
    check("prefix", r("lu").ref == "kitten/luna")
    check("unknown", r("zzz") is None)
    v, cands = loop._resolve_voice("e")   # eleven/* x3
    check("ambiguous lists, picks none", v is None and len(cands) == 3)


def test_persistence() -> None:
    print("== persistence ==")
    old = speak.VOICE_FILE
    with tempfile.TemporaryDirectory() as d:
        speak.VOICE_FILE = Path(d) / "voice"
        try:
            check("nothing saved -> None", speak.restore_voice() is None)
            speak.save_voice(speak.find_voice("kitten/bruno"))
            speak.set_voice(speak.VOICES[0])
            check("restore applies", speak.restore_voice().ref == "kitten/bruno"
                  and speak.current_voice().ref == "kitten/bruno")
            speak.VOICE_FILE.write_text("garbage\n")
            speak.set_voice(speak.VOICES[0])
            check("garbage ignored", speak.restore_voice() is None
                  and speak.current_voice().ref == "eleven/brian")
            speak.save_voice(speak.find_voice("kitten/luna"))
            speak.reset_voice()
            check("reset deletes + defaults", not speak.VOICE_FILE.exists()
                  and speak.current_voice().ref == "eleven/brian")
        finally:
            speak.VOICE_FILE = old
            speak.set_voice(speak.VOICES[0])


def test_routing() -> None:
    print("== synth routing ==")
    calls: list[tuple] = []
    saved = (speak._eleven, speak._kitten, speak._eleven_key, speak._eleven_off)
    speak._eleven = lambda text: calls.append(("eleven", speak._voice.eleven_id)) or "E"
    speak._kitten = lambda text, voice=speak.DEFAULT_VOICE: calls.append(("kitten", voice)) or "K"
    speak._eleven_key = lambda: "key"
    speak._eleven_off = None
    try:
        speak.set_voice(speak.find_voice("eleven/adam"))
        check("eleven pick uses its id", speak._synth("hi") == "E"
              and calls[-1] == ("eleven", "pNInz6obpgDQGcFmaJgB"))
        calls.clear()
        speak.set_voice(speak.find_voice("kitten/bruno"))
        check("kitten pick never calls eleven", speak._synth("hi") == "K"
              and calls == [("kitten", "Bruno")])
        speak.set_voice(speak.find_voice("eleven/rachel"))
        speak._eleven = lambda text: (_ for _ in ()).throw(RuntimeError("down"))
        calls.clear()
        check("eleven failure falls back to default kitten", speak._synth("hi") == "K"
              and calls == [("kitten", speak.DEFAULT_VOICE)])
        speak._eleven_key = lambda: ""
        check("backend() names kitten when no key", "KittenTTS" in speak.backend())
    finally:
        speak._eleven, speak._kitten, speak._eleven_key, speak._eleven_off = saved
        speak.set_voice(speak.VOICES[0])


if __name__ == "__main__":
    test_resolve()
    test_persistence()
    test_routing()
    print("\n[smoke] all voice checks passed")
