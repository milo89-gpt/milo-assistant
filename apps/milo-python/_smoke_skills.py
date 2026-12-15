"""Offline smoke for skills.py and the skill tools.

Redirects docs.DOCS_DIR to a temp dir and asserts the real desktop's Skills
folder is untouched. Runs real subprocesses for run_script (the venv python),
but no network, no LLM, no audio.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import counters
import docs
import loop
import skills
import tools
import _smoke_skill_builder as test_builder

REAL_SKILLS = docs.DOCS_DIR.expanduser() / skills.SKILLS_REL


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


def _snapshot(p: Path) -> list[tuple[str, int]]:
    if not p.exists():
        return []
    return sorted((str(f.relative_to(p)), f.stat().st_mtime_ns) for f in p.rglob("*"))


def _put(rel: str, text: str) -> None:
    f = docs.DOCS_DIR / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")


def test_parse() -> None:
    print("== parse ==")
    meta, body = skills.parse('---\nname: x\ndescription: "Does a thing"\nmetadata:\n  a: 1\n---\n\n# Steps\n1. go')
    check("frontmatter keys", meta == {"name": "x", "description": "Does a thing", "metadata": ""}, meta)
    check("body after fence", body == "# Steps\n1. go", body)
    check("no frontmatter -> all body", skills.parse("just text") == ({}, "just text"))
    check("unclosed fence -> all body", skills.parse("---\nname: x\nbody")[0] == {})
    m2, _ = skills.parse(skills.render("n", 'say "hi"\nnow', "steps"))
    check("render round-trips", m2.get("description") == "say 'hi' now", m2)


def test_scan_and_prompt() -> None:
    print("== scan + prompt ==")
    check("no folder -> no skills", skills.scan() == [] and skills.prompt_block() == "")
    _put("Skills/zeta/SKILL.md", "---\ndescription: last one\n---\nsteps")
    _put("Skills/alpha/SKILL.md", "---\nname: ignored\ndescription: first one\n---\nsteps")
    _put("Skills/alpha/scripts/a.py", "print('a')")
    _put("Skills/nodesc/SKILL.md", "---\nname: nodesc\n---\nsteps")
    _put("Skills/empty-folder/readme.txt", "not a skill")
    found = skills.scan()
    check("sorted, folder name wins, no-desc + non-skill skipped",
          [s.name for s in found] == ["alpha", "zeta"], [s.name for s in found])
    check("scripts detected", found[0].scripts == ("a.py",))
    block = skills.prompt_block()
    check("block lists both", "- alpha: first one (has a script)" in block
          and "- zeta: last one" in block, block)
    check("block names read_skill", "read_skill" in block)

    old = skills.MAX_PROMPT_CHARS
    try:
        skills.MAX_PROMPT_CHARS = len(skills.PROMPT_HEADER) + 40
        small = skills.prompt_block()
        check("overflow drops descriptions first", "alpha" in small and "first one" not in small, small)
        skills.MAX_PROMPT_CHARS = len(skills.PROMPT_HEADER) + 35
        tiny = skills.prompt_block()
        check("then drops names, says how many", "more, too many" in tiny, tiny)
    finally:
        skills.MAX_PROMPT_CHARS = old
    check("system message carries the block", block in loop._system_message())


def test_read() -> None:
    print("== read ==")
    _put("Skills/wc/SKILL.md", "---\ndescription: count\n---\nRun {baseDir}/scripts/count.py")
    _put("Skills/wc/scripts/count.py", "print(1)")
    text = skills.read("wc")
    check("{baseDir} resolved", "Run Skills/wc/scripts/count.py" in text, text)
    check("scripts listed", "count.py" in text.splitlines()[-1], text)
    check("case-insensitive name", skills.find("WC").name == "wc")
    check("partial name", skills.find("alp").name == "alpha")
    try:
        skills.read("nope")
        check("missing skill raises", False)
    except skills.SkillsError as e:
        check("missing skill lists what I have", "alpha" in str(e), str(e))


def test_write_undo() -> None:
    print("== write + undo ==")
    r = skills.write("Coin Flip", "Flip a coin", "1. run flip.py", {"flip": "import random\nprint(random.choice(['heads','tails']))"})
    check("name cleaned, created", r.name == "coin-flip" and r.created and r.scripts == ("flip.py",), r)
    f = docs.DOCS_DIR / "Skills/coin-flip/SKILL.md"
    meta, body = skills.parse(f.read_text(encoding="utf-8"))
    check("frontmatter synthesized", meta == {"name": "coin-flip", "description": "Flip a coin"}, meta)

    r2 = skills.write("coin-flip", "Flip a coin, v2", "---\nname: x\ndescription: y\n---\n2. new steps",
                      {"flip.py": "print('heads')"})
    check("replace backs up both", set(r2.backed_up) == {"SKILL.md", "scripts/flip.py"}, r2)
    check("model's own frontmatter dropped", "name: x" not in f.read_text(encoding="utf-8"))
    check("has_prev flagged", skills.find("coin-flip").has_prev)

    swapped = skills.undo("coin-flip")
    check("undo restores v1", "1. run flip.py" in f.read_text(encoding="utf-8")
          and "random" in (f.parent / "scripts/flip.py").read_text(), swapped)
    # #4: undo steps back one version at a time (it used to swap, so a second
    # undo redid). The create had nothing before it, so there's nowhere to go.
    try:
        skills.undo("coin-flip")
        check("second undo: no earlier version left", False)
    except skills.SkillsError as e:
        check("second undo: no earlier version left", "no earlier version" in str(e), str(e))

    for bad, why in ((("../x", "d", "b"), "traversal"), (("Trash", "d", "b"), "trash"),
                     (("ok", "", "b"), "no description"), (("ok", "d", ""), "no body"),
                     (("ok", "d", "b", {"s.py": "def ("}), "syntax error")):
        try:
            skills.write(*bad)
            check(f"refuses {why}", False)
        except skills.SkillsError as e:
            check(f"refuses {why}", True, str(e))
    check("syntax error wrote nothing", not (docs.DOCS_DIR / "Skills/ok").exists())
    try:
        skills.undo("alpha")
        check("undo with no .prev refuses", False)
    except skills.SkillsError:
        check("undo with no .prev refuses", True)


def test_result_comes_back() -> None:
    print("== run_script returns the result ==")
    skills.write("echo", "prints a word", "steps", {"greet": "print('hello')"})
    skills.approve("Skills/echo/scripts/greet.py")
    out = skills.run_script("echo", "greet")
    check("run_script result contains the script's stdout", "hello" in out, out)


def test_approval() -> None:
    print("== approval + audit ==")
    skills.write("gate", "gate probe", "steps", {"hi": "print('hi')"})
    key = "Skills/gate/scripts/hi.py"
    check("new script needs an okay", skills.pending_approval("gate", "hi") == (key, "gate", "hi.py"))
    try:
        skills.run_script("gate", "hi")
        check("unapproved run refuses", False)
    except skills.SkillsError as e:
        check("unapproved run refuses", "okay" in str(e), str(e))
    check("missing script: nothing to ask", skills.pending_approval("gate", "nope") is None)

    skills.approve(key)
    check("one-time yes: no second ask", skills.pending_approval("gate", "hi.py") is None)
    check("one-time yes runs", skills.run_script("gate", "hi") == "hi")
    check("one-time yes is used up", skills.pending_approval("gate", "hi") is not None)

    skills.approve(key, always=True)
    digest = hashlib.sha256((docs.DOCS_DIR / key).read_bytes()).hexdigest()
    check("always persisted as the script's hash",
          json.loads(skills.ALLOWLIST_FILE.read_text())[key] == digest)
    skills.run_script("gate", "hi")
    check("always keeps working", skills.run_script("gate", "hi") == "hi")

    skills.write("gate", "gate probe", "steps", {"hi.py": "print('changed')"})
    check("rewrite drops the always", key not in json.loads(skills.ALLOWLIST_FILE.read_text()))
    check("rewrite asks again", skills.pending_approval("gate", "hi") is not None)
    skills.approve(key, always=True)
    skills.undo("gate")
    check("undo drops the always too", not skills.is_allowed(key))

    skills.ALLOWLIST_FILE.write_text("{not json", encoding="utf-8")
    check("corrupt allowlist fails closed", skills.pending_approval("gate", "hi") is not None)
    skills.ALLOWLIST_FILE.unlink()

    lines = [ln.split("\t") for ln in skills.AUDIT_LOG.read_text(encoding="utf-8").splitlines()]
    check("audit lines have 8 fields (job id last)", lines and all(len(f) == 8 for f in lines), lines[:2])
    check("CREATE logged", any(f[1:5] == ["CREATE", "gate", "hi.py", "success"] for f in lines))
    check("denied EXEC logged", any(f[1] == "EXEC" and f[4] == "denied" for f in lines))
    ok = [f for f in lines if f[1] == "EXEC" and f[4] == "success"]
    check("success EXEC has exit code and pid", ok and ok[0][5] == "0" and ok[0][6].isdigit(), ok[:1])
    check("success EXEC has the job id", re.fullmatch(r"j\d+", ok[0][7]), ok[:1])
    check("CREATE has no job id", all(f[7] == "-" for f in lines if f[1] == "CREATE"))


def test_hash_approval() -> None:
    print("== approval follows the code ==")
    skills.write("edit", "edit probe", "steps", {"e": "print('v1')"})
    key = "Skills/edit/scripts/e.py"
    f = docs.DOCS_DIR / key
    skills.approve(key, always=True)
    check("approved script is allowed", skills.is_allowed(key))
    f.write_bytes(b"print('edited by hand')\n")      # Notepad, not write_skill
    check("editing an approved script's bytes makes is_allowed false", not skills.is_allowed(key))
    check("hand edit asks again", skills.pending_approval("edit", "e") is not None)
    skills.approve(key)
    f.write_bytes(b"print('edited after the yes')\n")
    try:
        skills.run_script("edit", "e")
        check("edit between yes and run refuses", False)
    except skills.SkillsError as e:
        check("edit between yes and run refuses", "changed" in str(e), str(e))
    skills.ALLOWLIST_FILE.write_text(json.dumps({key: True}), encoding="utf-8")
    check("old bare-true entry counts as unapproved", not skills.is_allowed(key)
          and skills.pending_approval("edit", "e") is not None)
    skills.approve(key, always=True)
    check("re-okayed entry is a hash", json.loads(skills.ALLOWLIST_FILE.read_text())[key]
          == hashlib.sha256(f.read_bytes()).hexdigest())
    check("re-okayed runs", skills.run_script("edit", "e") == "edited after the yes")
    skills.ALLOWLIST_FILE.unlink()


def test_interpreters() -> None:
    print("== interpreter map ==")
    r = skills.write("multi", "runtimes", "steps", {
        "a.sh": "echo hi\r\nexit 0\r\n", "b.js": "console.log('hi')", "c": "print('c')"})
    check("suffixes kept, bare name is Python", set(r.scripts) == {"a.sh", "b.js", "c.py"}, r.scripts)
    check("scan lists every runtime", skills.find("multi").scripts == ("a.sh", "b.js", "c.py"))
    check("sh written with LF only", b"\r" not in (docs.DOCS_DIR / "Skills/multi/scripts/a.sh").read_bytes())
    check("bad js isn't syntax-checked", skills.write("multi", "runtimes", "steps", {"b.js": "{{{"}).scripts == ("b.js",))
    for bad in ("notes.txt", "x.ps1"):
        try:
            skills.write("multi", "runtimes", "steps", {bad: "x"})
            check(f"refuses {bad}", False)
        except skills.SkillsError as e:
            check(f"refuses {bad}", ".py" in str(e), str(e))
    check("stem finds the suffix", skills.pending_approval("multi", "a").script == "a.sh")
    real = skills.INTERPRETERS[".sh"]
    skills.INTERPRETERS[".sh"] = ("Bash", (("no-such-bash-here",),))
    try:
        skills.approve("Skills/multi/scripts/a.sh")
        skills.run_script("multi", "a.sh")
        check("missing interpreter reported", False)
    except skills.SkillsError as e:
        check("missing interpreter reported", str(e) == "Bash not found - cannot run a.sh", str(e))
    finally:
        skills.INTERPRETERS[".sh"] = real
    try:
        skills._interpreter("a.sh", skills._script_env())
    except skills.SkillsError:
        print("  --  no bash on this machine; skipping the real .sh run")
    else:
        skills.write("multi", "runtimes", "steps",
                     {"a.sh": 'echo "hi $1"\nls >/dev/null && echo coreutils-ok\n'})
        skills.approve("Skills/multi/scripts/a.sh")
        out = skills.run_script("multi", "a", ["there"])
        check("real bash run (with coreutils)", out == "hi there\ncoreutils-ok", out)
    try:
        skills._interpreter("b.js", skills._script_env())
    except skills.SkillsError:
        print("  --  no node on this machine; skipping the real .js run")
    else:
        skills.write("multi", "runtimes", "steps",
                     {"b.js": "console.log('hi ' + process.argv[2], 'GROQ_API_KEY' in process.env)"})
        skills.approve("Skills/multi/scripts/b.js")
        out = skills.run_script("multi", "b", ["there"])
        check("real node run, no api keys", out == "hi there false", out)


def test_consent() -> None:
    print("== consent words ==")
    for text, want in (("Yes.", "yes"), ("yeah go ahead", "yes"), ("Milo, sure", "yes"),
                       ("y", "yes"), ("No.", "no"), ("no, don't run it", "no"),
                       ("I don't know", "no"), ("n", "no"), ("always", "always"),
                       ("yes, always", "always"), ("a", "always"), ("every time", "always"),
                       ("not always", "no"), ("what?", None), ("", None), (None, None)):
        check(f"{text!r} -> {want}", loop._parse_consent(text) == want, loop._parse_consent(text))
    check("allowed script isn't asked about", loop._confirm_script('{"skill": "hello", "script": "hi"}') is None)
    check("bad json isn't asked about", loop._confirm_script("{oops") is None)


def test_run_script() -> None:
    print("== run_script ==")
    os.environ["GROQ_API_KEY"] = os.environ.get("GROQ_API_KEY") or "smoke-secret"
    skills.write("probe", "test probe", "steps", {
        "env.py": "import os, sys\nprint('key' if 'GROQ_API_KEY' in os.environ else 'clean', sys.argv[1:])\n"
                  "print(os.environ.get('MILO_DOCS_DIR'))",
        "boom.py": "raise SystemExit('bad thing')",
        "loud.py": "print('x' * 10000)",
        "slow.py": "import time\ntime.sleep(60)",
    })
    for n in ("env", "boom", "loud", "slow"):
        skills.approve(f"Skills/probe/scripts/{n}.py", always=True)
    runs = counters.get(counters.SKILL_RUNS)
    out = skills.run_script("probe", "env", ["a b", "c"])
    check("api keys don't reach scripts", out.startswith("clean"), out)
    check("argv passed as a list", "['a b', 'c']" in out, out)
    check("MILO_DOCS_DIR points at the redirect", str(docs.DOCS_DIR) in out, out)
    check("runs counted", counters.get(counters.SKILL_RUNS) == runs + 1)
    out = skills.run_script("probe", "boom.py")
    check("nonzero exit reported", "exit code 1" in out and "bad thing" in out, out)
    check("output capped", len(skills.run_script("probe", "loud")) < skills.MAX_SCRIPT_OUTPUT + 40)
    out = skills.run_script("probe", "loud")
    jid = re.search(r"full log (j\d+)\.log", out)
    check("cut result names the full log", jid, out[1400:1700])
    log = skills.RUNS_DIR / f"{jid.group(1)}.log"
    check("full output on disk", log.read_text(encoding="utf-8").count("x") == 10000)
    check("head and tail both kept", out.startswith("x" * 100) and out.endswith("x" * 100))
    old = skills.SCRIPT_MAX_S
    skills.SCRIPT_MAX_S = 2
    try:
        out = skills.run_script("probe", "slow")
    finally:
        skills.SCRIPT_MAX_S = old
    check("timeout stops it", "stopped it" in out, out)
    check("a script past SCRIPT_MAX_S is killed and the result says so", "limit" in out, out)
    try:
        skills.run_script("probe", "missing")
        check("missing script refuses", False)
    except skills.SkillsError as e:
        check("missing script lists what it has", "env.py" in str(e), str(e))


def _job_id(out: str) -> str:
    m = re.search(r"as job (j\d+)", out)
    check("long run returns a job id", m, out)
    return m.group(1)


def test_jobs() -> None:
    print("== jobs ==")
    child = ("import pathlib, time\np = pathlib.Path('beat')\n"
             "while True:\n    p.write_text(str(time.time()))\n    time.sleep(0.05)\n")
    skills.write("jobs", "job probe", "steps", {
        "tree.py": "import subprocess, sys, time\n"
                   f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                   "print('started', flush=True)\ntime.sleep(60)\n",
        "late.py": "import time\nprint('early', flush=True)\ntime.sleep(1.5)\nprint('late')\n",
        "slow.py": "import time\ntime.sleep(60)\n",
    })
    for n in ("tree", "late", "slow"):
        skills.approve(f"Skills/jobs/scripts/{n}.py", always=True)
    beat = docs.DOCS_DIR / "Skills/jobs/beat"
    old = skills.SCRIPT_WAIT_S, skills.SCRIPT_MAX_S
    skills.SCRIPT_WAIT_S = 1.0
    try:
        skills._next_job = 0
        (skills.RUNS_DIR / "j41.log").write_text("from an earlier run", encoding="utf-8")
        out = skills.run_script("jobs", "tree")
        jid = _job_id(out)
        check("ids go on from the logs on disk", jid == "j42", jid)
        check("output so far comes back", "started" in out, out)
        check("check_script shows it running", "still running" in skills.check_script(jid))
        check("job ids take a bare number", "still running" in skills.check_script(jid[1:]))
        for _ in range(40):
            if beat.exists():
                break
            time.sleep(0.05)
        check("its child is running", beat.exists())
        out = skills.stop_script(jid)
        check("stop_script ends it", out.startswith(f"Stopped job {jid}"), out)
        time.sleep(0.3)
        t1 = beat.read_text()
        time.sleep(0.5)
        check("stop_script ends its child processes too", beat.read_text() == t1)
        check("check_script after stop", "Stopped" in skills.check_script(jid))
        check("a second stop says it had ended", "already ended" in skills.stop_script(jid))
        check("a stopped job isn't told twice", skills.take_finished() == [])

        skills.SCRIPT_WAIT_S = 0.3
        jid = _job_id(skills.run_script("jobs", "late"))
        check("job finishes", skills.get_job(jid).done.wait(10))
        check("finished job raises the flag", skills.job_done.wait(2))
        notes = skills.take_finished()
        check("finished job delivered as one note", len(notes) == 1 and jid in notes[0], notes)
        check("note carries only the new output", "late" in notes[0] and "early" not in notes[0], notes)
        check("delivered once", skills.take_finished() == [])
        out = skills.check_script(jid)
        check("check_script after delivery has nothing new",
              "finished" in out and out.endswith("No output."), out)

        jid = _job_id(skills.run_script("jobs", "late"))
        skills.get_job(jid).done.wait(10)
        check("the wake is mailwatch's event", skills.job_done is loop.mailwatch.arrived
              and skills.job_done.is_set())
        real_capture = loop.capture_and_transcribe
        loop.capture_and_transcribe = lambda **kw: "hello"
        try:
            kind, notes, _ = loop.next_input(take_mail=True)
            check("next_input hands a finished job over as a turn", kind == "job" and jid in notes,
                  (kind, notes))
            check("not in the system prompt", jid not in loop._system_message())
            check("then the friend again", loop.next_input(take_mail=True) == ("voice", "hello", False))
        finally:
            loop.capture_and_transcribe = real_capture

        skills.SCRIPT_MAX_S = 1.0
        skills.job_done.clear()
        jid = _job_id(skills.run_script("jobs", "slow"))
        skills.get_job(jid).done.wait(10)
        notes = skills.take_finished()
        check("past SCRIPT_MAX_S in the background: killed and told",
              len(notes) == 1 and "limit" in notes[0], notes)
        check("quick runs never queue a note", skills.run_script("probe", "env").startswith("clean")
              and skills.take_finished() == [])
        try:
            skills.check_script("j999")
            check("unknown job refuses", False)
        except skills.SkillsError as e:
            check("unknown job lists the ones I have", jid in str(e), str(e))
    finally:
        skills.SCRIPT_WAIT_S, skills.SCRIPT_MAX_S = old
    lines = [ln.split("\t") for ln in skills.AUDIT_LOG.read_text(encoding="utf-8").splitlines()]
    results = {f[7]: f[4] for f in lines if f[1] == "EXEC" and f[7] != "-"}
    check("audit: stopped and timeout logged by job", "stopped" in results.values()
          and results.get(jid) == "timeout", results)


def test_tools_and_budget() -> None:
    print("== tools + budget ==")
    out = tools.dispatch("write_skill", {"name": "hello", "description": "say hi",
                                         "body": "1. say hi", "scripts": [{"name": "hi.py", "source": "print('hi')"}]})
    check("write_skill via dispatch (list-shaped scripts)", "Saved the new skill hello" in out, out)
    check("read_skill via dispatch", "say hi" in tools.dispatch("read_skill", {"name": "hello"}))
    check("unapproved run_script via dispatch is a sentence",
          "okay" in tools.dispatch("run_script", {"skill": "hello", "script": "hi.py"}))
    skills.approve("Skills/hello/scripts/hi.py", always=True)
    check("run_script via dispatch", tools.dispatch("run_script", {"skill": "hello", "script": "hi.py"}) == "hi")
    check("errors become a sentence", tools.dispatch("read_skill", {"name": "zzz"}).startswith("I couldn't do that"))
    check("check_script via dispatch is a sentence",
          tools.dispatch("check_script", {"job": "j999"}).startswith("I couldn't do that"))
    check("stop_script via dispatch is a sentence",
          tools.dispatch("stop_script", {"job": "nope"}).startswith("I couldn't do that"))
    check("script status stays out of the system prompt",
          "still running" not in loop._system_message() and "Background" not in loop._system_message())
    check("read_skill-only is free", not loop._spends_budget(["read_skill"], 0))
    check("free reads are bounded", loop._spends_budget(["read_skill"], loop.FREE_SKILL_READS))
    check("mixed iteration spends", loop._spends_budget(["read_skill", "check_time"], 0))
    check("empty spends", loop._spends_budget([], 0))


if __name__ == "__main__":
    before = _snapshot(REAL_SKILLS)
    real = (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
            skills.STATS_FILE, tools.tasks.DB_PATH)
    real_data = [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]]
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as data:
        docs.DOCS_DIR = Path(d)
        skills.ALLOWLIST_FILE = Path(data) / "script_allowlist.json"
        skills.AUDIT_LOG = Path(data) / "script_audit.log"
        skills.RUNS_DIR = Path(data) / "script_runs"
        skills.STATS_FILE = Path(data) / "skill_stats.json"
        tools.tasks.DB_PATH = Path(data) / "tasks.db"
        try:
            test_parse()
            test_scan_and_prompt()
            test_read()
            test_write_undo()
            test_result_comes_back()
            test_approval()
            test_hash_approval()
            test_interpreters()
            test_run_script()
            test_jobs()
            test_tools_and_budget()
            test_consent()
            test_builder.run()
        finally:
            (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
             skills.STATS_FILE, tools.tasks.DB_PATH) = real
    check("real desktop Skills folder untouched", _snapshot(REAL_SKILLS) == before)
    check("real allowlist, audit log, run logs, skill stats and tasks untouched",
          [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]] == real_data)
    print("\n[smoke] all skills checks passed")
