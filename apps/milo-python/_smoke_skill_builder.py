"""Offline smoke for the skill builder (#4): test before save, patch_skill,
.history, stats, the learn offer and when: ordering.

Run by _smoke_skills.py (inside its temp-dir redirects), or on its own:
it then redirects docs.DOCS_DIR, the allowlist, audit log, run logs, skill
stats and the task list to temp dirs and asserts the real ones are untouched.
Runs real script subprocesses; no network, no LLM, no audio.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import docs
import loop
import skills
import tools


def check(label: str, cond: object, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _okayed_write(name: str, desc: str, body: str, scripts: dict, test: dict, **kw):
    """write_skill with his friend's yes to the test, the way loop gets it."""
    args = {"name": name, "description": desc, "body": body, "scripts": scripts, "test": test}
    p = skills.test_pending("write_skill", args)
    if p is not None:
        skills.okay_test(p, always=kw.pop("always", False))
    return skills.write(name, desc, body, scripts, test=test, **kw), p


ADD = "import sys\nprint(int(sys.argv[1]) + int(sys.argv[2]))\n"
BROKEN = "import sys\na = int(sys.argv[1])\nprint(a + undefined_name)\n"


def test_test_before_save() -> None:
    print("== test before it counts ==")
    skills.reset_fix_tries()
    test = {"script": "add", "args": ["2", "3"], "expect": "5"}
    args = {"name": "adder", "description": "adds two numbers", "body": "run add.py",
            "scripts": {"add.py": ADD}, "test": test}
    p = skills.test_pending("write_skill", args)
    check("a new script's test needs an okay", p is not None and p.script == "add.py", p)
    check("the okay is for the exact bytes it will run", p.digest == _sha(ADD.encode()), p)
    skills.okay_test(p)
    r = skills.write("adder", "adds two numbers", "run add.py", {"add.py": ADD}, test=test)
    check("a skill whose test passes is saved as working", r.passed is True and "passed" in r.test, r)
    sk = skills.find("adder")
    check("working: not a draft", not sk.draft and "(draft)" not in skills.prompt_block())
    check("a test okay isn't an okay to run", skills.pending_approval("adder", "add") is not None)
    check("the test is saved", skills.stats()["adder"]["test"] ==
          {"script": "add", "args": ["2", "3"], "expect": "5"}, skills.stats().get("adder"))

    # A failing test: draft, and the error line comes back.
    leaky = "import pathlib, sys\npathlib.Path('junk.txt').write_text('x')\n" + BROKEN.split("\n", 1)[1]
    r, _ = _okayed_write("adder", "adds two numbers", "run add.py", {"add.py": leaky}, test)
    check("one whose test fails is a draft", r.passed is False and skills.find("adder").draft, r)
    check("the result carries the error line",
          "line 4 of add.py: print(a + undefined_name)" in r.test, r.test)
    check("and the last lines of output", "NameError" in r.test, r.test)
    check("and which try it was", "try 1 of 3" in r.test, r.test)
    check("draft is marked in the skill list", "- adder: adds two numbers (has a script) (draft)"
          in skills.prompt_block(), skills.prompt_block())
    check("the test ran in a scratch copy, not the real skill",
          not (docs.DOCS_DIR / "Skills/adder/junk.txt").exists())
    check("read_skill says it's a draft", "draft" in skills.read("adder").splitlines()[0])

    # Fixed with a patch: the saved test runs again.
    fix = {"name": "adder", "file": "add.py", "find": "a + undefined_name", "replace": "a + int(sys.argv[2])"}
    p = skills.test_pending("patch_skill", fix)
    check("a patched script's saved test needs an okay", p is not None and p.script == "add.py")
    skills.okay_test(p)
    r = skills.patch("adder", "add.py", fix["find"], fix["replace"])
    check("patch re-runs the saved test; pass clears the draft", r.passed is True
          and not skills.find("adder").draft, r)
    r = skills.patch("adder", "SKILL.md", "run add.py", "run add.py with two numbers")
    check("a SKILL.md patch doesn't re-test", r.passed is None and r.test == "", r)


def test_test_okay_rules() -> None:
    print("== the test's okay ==")
    skills.reset_fix_tries()
    test = {"script": "hi", "expect": "hi"}
    r = skills.write("greeter", "says hi", "run hi", {"hi": "print('hi')"}, test=test)
    check("no okay at all: not run, saved as a draft", r.passed is False and "okay" in r.test
          and skills.find("greeter").draft, r)

    args = {"name": "greeter", "description": "says hi", "body": "run hi",
            "scripts": {"hi": "print('hi there')"}, "test": test}
    p = skills.test_pending("write_skill", args)
    skills.refuse_test(p, "denied")
    r = skills.write("greeter", "says hi", "run hi", {"hi": "print('hi there')"}, test=test)
    check("friend said no: not run, a draft, and it says so",
          r.passed is False and "said no" in r.test, r.test)
    audit = skills.AUDIT_LOG.read_text(encoding="utf-8").splitlines()
    check("the refusal is audited", any("\tEXEC\tgreeter\thi.py\tdenied\t" in ln for ln in audit))

    p = skills.test_pending("write_skill", args)
    skills.okay_test(p)
    r = skills.write("greeter", "says hi", "run hi", {"hi": "print('something else')"}, test=test)
    check("an okay is for those bytes only", r.passed is False and "okayed" in r.test, r.test)

    args["scripts"] = {"hi": "print('hi')"}
    p = skills.test_pending("write_skill", args)
    skills.okay_test(p, always=True)
    r = skills.write("greeter", "says hi", "run hi", {"hi": "print('hi')"}, test=test)
    key = "Skills/greeter/scripts/hi.py"
    check("always at the test: allowed afterwards, as that code", r.passed and skills.is_allowed(key)
          and json.loads(skills.ALLOWLIST_FILE.read_text())[key] == _sha(b"print('hi')"))
    check("an allowed, unchanged script tests without asking",
          skills.test_pending("patch_skill", {"name": "greeter", "find": "run hi", "replace": "run hi.py",
                                              "test": test}) is None)
    check("an always-allowed script still loses it when patched",
          skills.test_pending("patch_skill", {"name": "greeter", "file": "hi", "find": "'hi'",
                                              "replace": "'hey hi'"}) is not None)
    skills.patch("greeter", "hi", "'hi'", "'hey hi'")
    check("patched script needs a new okay", not skills.is_allowed(key))
    lines = [ln.split("\t") for ln in skills.AUDIT_LOG.read_text(encoding="utf-8").splitlines()]
    check("a patch is audited", any(f[1:5] == ["PATCH", "greeter", "hi.py", "success"] for f in lines))
    check("audit lines still have 8 fields", all(len(f) == 8 for f in lines))

    try:
        skills.write("nothing", "d", "b", {"a": "print(1)"}, test={"script": "zzz"})
        check("a test of a missing script is refused before writing", False)
    except skills.SkillsError as e:
        check("a test of a missing script is refused before writing",
              "no such script" in str(e) and not (docs.DOCS_DIR / "Skills/nothing").exists(), str(e))

    old = skills.SKILL_TEST_MAX_S
    skills.SKILL_TEST_MAX_S = 1.0
    try:
        r, _ = _okayed_write("sleeper", "sleeps", "s", {"z": "import time\ntime.sleep(30)"},
                             {"script": "z"})
        check("a test past its limit is stopped and fails", r.passed is False and "limit" in r.test, r.test)
    finally:
        skills.SKILL_TEST_MAX_S = old


def test_fix_tries() -> None:
    print("== fix pass ==")
    skills.reset_fix_tries()
    test = {"script": "b", "expect": "ok"}
    outs = [_okayed_write("breaks", "always fails", "s", {"b": f"raise SystemExit({i + 1})"}, test)[0]
            for i in range(skills.SKILL_FIX_TRIES)]
    check("each failure counts a try", "try 1 of 3" in outs[0].test and "try 2 of 3" in outs[1].test,
          [o.test[-80:] for o in outs])
    check("the last try says stop and tell my friend", "stop trying" in outs[-1].test, outs[-1].test)
    args = {"name": "breaks", "description": "always fails", "body": "s",
            "scripts": {"b": "print('ok')"}, "test": test}
    check("out of tries: nothing to ask", skills.test_pending("write_skill", args) is None)
    r = skills.write("breaks", "always fails", "s", {"b": "print('ok')"}, test=test)
    check("out of tries: not run, still a draft", r.passed is False and "in a row" in r.test
          and skills.find("breaks").draft, r.test)
    skills.reset_fix_tries()   # his friend spoke
    r, p = _okayed_write("breaks", "always fails", "s", {"b": "print('ok')"}, test)
    check("his friend speaking gives new tries", p is not None and r.passed is True, r)
    check("stats aren't touched by tests", "fails" not in skills.stats()["breaks"],
          skills.stats()["breaks"])


def test_patch_and_history() -> None:
    print("== patch + history ==")
    skills.write("notes", "takes notes", "1. open\n2. write\n3. write again", {"n": "print('v0')\n"})
    sk_file = docs.DOCS_DIR / "Skills/notes/SKILL.md"
    sc_file = docs.DOCS_DIR / "Skills/notes/scripts/n.py"
    orig = (sk_file.read_bytes(), sc_file.read_bytes())
    for bad, why in ((("notes", "", "write", "jot"), "two matches"),
                     (("notes", "", "missing words", "x"), "no match"),
                     (("notes", "", "", "x"), "empty find"),
                     (("notes", "n", "'v0'", "'v0"), "syntax error"),
                     (("notes", "", "takes notes", ""), "breaking the description")):
        try:
            skills.patch(*bad)
            check(f"patch refuses {why}", False)
        except skills.SkillsError as e:
            check(f"patch refuses {why}", True, str(e))
    try:
        skills.patch("notes", "", "write", "jot")
    except skills.SkillsError as e:
        check("patch_skill with two matches is refused, saying how many", "2 times" in str(e), str(e))
    check("refused patches wrote nothing", (sk_file.read_bytes(), sc_file.read_bytes()) == orig)
    check("a refused patch keeps no version", not (sk_file.parent / ".history").exists())

    skills.patch("notes", "SKILL.md", "1. open", "1. open the doc")
    skills.patch("notes", "n.py", "'v0'", "'v1'")
    skills.patch("notes", None, "3. write again", "3. save")
    check("three patches made three versions",
          len(skills._history_files(sk_file.parent)) == 3, list((sk_file.parent / ".history").iterdir()))
    for i in range(3):
        skills.undo("notes")
    check("three patches then three undos restore the original bytes",
          (sk_file.read_bytes(), sc_file.read_bytes()) == orig)
    try:
        skills.undo("notes")
        check("a fourth undo has nowhere to go", False)
    except skills.SkillsError:
        check("a fourth undo has nowhere to go", True)

    _put = sk_file.parent / "SKILL.md"
    skills.write("notes", "takes notes", "Run {baseDir}/scripts/n.py")
    shown = skills.read("notes")
    check("read shows {baseDir} resolved", "Run Skills/notes/scripts/n.py" in shown, shown)
    skills.patch("notes", "", "Run Skills/notes/scripts/n.py", "Run Skills/notes/scripts/n.py now")
    check("patching what read showed keeps {baseDir}", "Run {baseDir}/scripts/n.py now"
          in _put.read_text(encoding="utf-8"))

    old = skills.SKILL_HISTORY
    skills.SKILL_HISTORY = 3
    try:
        for i in range(5):
            skills.patch("notes", "", "now" if i == 0 else f"now{i}", f"now{i + 1}")
        nums = sorted(skills._history_files(sk_file.parent))
        check("only the last SKILL_HISTORY versions are kept", len(nums) == 3 and nums[-1] > 3, nums)
        check("named .history/NNN-<file>", all(re.match(r"^\d{3}-(SKILL\.md|n\.py)$", p.name)
                                               for p in (sk_file.parent / ".history").iterdir()))
    finally:
        skills.SKILL_HISTORY = old

    # An old .prev from before #4 becomes version 1, so the undo it gave isn't lost.
    d = docs.DOCS_DIR / "Skills/legacy"
    (d / "scripts").mkdir(parents=True)
    (d / "SKILL.md").write_text("---\ndescription: new\n---\nnew steps", encoding="utf-8")
    (d / "SKILL.md.prev").write_text("---\ndescription: old\n---\nold steps", encoding="utf-8")
    (d / "scripts/x.py").write_text("print('new')", encoding="utf-8")
    (d / "scripts/x.py.prev").write_text("print('old')", encoding="utf-8")
    check("a .prev counts as history", skills.find("legacy").has_prev)
    skills.write("legacy", "newer", "newest steps")
    check(".prev moved into .history as version 1",
          sorted(p.name for p in (d / ".history").iterdir())
          == ["001-SKILL.md", "001-x.py", "002-SKILL.md"], list((d / ".history").iterdir()))
    skills.undo("legacy")
    skills.undo("legacy")
    check("and undo reaches it", "old steps" in (d / "SKILL.md").read_text(encoding="utf-8")
          and (d / "scripts/x.py").read_text() == "print('old')")


def test_stats() -> None:
    print("== stats ==")
    skills.write("flaky", "fails a lot", "s", {"f": "import sys\nsys.exit(int(sys.argv[1]))"})
    skills.approve("Skills/flaky/scripts/f.py", always=True)
    skills.read("flaky")
    skills.read("flaky")
    st = skills.stats()["flaky"]
    check("uses counted by read_skill, with last used", st["uses"] == 2 and st["last_used"], st)
    for _ in range(skills.SKILL_FAIL_FLAG - 1):
        skills.run_script("flaky", "f", ["1"])
    check("two fails: not flagged yet", not skills.find("flaky").needs_repair)
    skills.run_script("flaky", "f", ["1"])
    st = skills.stats()["flaky"]
    check("three failed runs flag the skill", skills.find("flaky").needs_repair
          and st["fails"] == 3 and st["fail_streak"] == 3, st)
    check("(needs repair) in the list", "- flaky: fails a lot (has a script) (needs repair)"
          in skills.prompt_block(), skills.prompt_block())
    skills.run_script("flaky", "f", ["0"])
    st = skills.stats()["flaky"]
    check("a pass ends the streak", not skills.find("flaky").needs_repair
          and st["passes"] == 1 and st["fail_streak"] == 0, st)
    check("stats are one small JSON file", json.loads(skills.STATS_FILE.read_text())["flaky"] == st)
    skills.STATS_FILE.write_text("{broken", encoding="utf-8")
    check("unreadable stats don't break the list", skills.find("flaky").name == "flaky")
    skills.STATS_FILE.unlink()


def test_when_ordering() -> None:
    print("== when: ordering ==")
    skills.write("aaa-coins", "flips a coin", "s", when=["flip a coin", "heads or tails"])
    skills.write("zzz-weather", "says the weather", "s",
                 when=["what's the weather", "will it rain tomorrow"])
    meta, _ = skills.parse((docs.DOCS_DIR / "Skills/zzz-weather/SKILL.md").read_text(encoding="utf-8"))
    check("when: written to the frontmatter", meta.get("when") == "what's the weather; will it rain tomorrow",
          meta)
    skills.write("zzz-weather", "says the weather", "new steps")
    check("a rewrite without when keeps it", skills.find("zzz-weather").when
          == ("what's the weather", "will it rain tomorrow"))
    full = skills.prompt_block(message="will it rain tomorrow?")
    check("under the limit the order stays put", full.index("aaa-coins") < full.index("zzz-weather"))
    old = skills.MAX_PROMPT_CHARS
    try:
        names = [s.name + s.flags for s in skills.scan()]
        skills.MAX_PROMPT_CHARS = len(skills.PROMPT_HEADER) + 1 + len(", ".join(names[:2])) + 40
        plain = skills.prompt_block()
        check("over the limit, the last by name is cut without a message", "zzz-weather" not in plain, plain)
        ranked = skills.prompt_block(message="Will it rain tomorrow?")
        check("over the limit, the most relevant goes first", ranked.split("\n")[1].startswith("zzz-weather"),
              ranked)
        loop._history.append({"role": "user", "content": "is it going to rain tomorrow"})
        try:
            check("the system prompt orders by the friend's last words",
                  "zzz-weather" in loop._system_message())
        finally:
            loop._history.pop()
    finally:
        skills.MAX_PROMPT_CHARS = old


def test_learn_offer() -> None:
    print("== learn offer ==")
    # Since #1 (PR #34) a close needs a result, and since #11 (PR #39) a task with
    # VERIFY_MIN_STEPS or more done steps is held once for a look before it closes.
    # The offer comes with the close that really closes it.
    real_remember = tools._remember_task
    tools._remember_task = lambda *a, **k: None

    def close_set() -> str:
        out = tools.dispatch("set_task", {"task": "", "result": "done"})
        if "Before I call" in out:
            out = tools.dispatch("set_task", {"task": "", "result": "done, and I looked"})
        return out

    def close_list(n: int) -> str:
        out = tools.dispatch("clear_tasks", {"numbers": [n], "result": "done"})
        if "Before I call" in out:
            out = tools.dispatch("clear_tasks", {"numbers": [n], "result": "done, and I looked"})
        return out

    try:
        tools.dispatch("set_task", {"task": "sort the receipts"})
        for i in range(tools.LEARN_MIN_STEPS):
            tools.dispatch("note_progress", {"step": f"step {i + 1}"})
        out = close_set()
        check("a long task that closes with no skill offers to learn one",
              "whether to save it as a skill" in out and "step 6" in out, out)
        check("it says to write only on a yes", "only if they say yes" in out, out)
        tools.dispatch("set_task", {"task": "sort the receipts"})
        for i in range(tools.LEARN_MIN_STEPS):
            tools.dispatch("note_progress", {"step": f"again {i + 1}"})
        check("asked once per task", "save it as a skill" not in close_set())

        tools.dispatch("set_task", {"task": "short job"})
        for i in range(tools.LEARN_MIN_STEPS - 1):
            tools.dispatch("note_progress", {"step": f"s{i}"})
        check("fewer steps: no offer", "skill" not in close_set())

        tools.dispatch("set_task", {"task": "morning stuff"})
        tools.dispatch("read_skill", {"name": "adder"})
        for i in range(tools.LEARN_MIN_STEPS):
            tools.dispatch("note_progress", {"step": f"m{i}"})
        check("a skill read for it: no offer", "skill" not in close_set())

        tools.dispatch("add_task", {"tasks": ["clean the inbox"]})
        for i in range(tools.LEARN_MIN_STEPS):
            tools.dispatch("note_progress", {"step": f"inbox {i}"})
        out = close_list(1)
        check("a list task closed with clear_tasks offers too", "save it as a skill" in out, out)
        tools.dispatch("add_task", {"tasks": ["file the mail"]})
        tools.dispatch("read_skill", {"name": "adder"})
        check("a list task remembers a skill was read",
              tools.skill_used_for(tools._load_tasks()[0]["id"]))
        for i in range(tools.LEARN_MIN_STEPS):
            tools.dispatch("note_progress", {"step": f"mail {i}"})
        check("so it doesn't offer", "skill" not in close_list(1))
    finally:
        tools._remember_task = real_remember


def test_tools_and_loop() -> None:
    print("== tools + loop wiring ==")
    skills.reset_fix_tries()
    real = loop._ask_consent, loop.speak_streaming
    asked: list[str] = []

    def answer(a):
        def _ask(p, verb="run"):
            asked.append(f"{verb} {p.script}")
            return a
        return _ask
    loop.speak_streaming = lambda it: list(it)
    try:
        args = {"name": "tooled", "description": "via the tools", "body": "run t",
                "scripts": {"t": "print('tool ok')"}, "test": {"script": "t", "expect": "tool ok"}}
        loop._ask_consent = answer("always")
        check("loop asks to test, and a yes isn't a refusal",
              loop._confirm_test("write_skill", json.dumps(args)) is False and asked == ["test t.py"], asked)
        out = tools.dispatch("write_skill", args)
        check("write_skill via dispatch tests it", "The test passed" in out, out)
        check("always at the test persists for runs", tools.dispatch(
            "run_script", {"skill": "tooled", "script": "t"}) == "tool ok")
        loop._ask_consent = answer("no")
        patch = {"name": "tooled", "file": "t.py", "find": "tool ok", "replace": "tool ok!"}
        check("a refused test counts as failed", loop._confirm_test("patch_skill", json.dumps(patch)) is True)
        out = tools.dispatch("patch_skill", patch)
        check("patch_skill via dispatch: changed, untested, a draft",
              out.startswith("Changed t.py in tooled") and "said no" in out
              and skills.find("tooled").draft, out)
        asked.clear()
        check("no test due: nothing asked", loop._confirm_test(
            "patch_skill", json.dumps({"name": "tooled", "find": "run t", "replace": "run t.py"})) is False
              and asked == [])
        check("bad json isn't asked about", loop._confirm_test("write_skill", "{oops") is False)
        check("two matches via dispatch is a sentence",
              tools.dispatch("patch_skill", {"name": "notes", "find": "o", "replace": "0"})
              .startswith("I couldn't do that"))
        out = tools.dispatch("undo_skill", {"name": "tooled"})
        check("undo_skill via dispatch says how far back it can go",
              out.startswith("Went back one version") and "oldest" in out, out)
        check("patch_skill is wired", "patch_skill" in tools._HANDLERS and "patch_skill"
              in loop.TOOL_LABEL_TEXTS and any(t["function"]["name"] == "patch_skill"
                                               for t in tools.TOOLS_SCHEMA))
    finally:
        loop._ask_consent, loop.speak_streaming = real


def run() -> None:
    test_test_before_save()
    test_test_okay_rules()
    test_fix_tries()
    test_patch_and_history()
    test_stats()
    test_when_ordering()
    test_learn_offer()
    test_tools_and_loop()


if __name__ == "__main__":
    real = (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
            skills.STATS_FILE, tools.tasks.DB_PATH)
    real_skills = docs.DOCS_DIR.expanduser() / skills.SKILLS_REL
    snap = lambda p: sorted((str(f), f.stat().st_mtime_ns) for f in p.rglob("*")) if p.exists() else []
    before = snap(real_skills)
    real_data = [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]]
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as data:
        docs.DOCS_DIR = Path(d)
        skills.ALLOWLIST_FILE = Path(data) / "script_allowlist.json"
        skills.AUDIT_LOG = Path(data) / "script_audit.log"
        skills.RUNS_DIR = Path(data) / "script_runs"
        skills.STATS_FILE = Path(data) / "skill_stats.json"
        tools.tasks.DB_PATH = Path(data) / "tasks.db"
        try:
            run()
        finally:
            (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
             skills.STATS_FILE, tools.tasks.DB_PATH) = real
    check("real desktop Skills folder untouched", snap(real_skills) == before)
    check("real allowlist, audit log, run logs, skill stats and tasks untouched",
          [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]] == real_data)
    print("\n[smoke] all skill builder checks passed")
