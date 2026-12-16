"""Milo's skills: OpenClaw-style knowledge + scripts he writes for himself.

A skill is a folder on the desktop, ``Skills/<name>/``, holding a ``SKILL.md``
(a ``---`` frontmatter block with ``name`` and ``description``, then markdown
steps) and optionally ``scripts/*.py``. Only the name and description go into
the system prompt; the body is read on demand with the ``read_skill`` tool,
the way OpenClaw keeps a big catalog cheap. The folder is rescanned every turn,
so a skill Milo just wrote, or one edited in Notepad, is live on the next turn
with no reload step.

``write`` (a whole skill) and ``patch`` (one exact passage of SKILL.md or one
script) are ungated. Each keeps what it replaces as a numbered version in
``Skills/<name>/.history/`` (the last ``SKILL_HISTORY``), and ``undo`` steps back
one version at a time. Given a test (script, args, text the output must
contain), the change is tested once in a scratch copy of the skill, through
the job runner, with the same okay as a run: pass and it's working, fail and
it's a draft and the failure comes back. ``data/skill_stats.json`` keeps each
skill's uses, passes, fails and last use; ``SKILL_FAIL_FLAG`` failed runs in a
row mark it "(needs repair)". Scripts can be Python, Bash, or Node
(``INTERPRETERS``), run with no shell, a fresh environment that holds no API
keys, and a hard ceiling (``SCRIPT_MAX_S``). **Running one needs his friend's
okay**: ``run_script`` refuses unless the script's current bytes match the
sha256 on the persisted allowlist (``data/script_allowlist.json``) or the one
okayed once via ``approve``, so an edit (Notepad included) needs a new okay.
The asking itself happens in ``loop._confirm_script``, which owns the mic and
the keyboard; the refusal lives here, so no caller can skip it. Rewriting or
undoing a script drops its allowlist entry. Every script written and every run
(or refusal) is appended to ``data/script_audit.log``.

**Jobs.** Every run is a job, reusable by anything that runs a script (the
skill builder's test-before-save, scheduled work). The approval gate is not
in the runner: callers do their own.

* ``job = start_job(argv, cwd=..., skill=..., script=..., env=None,
  max_s=None, notify=True, stats=True)`` starts ``argv`` with no shell. ``env`` defaults to
  ``_script_env()``, ``max_s`` to ``SCRIPT_MAX_S`` (then the job and its
  children are killed). Its id is ``j1``, ``j2``, ... (never the pid), and its
  full output goes to ``RUNS_DIR/<id>.log``.
* ``job_report(job, wait_s=None)`` waits up to ``wait_s`` (default
  ``SCRIPT_WAIT_S``) and returns the result as a sentence: the bare output for
  a clean exit 0, otherwise how it ended plus output, or "still running as job
  jN" plus output so far. Output is cut head + tail to ``MAX_SCRIPT_OUTPUT``;
  each call hands back only what wasn't handed back before.
* ``job.done`` (Event), ``job.status`` ("running", "done", "stopped",
  "timed out"), ``job.exit_code``, ``job.log``; ``job.stop()`` kills the tree
  (``taskkill /T /F`` on Windows, the process group elsewhere).
* ``check_script(id)`` / ``stop_script(id)`` are the tools; ``get_job(id)``
  finds one.
* With ``notify``, a job that job_report sent to the background is put on
  ``finished`` when it ends and ``job_done`` is set (mailwatch's queue + event). ``take_finished()`` returns a note for each one
  that went to the background and hasn't been told yet, once; loop delivers
  them as the next turn's message, never in the system prompt.

An approved script is still his code running as the Windows user: it can read,
write, or delete anything that user can, and reach the network. ``undo``
puts back the skill files, not what a script did, and a test's scratch copy
protects only the skill folder.

Imports only ``docs``, ``ui`` and ``counters`` -- every path goes through
``docs.resolve_in_dir``, the one containment chokepoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Any, NamedTuple

import counters
import docs
import ui

SKILLS_REL = "Skills"          # under docs.DOCS_DIR
SKILL_FILE = "SKILL.md"
SCRIPTS_DIR = "scripts"
PREV = ".prev"                 # the old one-level backup; read once into .history
HISTORY = ".history"           # Skills/<name>/.history/NNN-<file>: earlier versions

MAX_SKILLS = 30                # scanned per turn, sorted by name
MAX_PROMPT_CHARS = 1500        # the injected list; descriptions go first, then names
MAX_DESC_CHARS = 160           # one description in the list
MAX_READ_CHARS = 8000          # a body handed to the model (it stays in the transcript)
MAX_BODY_CHARS = 12000
MAX_SCRIPT_CHARS = 12000
MAX_SCRIPTS_PER_WRITE = 5
SCRIPT_WAIT_S = 20.0           # run_script waits this long; past it the run is a job
SCRIPT_MAX_S = 600.0           # hard ceiling: every script is killed at this age
MAX_SCRIPT_OUTPUT = 4000       # one tool result's share of a run's output (head + tail)
SCRIPT_HEAD_CHARS = 1500       # of which the start; the rest is the end
MAX_KEPT_JOBS = 20             # ended jobs remembered for check_script
MAX_SCRIPT_ARGS = 10
MAX_ARG_CHARS = 200

# The skill builder (#4).
SKILL_HISTORY = 10             # versions kept per skill in .history
SKILL_FIX_TRIES = 3            # failed tests of one skill in a row before he stops
SKILL_FAIL_FLAG = 3            # failed runs in a row that mark a skill "(needs repair)"
SKILL_TEST_MAX_S = 60.0        # a test run is killed at this age
TEST_TAIL_LINES = 12           # a failed test's last lines of output

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ALLOWLIST_FILE = DATA_DIR / "script_allowlist.json"   # {"Skills/x/scripts/y.py": "<sha256>"}
AUDIT_LOG = DATA_DIR / "script_audit.log"             # append-only, tab-separated
RUNS_DIR = DATA_DIR / "script_runs"                   # <job>.log: each run's full output
STATS_FILE = DATA_DIR / "skill_stats.json"            # {name: {uses, passes, fails, ...}}
OFF_FILE = DATA_DIR / "skills_off.json"                # ["name", ...]: skipped by scan (modpacks)

# Script suffix -> (name for messages, candidate command prefixes; the first one
# found on PATH wins). A new runtime is one line here. The script path and its
# args are appended after the prefix. PowerShell is left out on purpose: the
# machine's policy is Restricted, and running .ps1 would mean overriding it.
INTERPRETERS: dict[str, tuple[str, tuple[tuple[str, ...], ...]]] = {
    ".py": ("Python", ((sys.executable, "-E", "-s"),)),
    # Git for Windows puts only Git\cmd on PATH (git.exe, no bash), so its
    # usual homes are tried after PATH. bin\bash.exe sets up the MSYS PATH
    # (ls, grep, ...) that usr\bin\bash.exe alone doesn't.
    ".sh": ("Bash", (("bash",),
                     (os.path.expandvars(r"%ProgramFiles%\Git\bin\bash.exe"),),
                     (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\bin\bash.exe"),))),
    # Per-user zip install (the MSI fails here with error 2503), in case Milo
    # was started from a shell older than the PATH entry.
    ".js": ("Node", (("node",),
                     (os.path.expandvars(r"%LOCALAPPDATA%\Programs\nodejs\node.exe"),))),
}
DEFAULT_SUFFIX = ".py"   # a script name with no suffix

# OpenClaw's skill-name rule: lowercase letters, digits, hyphens.
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PROMPT_HEADER = ("My skills - when one clearly applies, I read it with read_skill "
                 "first and follow its steps:")


class SkillsError(RuntimeError):
    """Anything the tool handler should turn into a sentence."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    dir: Path
    scripts: tuple[str, ...]
    has_prev: bool                 # has an earlier version undo_skill can go back to
    when: tuple[str, ...] = ()     # example phrases from the frontmatter's when:
    draft: bool = False            # its last test didn't pass
    needs_repair: bool = False     # SKILL_FAIL_FLAG failed runs in a row

    @property
    def flags(self) -> str:
        return " (draft)" if self.draft else " (needs repair)" if self.needs_repair else ""

    @property
    def rel(self) -> str:
        return f"{SKILLS_REL}/{self.name}"


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

def root() -> Path:
    """The Skills folder. Read at call time so a DOCS_DIR redirect applies."""
    return docs.resolve_in_dir(SKILLS_REL)


def _is_link(p: Path) -> bool:
    try:
        return p.is_symlink() or p.is_junction()
    except OSError:
        return True


def clean_name(raw: Any) -> str:
    """"Morning Briefing" -> "morning-briefing". Raises if nothing usable is left."""
    if re.search(r"[/\\]|\.\.", str(raw or "")):
        raise SkillsError(f"{raw!r} looks like a path - a skill name is just a name")
    name = re.sub(r"[\s_]+", "-", str(raw or "").strip().lower())
    name = re.sub(r"[^a-z0-9-]", "", name)
    name = re.sub(r"-{2,}", "-", name).strip("-")[:40].rstrip("-")
    if not _NAME_RE.match(name):
        raise SkillsError(f"{raw!r} doesn't leave me a usable skill name "
                          "(lowercase letters, numbers, and dashes)")
    if docs._is_trashy(name):
        raise SkillsError(docs._TRASH_MSG)
    return name


def _skill_dir(name: str) -> Path:
    d = docs.resolve_in_dir(f"{SKILLS_REL}/{name}")
    if _is_link(root()) or _is_link(d):
        raise SkillsError(f"{name!r} is a link to somewhere else, so I'm leaving it alone")
    return d


def _split_script(raw: Any) -> tuple[str, str]:
    """"scripts/Fetch.SH" -> ("Fetch", ".sh"); no known suffix -> (whole, "")."""
    base = str(raw or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, suffix = base.rpartition(".")
    if dot and f".{suffix.lower()}" in INTERPRETERS:
        return stem, f".{suffix.lower()}"
    return base, ""


def _script_name(raw: Any) -> str:
    """The file name a script is written under. No suffix means Python."""
    stem, suffix = _split_script(raw)
    if not suffix and re.search(r"\.[A-Za-z0-9]{1,4}$", stem):
        raise SkillsError(f"scripts have to be {', '.join(INTERPRETERS)} - not {raw!r}")
    clean = docs._clean_stem(stem)
    if not clean:
        raise SkillsError(f"{raw!r} isn't a usable script name")
    return clean + (suffix or DEFAULT_SUFFIX)


def _is_script(p: Path) -> bool:
    return p.suffix.lower() in INTERPRETERS and p.is_file()


def _list_scripts(sdir: Path) -> tuple[str, ...]:
    return tuple(sorted(p.name for p in sdir.iterdir() if _is_script(p))) if sdir.is_dir() else ()


def _script_prevs(sdir: Path) -> list[Path]:
    if not sdir.is_dir():
        return []
    return [p for p in sdir.glob("*" + PREV)
            if Path(p.name[:-len(PREV)]).suffix.lower() in INTERPRETERS]


# --------------------------------------------------------------------------
# SKILL.md format
# --------------------------------------------------------------------------

def parse(text: str) -> tuple[dict[str, str], str]:
    """Split ``---`` frontmatter from the body. Frontmatter is read line by line
    as ``key: value`` (OpenClaw's own fallback parser), so no YAML dependency;
    nested blocks such as ``metadata:`` are ignored rather than misread."""
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    meta: dict[str, str] = {}
    for i in range(1, len(lines)):
        line = lines[i]
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1:]).strip()
        if line[:1] in (" ", "\t") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip().lower()] = value.strip().strip('"').strip("'")
    return {}, text.strip()    # no closing fence: treat it all as body


def render(name: str, description: str, body: str, when: tuple[str, ...] = ()) -> str:
    desc = " ".join(description.split()).replace('"', "'")
    line = ""
    if when:
        line = 'when: "' + "; ".join(" ".join(w.split()).replace('"', "'") for w in when) + '"\n'
    return f'---\nname: {name}\ndescription: "{desc}"\n{line}---\n\n{body.strip()}\n'


def _when_phrases(raw: Any) -> tuple[str, ...]:
    """``when:`` example phrases: a frontmatter line split on ``;`` or ``|``,
    or a list from the tool call."""
    items = raw if isinstance(raw, (list, tuple)) else re.split(r"[;|]", str(raw or ""))
    out = [" ".join(str(w or "").replace(";", ",").replace("|", ",").split())[:120] for w in items]
    return tuple(w for w in out if w)[:10]


# --------------------------------------------------------------------------
# Scan + prompt
# --------------------------------------------------------------------------

def switched_off() -> set[str]:
    """Skill names that are switched off (``OFF_FILE``). Never raises."""
    try:
        data = json.loads(OFF_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    except (OSError, ValueError) as e:
        ui.warn_once("skills-off", f"switched-off skill list unreadable, all on: {e}")
        return set()
    return {str(n) for n in data} if isinstance(data, list) else set()


def set_switched_off(names: Any) -> None:
    """Replace the switched-off list. An empty list removes the file. Raises
    OSError if it can't be written. Modpacks write this; nothing here knows
    what a modpack is."""
    names = sorted({str(n) for n in (names or [])})
    if not names:
        OFF_FILE.unlink(missing_ok=True)
        return
    OFF_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OFF_FILE.with_name(OFF_FILE.name + ".tmp")
    tmp.write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, OFF_FILE)


def scan() -> list[Skill]:
    """Every usable skill, sorted by name. Never raises: a broken skill is
    skipped with one warning, and a missing folder is just no skills.
    A switched-off skill (``switched_off``) is left out."""
    try:
        base = root()
        if not base.is_dir() or _is_link(base):
            return []
        dirs = sorted(p for p in base.iterdir() if p.is_dir() and not _is_link(p))
    except (OSError, docs.DocsError):
        return []

    found: list[Skill] = []
    stats = _load_stats()
    off = switched_off()
    for d in dirs:
        if d.name in off:
            continue
        f = d / SKILL_FILE
        if not f.is_file():
            continue
        try:
            meta, _ = parse(docs._decode(f.read_bytes()[:64_000], d.name))
        except (OSError, docs.DocsError) as e:
            ui.warn_once(f"skill-read-{d.name}", f"skill {d.name}: {e}")
            continue
        desc = " ".join((meta.get("description") or "").split())
        if not desc:
            ui.warn_once(f"skill-desc-{d.name}",
                         f"skill {d.name} has no description - skipped")
            continue
        sdir = d / SCRIPTS_DIR
        try:
            scripts = _list_scripts(sdir)
        except OSError:
            scripts = ()
        st = stats.get(d.name) if isinstance(stats.get(d.name), dict) else {}
        # The folder name is the skill's name: it's what read_skill takes and
        # what write_skill creates, so a frontmatter name can't disagree with it.
        found.append(Skill(d.name, desc, d, scripts, _has_history(d),
                           when=_when_phrases(meta.get("when")),
                           draft=bool(st.get("draft")),
                           needs_repair=_int(st.get("fail_streak")) >= SKILL_FAIL_FLAG))
        if len(found) >= MAX_SKILLS:
            break
    return found


_STOP_WORDS = frozenset("""a an and are can could for from have how i in is it its me my of
    on or please the this that to up what when with you your milo""".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower())
            if len(w) > 2 and w not in _STOP_WORDS}


def relevance(s: Skill, message: str) -> int:
    """Plain word overlap between the message and the skill's when: phrases
    (no embeddings: the embed server is optional and may be down)."""
    return len(_words(message) & _words(" ".join(s.when))) if s.when and message else 0


def prompt_block(skills: list[Skill] | None = None, message: str = "") -> str:
    """The list injected into the system prompt, or "" with no skills.

    Over MAX_PROMPT_CHARS it degrades the way OpenClaw's does: descriptions go
    first, then names, so every skill stays reachable as long as one fits.
    Only then is it reordered, most relevant to ``message`` first (by its
    ``when:`` phrases), so the skill that gets cut isn't the one that's needed;
    under the limit the order (and so the cached prompt) stays put.
    """
    skills = scan() if skills is None else skills
    if not skills:
        return ""

    def _desc(s: Skill) -> str:
        d = s.description
        if len(d) > MAX_DESC_CHARS:
            d = d[:MAX_DESC_CHARS - 1].rstrip() + "…"
        return d + (" (has a script)" if s.scripts else "") + s.flags

    full = "\n".join([PROMPT_HEADER] + [f"- {s.name}: {_desc(s)}" for s in skills])
    if len(full) <= MAX_PROMPT_CHARS:
        return full

    if message:   # stable: ties keep name order
        skills = sorted(skills, key=lambda s: -relevance(s, message))
    head = PROMPT_HEADER + "\n"
    names: list[str] = []
    for i, s in enumerate(skills):
        more = f" (and {len(skills) - i} more, too many to list)"
        if len(head) + len(", ".join(names + [s.name + s.flags])) + len(more) > MAX_PROMPT_CHARS:
            return head + ", ".join(names) + more
        names.append(s.name + s.flags)
    return head + ", ".join(names)


def find(name: Any) -> Skill:
    key = str(name or "").strip().lower()
    skills = scan()
    for s in skills:
        if s.name == key:
            return s
    try:
        key = clean_name(name)
    except SkillsError:
        key = ""
    hits = [s for s in skills if s.name == key] or [s for s in skills if key and key in s.name]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise SkillsError(f"{name!r} could be {', '.join(s.name for s in hits)} - which one?")
    if key and key in switched_off():
        raise SkillsError(f"{key} is switched off right now (its addon isn't in the modpack "
                          "that's on), so I can't use it")
    have = ", ".join(s.name for s in skills) or "none yet"
    raise SkillsError(f"I don't have a skill called {name!r} (I have: {have})")


# --------------------------------------------------------------------------
# Read / write / undo
# --------------------------------------------------------------------------

def read(name: Any, *, count: bool = True) -> str:
    """A skill's body, ready for the model: ``{baseDir}`` resolved to the
    skill's folder (relative to the desktop, so read_file paths just work)
    and its scripts listed. Counts as a use in the skill's stats unless
    ``count`` is off (/skills show)."""
    s = find(name)
    text, _ = docs.read_doc(f"{s.rel}/{SKILL_FILE}")
    _, body = parse(text)
    body = body.replace("{baseDir}", s.rel)
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS] + "\n\n[Cut off - this skill is longer than I can read at once.]"
    if s.scripts:
        body += "\n\nScripts I can run with run_script: " + ", ".join(s.scripts)
    if count:
        _record_use(s.name)
    head = f"Skill {s.name}: {s.description}"
    if s.draft:
        head += " (a draft: its last test didn't pass)"
    elif s.needs_repair:
        head += f" (needs repair: its script failed {SKILL_FAIL_FLAG} or more times in a row)"
    return f"{head}\n\n{body}"


# --- history: Skills/<name>/.history/NNN-<file> ----------------------------
#
# Every write or patch first copies the files it is about to replace into one
# new numbered version; undo puts the newest version back and drops it, so the
# next undo goes one further back. The last SKILL_HISTORY versions are kept.

_VERSION_RE = re.compile(r"^(\d+)-(.+)$")


def _history_files(d: Path) -> dict[int, list[Path]]:
    """Version number -> the files saved under it."""
    h = d / HISTORY
    out: dict[int, list[Path]] = {}
    if not h.is_dir() or _is_link(h):
        return out
    for p in h.iterdir():
        m = _VERSION_RE.match(p.name)
        if m and p.is_file():
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def _has_history(d: Path) -> bool:
    return (bool(_history_files(d)) or (d / (SKILL_FILE + PREV)).is_file()
            or bool(_script_prevs(d / SCRIPTS_DIR)))


def history_count(name: Any) -> int:
    """How many versions undo_skill can still go back."""
    s = find(name)
    return len(_history_files(s.dir)) or int(_has_history(s.dir))


def _migrate_prev(d: Path) -> None:
    """The old one-level ``.prev`` backup becomes a version on first touch, so
    nobody loses the undo they had."""
    prevs = [p for p in (d / (SKILL_FILE + PREV),) if p.is_file()] + _script_prevs(d / SCRIPTS_DIR)
    if not prevs:
        return
    n = max(_history_files(d), default=0) + 1
    (d / HISTORY).mkdir(exist_ok=True)
    for p in prevs:
        os.replace(p, d / HISTORY / f"{n:03d}-{p.name[:-len(PREV)]}")


def _in_skill(d: Path, f: Path) -> str:
    return SKILL_FILE if f.parent == d else f"{SCRIPTS_DIR}/{f.name}"


def _save_version(d: Path, files: list[Path]) -> list[str]:
    """Copy the files a change is about to replace into .history as one new
    version, then keep only the last SKILL_HISTORY. Raises OSError, so a
    change whose version couldn't be kept writes nothing."""
    _migrate_prev(d)
    files = [f for f in files if f.is_file()]
    if not files:
        return []
    have = _history_files(d)
    n = max(have, default=0) + 1
    (d / HISTORY).mkdir(exist_ok=True)
    for f in files:
        shutil.copyfile(f, d / HISTORY / f"{n:03d}-{f.name}")
    have[n] = []
    for old in sorted(have)[:max(len(have) - SKILL_HISTORY, 0)]:
        for p in have[old]:
            try:
                p.unlink()
            except OSError:
                pass
    return [_in_skill(d, f) for f in files]


def undo(name: Any) -> list[str]:
    """Step back one version: the files the last write or patch replaced go
    back, and that version leaves the history. A script that change added is
    left as it is. Every script put back needs a new okay."""
    s = find(name)
    sdir = s.dir / SCRIPTS_DIR
    restored: list[str] = []
    try:
        _migrate_prev(s.dir)
        have = _history_files(s.dir)
        if not have:
            raise SkillsError(f"there's no earlier version of {s.name} to go back to")
        for hp in sorted(have[max(have)]):
            fname = _VERSION_RE.match(hp.name).group(2)
            if fname == SKILL_FILE:
                cur = s.dir / SKILL_FILE
            elif Path(fname).suffix.lower() in INTERPRETERS and docs._clean_stem(fname) == fname:
                sdir.mkdir(exist_ok=True)
                forget(_script_key(s.name, fname))   # different code now
                cur = sdir / fname
            else:
                continue   # not something a skill holds; leave it in the history
            os.replace(hp, cur)
            restored.append(_in_skill(s.dir, cur))
    except OSError as e:
        raise SkillsError(f"I couldn't put that back: {e.strerror or e}") from None
    if not restored:
        raise SkillsError(f"there's no earlier version of {s.name} to go back to")
    return restored


# --- write and patch --------------------------------------------------------

@dataclass(frozen=True)
class WriteResult:
    name: str
    rel: str
    created: bool
    backed_up: tuple[str, ...]      # files kept in .history as the version before
    scripts: tuple[str, ...]
    test: str = ""                  # what the test said; "" when none was due
    passed: bool | None = None      # None: no test was due


def _scripts_arg(scripts: Any) -> dict[str, Any] | None:
    """The scripts mapping. Some models send [{"name": ..., "source": ...}]."""
    if isinstance(scripts, list):
        scripts = {str(s.get("name") or s.get("filename") or ""): s.get("source") or s.get("content")
                   for s in scripts if isinstance(s, dict)}
    return scripts or None


def _plan_write(name: Any, description: Any, body: Any,
                scripts: Any) -> tuple[str, str, str, dict[str, str]]:
    """Validate a write without touching anything: the clean name, the
    description, the body, and file name -> source for each script."""
    name = clean_name(name)
    desc = " ".join(str(description or "").split())
    if not desc:
        raise SkillsError("a skill needs a one-line description of when to use it")
    if len(desc) > 300:
        raise SkillsError("that description is too long - one line, under 300 characters")
    _, text = parse(str(body or ""))        # drop any frontmatter the model wrote itself
    if not text:
        raise SkillsError("a skill needs steps in its body")
    if len(text) > MAX_BODY_CHARS:
        raise SkillsError(f"that skill is too long - keep it under {MAX_BODY_CHARS} characters")

    planned: dict[str, str] = {}
    scripts = _scripts_arg(scripts)
    if scripts:
        if not isinstance(scripts, dict):
            raise SkillsError("scripts must be a mapping of file name to source")
        if len(scripts) > MAX_SCRIPTS_PER_WRITE:
            raise SkillsError(f"at most {MAX_SCRIPTS_PER_WRITE} scripts at once")
        for raw, src in scripts.items():
            fname = _script_name(raw)
            # LF only: Bash chokes on CRLF ("$'\r': command not found").
            planned[fname] = _check_script(fname, str(src or "").replace("\r\n", "\n"))
    return name, desc, text, planned


def _check_script(fname: str, src: str) -> str:
    if not src.strip():
        raise SkillsError(f"{fname} is empty")
    if len(src) > MAX_SCRIPT_CHARS:
        raise SkillsError(f"{fname} is too long - keep it under {MAX_SCRIPT_CHARS} characters")
    if fname.endswith(".py"):   # the one runtime we can syntax-check in-process
        try:
            compile(src, fname, "exec")
        except SyntaxError as e:
            raise SkillsError(f"{fname} has a syntax error on line {e.lineno}: {e.msg}") from None
    return src


def _existing_when(d: Path) -> tuple[str, ...]:
    try:
        meta, _ = parse(docs._decode((d / SKILL_FILE).read_bytes()[:64_000], d.name))
    except (OSError, docs.DocsError):
        return ()
    return _when_phrases(meta.get("when"))


def write(name: Any, description: Any, body: Any, scripts: Any = None, *,
          test: Any = None, when: Any = None) -> WriteResult:
    """Create or replace a skill. Everything is validated before anything is
    written, so a bad script never leaves a half-updated skill. Whatever it
    replaces is kept as a numbered version in ``.history`` for ``undo``.

    With a ``test`` (script, args, expect), or the skill's saved test when a
    script changed, the test runs in a scratch copy of the skill once his
    friend okays it: pass and the skill is working, anything else and it's a
    draft, with the failure in ``result.test``. ``when`` (example phrases) is
    kept from the old SKILL.md when not given."""
    name, desc, text, planned = _plan_write(name, description, body, scripts)
    if name in switched_off():
        raise SkillsError(f"{name} is a switched-off addon skill - I won't write over it")
    spec = _parse_test(test)
    d = _skill_dir(name)
    if spec:
        _test_fname(d, spec.script, planned)    # a test of nothing: refuse before writing
    phrases = _when_phrases(when) if when is not None else _existing_when(d)
    created = not (d / SKILL_FILE).exists()
    try:
        d.mkdir(parents=True, exist_ok=True)
        backed = _save_version(d, [d / SKILL_FILE] + [d / SCRIPTS_DIR / f for f in planned])
        (d / SKILL_FILE).write_text(render(name, desc, text, phrases), encoding="utf-8")
        if planned:
            sdir = d / SCRIPTS_DIR
            sdir.mkdir(exist_ok=True)
            for fname, src in planned.items():
                # New code, so his friend okays it again. Unconditional (a file
                # deleted by hand could have left a stale entry for this name),
                # and first: if the allowlist can't be updated, nothing is written.
                forget(_script_key(name, fname))
                # Bytes, so Windows text mode can't turn the LFs back into CRLF.
                (sdir / fname).write_bytes(src.encode("utf-8"))
                audit("CREATE", name, fname, "success")
    except OSError as e:
        raise SkillsError(f"I couldn't save that skill: {e.strerror or e}") from None
    tested = _after_change(name, d, tuple(planned), spec)
    return WriteResult(name, f"{SKILLS_REL}/{name}", created, tuple(backed), tuple(planned),
                       tested.text, tested.passed)


def _count(text: str, part: str) -> int:
    """Occurrences of ``part``, overlapping ones included."""
    n, i = 0, text.find(part)
    while i != -1:
        n += 1
        i = text.find(part, i + 1)
    return n


def _plan_patch(name: Any, file: Any, find_text: Any,
                replace: Any) -> tuple[Skill, Path, str, bool, str]:
    """Validate a patch without touching anything: the skill, the file's path
    and name, whether it's a script, and the file's new text."""
    s = find(name)
    raw = str(file or "").strip()
    if raw.replace("\\", "/").rsplit("/", 1)[-1].lower() in ("", "skill.md", "skill"):
        path, fname, is_script = s.dir / SKILL_FILE, SKILL_FILE, False
    else:
        _, fname, path = _resolve_script(s.name, raw)
        is_script = True
    old = str(find_text or "").replace("\r\n", "\n")
    new = str(replace or "").replace("\r\n", "\n")
    if not old.strip():
        raise SkillsError("say which passage to change - find can't be empty")
    if old == new:
        raise SkillsError("find and replace are the same, so there's nothing to change")
    try:
        text = docs._decode(path.read_bytes(), fname)
    except OSError as e:
        raise SkillsError(f"I couldn't read {fname}: {e.strerror or e}") from None
    n = _count(text, old)
    if not n and not is_script and s.rel in old:
        # read_skill shows {baseDir} resolved; the file holds it as written.
        old, new = old.replace(s.rel, "{baseDir}"), new.replace(s.rel, "{baseDir}")
        n = _count(text, old)
    if n == 0:
        raise SkillsError(f"that passage isn't in {fname} - it has to match exactly, "
                          "so read it again and copy it")
    if n > 1:
        raise SkillsError(f"that passage is in {fname} {n} times - include more of the "
                          "text around it so it matches once")
    text = text.replace(old, new, 1)
    if is_script:
        _check_script(fname, text)
    else:
        meta, body = parse(text)
        if not meta.get("description") or not body:
            raise SkillsError("that would leave SKILL.md without its description or its steps")
        if len(body) > MAX_BODY_CHARS:
            raise SkillsError(f"that skill would be too long - keep it under {MAX_BODY_CHARS} characters")
    return s, path, fname, is_script, text


def patch(name: Any, file: Any, find_text: Any, replace: Any, *, test: Any = None) -> WriteResult:
    """Change one exact passage of SKILL.md or one script. ``find_text`` must
    match exactly once. A patched script loses its approval, like a rewrite;
    the version before is kept for ``undo``; a test runs as for ``write``."""
    s, path, fname, is_script, text = _plan_patch(name, file, find_text, replace)
    spec = _parse_test(test)
    if spec:
        _test_fname(s.dir, spec.script, {})
    try:
        backed = _save_version(s.dir, [path])
        if is_script:
            forget(_script_key(s.name, fname))     # first, as in write
            path.write_bytes(text.encode("utf-8"))
            audit("PATCH", s.name, fname, "success")
        else:
            path.write_text(text, encoding="utf-8")
    except OSError as e:
        raise SkillsError(f"I couldn't save that change: {e.strerror or e}") from None
    changed = (fname,) if is_script else ()
    tested = _after_change(s.name, s.dir, changed, spec)
    return WriteResult(s.name, s.rel, False, tuple(backed), changed, tested.text, tested.passed)


# --- the test before a change counts ---------------------------------------
#
# A test is a script, its arguments, and text its output must contain. It runs
# once, through the job runner, in a scratch copy of the skill folder, so a
# failing test can't leave files in the real skill. It needs the same okay as
# run_script, for the exact bytes it runs: loop asks (test_pending, then
# okay_test or refuse_test) before dispatching write_skill or patch_skill, and
# the change goes ahead either way; without the okay it is saved as a draft.

class Test(NamedTuple):
    script: str
    args: tuple[str, ...]
    expect: str


class TestOkay(NamedTuple):
    """A test run that needs his friend's okay, and the sha256 of the exact
    bytes it will run (the change hasn't been written yet when loop asks)."""
    key: str
    skill: str
    script: str
    digest: str


class Tested(NamedTuple):
    passed: bool | None    # None: no test was due
    text: str


_test_okays: dict[str, tuple[str, bool]] = {}     # key -> (digest okayed, always); used by one test
_test_refusals: dict[str, tuple[str, str]] = {}   # key -> (digest, "denied" / "no-answer")
_fix_tries: dict[str, int] = {}                   # skill -> failed tests in a row since his friend spoke


def reset_fix_tries() -> None:
    """His friend spoke: the failed-test count starts over."""
    _fix_tries.clear()


def _clean_args(args: Any) -> list[str]:
    if args is None:
        argv: list[str] = []
    elif isinstance(args, (list, tuple)):
        argv = [str(a) for a in args]
    else:
        argv = [str(args)]
    if len(argv) > MAX_SCRIPT_ARGS:
        raise SkillsError(f"that's too many arguments - at most {MAX_SCRIPT_ARGS}")
    if any(len(a) > MAX_ARG_CHARS or "\x00" in a for a in argv):
        raise SkillsError(f"each argument has to be under {MAX_ARG_CHARS} characters")
    return argv


def _parse_test(raw: Any) -> Test | None:
    if raw in (None, "", {}, []):
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = {"script": raw}
    if not isinstance(raw, dict):
        raise SkillsError("a test is a script name, its arguments, and text the output must contain")
    script = str(raw.get("script") or raw.get("name") or "").strip()
    if not script:
        raise SkillsError("a test needs the name of the script to run")
    expect = str(raw.get("expect") or raw.get("contains") or raw.get("output") or "").strip()
    return Test(script, tuple(_clean_args(raw.get("args"))), expect[:500])


def _test_fname(d: Path, script: str, planned: dict[str, Any]) -> str:
    """The file a test runs: one the change writes, or one the skill has."""
    stem, suffix = _split_script(script)
    have = set(planned) | set(_list_scripts(d / SCRIPTS_DIR))
    if suffix:
        fname = _script_name(script)
        hits = [fname] if fname in have else []
    else:
        clean = docs._clean_stem(stem)
        hits = sorted(n for n in have if Path(n).stem == clean)
    if len(hits) > 1:
        raise SkillsError(f"the test could mean {' or '.join(hits)} - which one?")
    if not hits:
        raise SkillsError(f"the test runs {script}, but this skill has no such script "
                          f"(it has: {', '.join(sorted(have)) or 'none'})")
    return hits[0]


def _test_due(name: str, d: Path, changed: tuple[str, ...], spec: Test | None,
              planned: dict[str, Any]) -> Test | None:
    """The test a change runs: the one given, else the skill's saved test when
    the change touched a script. None when no test is due."""
    if spec or not changed:
        return spec
    saved = (_load_stats().get(name) or {}).get("test")
    try:
        t = _parse_test(saved) if isinstance(saved, dict) else None
        if t:
            _test_fname(d, t.script, planned)
        return t
    except SkillsError:
        return None


def test_pending(tool: str, args: Any) -> TestOkay | None:
    """What loop asks before dispatching write_skill or patch_skill: the test
    run the change will make, when it needs an okay. None when no test is due,
    the script is already allowed as it will be, he's out of fix tries, or the
    call won't go through (the tool reports why). Never raises."""
    if not isinstance(args, dict):
        return None
    try:
        if tool == "write_skill":
            name, _, _, planned = _plan_write(args.get("name"), args.get("description"),
                                              args.get("body"), args.get("scripts"))
            d = _skill_dir(name)
            new = {f: src.encode("utf-8") for f, src in planned.items()}
        elif tool == "patch_skill":
            s, _, fname, is_script, text = _plan_patch(args.get("name"), args.get("file"),
                                                       args.get("find"), args.get("replace"))
            name, d = s.name, s.dir
            new = {fname: text.encode("utf-8")} if is_script else {}
        else:
            return None
        spec = _test_due(name, d, tuple(new), _parse_test(args.get("test")), new)
        if spec is None or _fix_tries.get(name, 0) >= SKILL_FIX_TRIES:
            return None
        fname = _test_fname(d, spec.script, new)
    except (SkillsError, docs.DocsError, OSError):
        return None
    key = _script_key(name, fname)
    if fname in new:
        # Written by this change, which drops its approval: always asked.
        return TestOkay(key, name, fname, hashlib.sha256(new[fname]).hexdigest())
    digest = _key_digest(key)
    if not digest or _load_allowlist().get(key) == digest:
        return None
    return TestOkay(key, name, fname, digest)


def okay_test(p: TestOkay, *, always: bool = False) -> None:
    """His friend okayed the test of these exact bytes. ``always`` also puts
    them on the allowlist once the test finds them written."""
    with _approval_lock:
        _test_okays[p.key] = (p.digest, always)
        _test_refusals.pop(p.key, None)


def refuse_test(p: TestOkay, why: str = "denied") -> None:
    """No okay ("denied") or no answer ("no-answer"): audited, and the change
    is saved untested, as a draft."""
    audit("EXEC", p.skill, p.script, why)
    with _approval_lock:
        _test_okays.pop(p.key, None)
        _test_refusals[p.key] = (p.digest, why)


def _after_change(name: str, d: Path, changed: tuple[str, ...], spec: Test | None) -> Tested:
    """Run the test a change is due, and record the skill as working or draft."""
    if spec:
        _update_stats(name, lambda e: e.__setitem__(
            "test", {"script": spec.script, "args": list(spec.args), "expect": spec.expect}))
    due = _test_due(name, d, changed, spec, {})
    if due is None:
        return Tested(None, "")
    tested = _run_test(name, d, due)

    def _mark(e: dict) -> None:
        e["draft"] = not tested.passed
        if tested.passed:
            e["fail_streak"] = 0
    _update_stats(name, _mark)
    return tested


def _error_line(out: str, fname: str, src: str) -> str:
    """" The error is on line N of x.py: <code>." from a Python traceback (or
    Bash's "x.sh: line N", Node's "x.js:N"); "" when there's none."""
    frames = re.findall(r'File "([^"]+)", line (\d+)', out)
    mine = [ln for f, ln in frames if f.replace("\\", "/").rsplit("/", 1)[-1] == fname]
    nums = mine or re.findall(rf"{re.escape(fname)}(?:: line |:)(\d+)", out)
    if not nums:
        return ""
    n = int(nums[-1])
    lines = src.splitlines()
    code = lines[n - 1].strip() if 0 < n <= len(lines) else ""
    return f" The error is on line {n} of {fname}" + (f": {code}" if code else "") + "."


def _no_link(folder: str, names: list[str]) -> list[str]:
    """copytree ignore: the history, old backups, and links (a link could point
    anywhere, and making one needs rights Windows may not give)."""
    return [n for n in names if n == HISTORY or n.endswith((PREV, ".swap"))
            or _is_link(Path(folder) / n)]


def _run_test(name: str, d: Path, t: Test) -> Tested:
    try:
        fname = _test_fname(d, t.script, {})
    except SkillsError as e:
        return Tested(False, f"I didn't test it: {e}.")
    tries = _fix_tries.get(name, 0)
    if tries >= SKILL_FIX_TRIES:
        return Tested(False, f"I didn't test it: {name} has failed {tries} tests in a row, so "
                             "I stop and tell my friend what's wrong instead. It's saved as a draft.")
    key = _script_key(name, fname)
    digest = _digest(d / SCRIPTS_DIR / fname)
    with _approval_lock:
        ok = _test_okays.pop(key, None)
        refused = _test_refusals.pop(key, None)
    okayed = bool(digest) and ok is not None and ok[0] == digest
    if not okayed and not (digest and _load_allowlist().get(key) == digest):
        if refused and refused[0] == digest:
            why = ("my friend said no to the test" if refused[1] == "denied"
                   else "I didn't get an okay to test it")
        else:
            audit("EXEC", name, fname, "denied")
            why = ("the script isn't the one my friend okayed testing" if ok
                   else "I need my friend's okay to run a test, and I don't have it")
        return Tested(False, f"I didn't test it: {why}. It's saved as a draft until a test passes.")
    if okayed and ok[1]:
        approve(key, always=True)    # "always" to these bytes, now on disk
        with _approval_lock:
            _approved_once.pop(key, None)

    env = _script_env()
    try:
        cmd = _interpreter(fname, env)
    except SkillsError as e:
        audit("EXEC", name, fname, "failure")
        return Tested(False, f"The test couldn't run: {e}. It's saved as a draft.")
    scratch = Path(tempfile.mkdtemp(prefix="milo-skill-test-"))
    try:
        work = scratch / name
        shutil.copytree(d, work, ignore=_no_link)
        path = work / SCRIPTS_DIR / fname
        if _digest(path) != digest:
            return Tested(False, f"I didn't test it: {fname} changed while I was setting up the "
                                 "test. It's saved as a draft.")
        src = path.read_text(encoding="utf-8", errors="replace")
        job = start_job([*cmd, str(path), *t.args], cwd=work, skill=name, script=fname,
                        env=env, max_s=SKILL_TEST_MAX_S, notify=False, stats=False)
        if not job.done.wait(SKILL_TEST_MAX_S + 15):
            job.stop()
        try:
            out = job.log.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        except OSError:
            out = ""
    except OSError as e:
        return Tested(False, f"I couldn't set up the test: {e.strerror or e}. It's saved as a draft.")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    if job.status == "done" and job.exit_code == 0 and t.expect in out:
        _fix_tries.pop(name, None)
        what = f"its output has {t.expect!r}" if t.expect else "it ran cleanly"
        return Tested(True, f"The test passed: {fname} {what}, so it's saved as working.")
    tries = _fix_tries[name] = tries + 1
    if job.status == "timed out":
        how = f"ran past the {SKILL_TEST_MAX_S:g}-second test limit, so I stopped it"
    elif job.status != "done":
        how = f"was {job.status}"
    elif job.exit_code != 0:
        how = f"failed with exit code {job.exit_code}"
    else:
        how = f"ran, but its output doesn't have {t.expect!r}"
    tail = out.splitlines()[-TEST_TAIL_LINES:]
    text = (f"The test failed: {fname} {how}.{_error_line(out, fname, src)}"
            + (f"\nLast lines of output:\n" + "\n".join(tail) if tail else " It printed nothing."))
    if tries >= SKILL_FIX_TRIES:
        text += (f"\nThat's {tries} failed tests in a row, so I stop trying and tell my friend "
                 "what's wrong. It's saved as a draft.")
    else:
        text += (f"\nIt's saved as a draft. That was try {tries} of {SKILL_FIX_TRIES}: I fix it "
                 "with patch_skill and the test runs again.")
    return Tested(False, text)


# --- stats: data/skill_stats.json ------------------------------------------
#
# Counters, not analytics: uses (read_skill), script passes and fails (runs
# that ended, not tests), the failed runs in a row, last used, the draft flag
# and the saved test. Never raises: a track record isn't worth failing over.

_stats_lock = threading.Lock()


def _int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _load_stats() -> dict[str, dict]:
    try:
        data = json.loads(STATS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        ui.warn_once("skill-stats", f"skill stats unreadable, starting them over: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def _update_stats(name: str, change: Any) -> None:
    with _stats_lock:
        data = _load_stats()
        entry = data.get(name) if isinstance(data.get(name), dict) else {}
        change(entry)
        data[name] = entry
        try:
            STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STATS_FILE.with_name(STATS_FILE.name + ".tmp")
            tmp.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n", encoding="utf-8")
            os.replace(tmp, STATS_FILE)
        except OSError as e:
            ui.warn_once("skill-stats-save", f"couldn't save skill stats: {e}")


def _record_use(name: str) -> None:
    def _use(e: dict) -> None:
        e["uses"] = _int(e.get("uses")) + 1
        e["last_used"] = _now()
    _update_stats(name, _use)


def _record_run(name: str, ok: bool) -> None:
    def _run(e: dict) -> None:
        e["last_used"] = _now()
        if ok:
            e["passes"] = _int(e.get("passes")) + 1
            e["fail_streak"] = 0
        else:
            e["fails"] = _int(e.get("fails")) + 1
            e["fail_streak"] = _int(e.get("fail_streak")) + 1
    _update_stats(name, _run)


def stats() -> dict[str, dict]:
    """Every skill's record, for /skills stats."""
    return _load_stats()


# --------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------

def _script_env() -> dict[str, str]:
    """A fresh environment, not a filtered copy of ours: llm._load_dotenv put
    every API key into os.environ, and none of them belong in a script."""
    env = {k: os.environ[k] for k in ("SystemRoot", "SYSTEMROOT", "WINDIR", "PATH",
                                      "TEMP", "TMP", "USERPROFILE", "HOMEDRIVE",
                                      "HOMEPATH", "LOCALAPPDATA", "APPDATA",
                                      "COMPUTERNAME", "NUMBER_OF_PROCESSORS")
           if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MILO_DOCS_DIR"] = str(docs.DOCS_DIR.expanduser())
    return env


# --- approval: the allowlist, one-shot approvals, and the audit log ---------

_approval_lock = threading.Lock()
_approved_once: dict[str, str] = {}   # key -> sha256 okayed; consumed by the next run


class Pending(NamedTuple):
    """A script that needs his friend's okay before it runs."""
    key: str      # allowlist key, e.g. "Skills/word-count/scripts/count.py"
    skill: str
    script: str   # file name


def _script_key(skill_name: str, fname: str) -> str:
    return f"{SKILLS_REL}/{skill_name}/{SCRIPTS_DIR}/{fname}"


_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _digest(path: Path) -> str:
    """sha256 of the script's bytes, or "" if it can't be read."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _key_digest(key: str) -> str:
    try:
        return _digest(docs.resolve_in_dir(key))
    except docs.DocsError:
        return ""


def _load_allowlist() -> dict[str, str]:
    """key -> sha256 of the bytes that were okayed. An entry from before the
    hashes (a bare ``true``) okayed no particular code, so it counts as no okay."""
    try:
        data = json.loads(ALLOWLIST_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        # Unreadable means nothing is pre-approved: fail closed, ask every time.
        ui.warn_once("script-allowlist", f"script allowlist unreadable, asking every time: {e}")
        return {}
    if not isinstance(data, dict):
        return {}
    if any(v is True for v in data.values()):
        ui.warn_once("script-allowlist-hash",
                     "script okays now cover the exact code okayed, so scripts okayed "
                     "before that need one new okay")
    return {k: v for k, v in data.items() if isinstance(v, str) and _HASH_RE.match(v)}


def _save_allowlist(entries: dict[str, str]) -> None:
    """Raises OSError: a failed forget() has to stop the write that needed it."""
    ALLOWLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ALLOWLIST_FILE.with_name(ALLOWLIST_FILE.name + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(entries.items())), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, ALLOWLIST_FILE)


def is_allowed(key: str) -> bool:
    """Okayed for always, and the file still holds the bytes that were okayed."""
    digest = _key_digest(key)
    return bool(digest) and _load_allowlist().get(key) == digest


def approve(key: str, *, always: bool = False) -> None:
    """His friend said yes to the script as it is now. ``always`` persists it;
    otherwise it covers one run. Either way an edit afterwards needs a new okay."""
    digest = _key_digest(key)
    if not digest:
        return   # nothing there to okay; run_script reports the real problem
    with _approval_lock:
        if always:
            entries = _load_allowlist()
            entries[key] = digest
            try:
                _save_allowlist(entries)
            except OSError as e:
                ui.warn(f"couldn't save the script allowlist, so it's a one-time yes: {e}")
        _approved_once[key] = digest


def forget(key: str) -> None:
    """Drop a script's approvals, standing and one-shot. Raises OSError if the
    allowlist can't be rewritten."""
    with _approval_lock:
        _approved_once.pop(key, None)
        entries = _load_allowlist()
        if entries.pop(key, None) is not None:
            _save_allowlist(entries)


def audit(action: str, skill_name: str, script: str, result: str,
          exit_code: int | None = None, pid: int | None = None,
          job_id: str | None = None) -> None:
    """One tab-separated line in data/script_audit.log. Never raises."""
    fields = (time.strftime("%Y-%m-%dT%H:%M:%S"), action, skill_name, script, result,
              "-" if exit_code is None else str(exit_code), "-" if pid is None else str(pid),
              job_id or "-")
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write("\t".join(fields) + "\n")
    except OSError as e:
        ui.warn_once("script-audit", f"couldn't write the script audit log: {e}")


def _resolve_script(skill: Any, script: Any) -> tuple[Skill, str, Path]:
    """The skill, the script's file name, and its path. "count" finds count.py
    (or count.sh -- whichever the skill has), so the model needn't know the suffix."""
    s = find(skill)
    stem, suffix = _split_script(script)
    if suffix:
        fname = _script_name(script)
    else:
        clean = docs._clean_stem(stem)
        hits = [n for n in s.scripts if Path(n).stem == clean]
        if len(hits) > 1:
            raise SkillsError(f"{s.name} has {' and '.join(hits)} - which one?")
        fname = hits[0] if hits else _script_name(script)
    path = docs.resolve_in_dir(f"{s.rel}/{SCRIPTS_DIR}/{fname}")
    if not path.is_file() or _is_link(path):
        have = ", ".join(s.scripts) or "none"
        raise SkillsError(f"{s.name} has no script called {fname} (it has: {have})")
    return s, fname, path


def pending_approval(skill: Any, script: Any) -> Pending | None:
    """What loop asks before dispatching run_script: the script needing an okay,
    or None when it's already allowed -- or won't resolve, in which case
    run_script reports the real error and there's nothing to ask about."""
    try:
        s, fname, _ = _resolve_script(skill, script)
    except (SkillsError, docs.DocsError):
        return None
    key = _script_key(s.name, fname)
    digest = _key_digest(key)
    with _approval_lock:
        if digest and _approved_once.get(key) == digest:
            return None
    return None if is_allowed(key) else Pending(key, s.name, fname)


def deny(p: Pending, why: str = "denied") -> None:
    audit("EXEC", p.skill, p.script, why)


def _interpreter(fname: str, env: dict[str, str]) -> list[str]:
    label, candidates = INTERPRETERS[Path(fname).suffix.lower()]
    for cand in candidates:
        exe = shutil.which(cand[0], path=env.get("PATH"))
        if exe:
            return [exe, *cand[1:]]
    raise SkillsError(f"{label} not found - cannot run {fname}")


# --- running: jobs ---------------------------------------------------------
#
# Every run is a Job with its own id (j1, j2, ...; never the pid, which Windows
# reuses), its full output in RUNS_DIR/<id>.log, and a hard ceiling. The API is
# in the module docstring; run_script below is the approval gate around it.

_jobs: dict[str, "Job"] = {}
_jobs_lock = threading.Lock()
_next_job = 0
finished: Queue["Job"] = Queue()      # background jobs that ended, for loop.next_input
job_done = threading.Event()          # set after every put; loop points it at mailwatch.arrived


def _new_job_id() -> str:
    """j<n>, counting on from the highest log already in RUNS_DIR, so a restart
    never overwrites an earlier run's log. Call with _jobs_lock held."""
    global _next_job
    if not _next_job:
        try:
            seen = [int(m.group(1)) for p in RUNS_DIR.glob("j*.log")
                    if (m := re.fullmatch(r"j(\d+)\.log", p.name))]
        except OSError:
            seen = []
        _next_job = max(seen, default=0)
    _next_job += 1
    return f"j{_next_job}"


def _cut(text: str, job_id: str) -> str:
    """Head and tail of ``text`` in MAX_SCRIPT_OUTPUT characters, marker
    included: the start-up error and the final answer both survive."""
    text = text.replace("\r\n", "\n").strip()
    if len(text) <= MAX_SCRIPT_OUTPUT:
        return text
    marker = f"\n[... {len(text):,} characters in all, the middle cut; full log {job_id}.log ...]\n"
    head = min(SCRIPT_HEAD_CHARS, MAX_SCRIPT_OUTPUT // 2)
    tail = max(MAX_SCRIPT_OUTPUT - head - len(marker), 0)
    return text[:head] + marker + (text[-tail:] if tail else "")


class Job:
    """One script run. Status is "running", "done", "stopped" (stop_script) or
    "timed out" (SCRIPT_MAX_S). Output goes to ``log`` as it arrives."""

    def __init__(self, job_id: str, proc: subprocess.Popen, skill: str, script: str,
                 log: Path, max_s: float, notify: bool, stats: bool = True) -> None:
        self.id, self.proc, self.skill, self.script = job_id, proc, skill, script
        self.log, self.max_s, self.notify, self.stats = log, max_s, notify, stats
        self.started = time.monotonic()
        self.ended: float | None = None
        self.status = "running"
        self.exit_code: int | None = None
        self.done = threading.Event()
        self.backgrounded = False     # its first result said "still running"
        self.reported = False         # its end has been told to the model
        self._seen = 0                # log bytes already handed back
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, name=f"job-{job_id}-out", daemon=True)
        self._reader.start()
        threading.Thread(target=self._watch, name=f"job-{job_id}", daemon=True).start()

    @property
    def elapsed(self) -> float:
        return (self.ended or time.monotonic()) - self.started

    def _read(self) -> None:
        try:
            with self.log.open("ab") as f:
                while chunk := self.proc.stdout.read1(65536):
                    f.write(chunk)
                    f.flush()
        except (OSError, ValueError) as e:
            ui.warn_once(f"job-log-{self.id}", f"script log {self.id}: {e}")

    def _watch(self) -> None:
        try:
            self.proc.wait(timeout=max(self.max_s, 0.0))
        except subprocess.TimeoutExpired:
            with self._lock:
                if self.status == "running":
                    self.status = "timed out"
            _kill_tree(self.proc)
            self.proc.wait()
        self._reader.join(timeout=2.0)  # a grandchild holding the pipe can't hold us up
        with self._lock:
            self.exit_code = self.proc.returncode
            if self.status == "running":
                self.status = "done"
            self.ended = time.monotonic()
        result = {"done": "success" if self.exit_code == 0 else "failure",
                  "timed out": "timeout"}.get(self.status, self.status)
        if result in ("failure", "timeout"):
            counters.bump(counters.SKILL_RUN_FAIL)
        audit("EXEC", self.skill, self.script, result, self.exit_code, self.proc.pid, self.id)
        if self.stats and result in ("success", "failure", "timeout"):
            _record_run(self.skill, result == "success")   # a stop is neither
        with self._lock:   # against job_report deciding it went to the background
            self.done.set()
            tell = self.notify and self.backgrounded
        if tell:
            finished.put(self)
            job_done.set()     # after the put, so a clear-then-get can't miss it

    def take_output(self) -> str:
        """Output not handed back yet, cut to MAX_SCRIPT_OUTPUT."""
        with self._lock:
            try:
                with self.log.open("rb") as f:
                    f.seek(self._seen)
                    data = f.read()
            except OSError:
                data = b""
            self._seen += len(data)
        return _cut(data.decode("utf-8", errors="replace"), self.id)

    def stop(self) -> bool:
        """End it and its child processes. False if it had already ended."""
        with self._lock:
            if self.status != "running":
                return False
            self.status = "stopped"
        _kill_tree(self.proc)
        self.done.wait(timeout=10.0)
        return True

    def summary(self) -> str:
        """How it ended (or that it hasn't), in words. Marks the end as told."""
        took = f"{self.elapsed:.0f}s"
        if self.status == "running":
            return f"Job {self.id} ({self.script}) is still running ({took} so far)."
        self.reported = True
        if self.status == "timed out":
            return (f"{self.script} ran past the {self.max_s:g}-second limit, so I stopped it "
                    f"(job {self.id}).")
        if self.status == "stopped":
            return f"Stopped job {self.id} ({self.script}) after {took}."
        if self.exit_code == 0:
            return f"Job {self.id} ({self.script}) finished after {took}."
        return f"Job {self.id} ({self.script}) failed with exit code {self.exit_code} after {took}."


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a script and everything it started. proc.kill() alone would leave
    its children. Never raises."""
    if proc.poll() is not None and os.name == "nt":
        return  # taskkill /T needs the parent alive to find the children
    try:
        if os.name == "nt":
            r = subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW, timeout=15)
            if r.returncode == 0:
                return
        else:
            # POSIX: the job leads its own process group (start_new_session).
            os.killpg(proc.pid, signal.SIGKILL)
            return
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def start_job(argv: list[str], *, cwd: Path, skill: str, script: str,
              env: dict[str, str] | None = None, max_s: float | None = None,
              notify: bool = True, stats: bool = True) -> Job:
    """Start ``argv`` as a job. No approval check: callers gate it. ``env``
    defaults to _script_env(), ``max_s`` to SCRIPT_MAX_S. ``notify`` queues the
    job on ``finished`` when it ends, if job_report sent it to the background.
    ``stats`` counts its end as a pass or fail of ``skill`` (off for tests).
    Raises SkillsError if it can't start."""
    env = _script_env() if env is None else env
    max_s = SCRIPT_MAX_S if max_s is None else max_s
    with _jobs_lock:
        job_id = _new_job_id()
        try:
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            log = RUNS_DIR / f"{job_id}.log"
            log.write_bytes(b"")
        except OSError as e:
            raise SkillsError(f"I couldn't open a log for {script}: {e.strerror or e}") from None
        counters.bump(counters.SKILL_RUNS)
        try:
            proc = subprocess.Popen(
                argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=_NO_WINDOW, start_new_session=os.name != "nt")
        except OSError as e:
            counters.bump(counters.SKILL_RUN_FAIL)
            audit("EXEC", skill, script, "failure", job_id=job_id)
            if stats:
                _record_run(skill, False)
            raise SkillsError(f"I couldn't start {script}: {e.strerror or e}") from None
        job = Job(job_id, proc, skill, script, log, max_s, notify, stats)
        _jobs[job_id] = job
        old = [j for j in _jobs.values() if j.done.is_set()][:-MAX_KEPT_JOBS]
        for j in old:
            del _jobs[j.id]
    return job


def get_job(raw: Any) -> Job:
    """A job by id: "j3", "J3", "3" and "job 3" all work."""
    m = re.search(r"\d+", str(raw or ""))
    key = f"j{int(m.group())}" if m else ""
    with _jobs_lock:
        job = _jobs.get(key)
        have = ", ".join(_jobs) or "none"
    if job is None:
        raise SkillsError(f"I don't have a script job called {raw!r} (I have: {have})")
    return job


def job_report(job: Job, wait_s: float | None = None) -> str:
    """Wait up to ``wait_s`` (SCRIPT_WAIT_S by default) for the job, then say
    how it stands with the output not handed back yet."""
    job.done.wait(SCRIPT_WAIT_S if wait_s is None else max(wait_s, 0.0))
    with job._lock:
        if not job.done.is_set():
            job.backgrounded = True
    if job.backgrounded and not job.done.is_set():
        out = job.take_output()
        return (f"{job.script} is still running after {job.elapsed:.0f}s, as job {job.id}. "
                f"I'll be told when it ends; check_script or stop_script take the job id. "
                f"Output so far:\n{out or '(none yet)'}")
    out = job.take_output()
    if job.status == "done" and job.exit_code == 0 and not job.backgrounded:
        job.reported = True
        return out or f"{job.script} finished with no output."
    return job.summary() + (f" Output:\n{out}" if out else " No output.")


def check_script(job: Any) -> str:
    """How a job stands, plus anything it printed since the last look."""
    j = get_job(job)
    if not j.done.is_set():
        out = j.take_output()
        return j.summary() + (f" New output:\n{out}" if out else " No new output.")
    return job_report(j, 0)


def stop_script(job: Any) -> str:
    """End a job and its child processes."""
    j = get_job(job)
    if not j.stop():
        return "It had already ended. " + job_report(j, 0)
    out = j.take_output()
    return j.summary() + (f" Its last output:\n{out}" if out else "")


def take_finished() -> list[str]:
    """Notes for background jobs that ended and haven't been told yet. Each is
    handed out once; jobs whose result came straight back are dropped."""
    notes = []
    while True:
        try:
            j = finished.get_nowait()
        except Empty:
            return notes
        if j.backgrounded and not j.reported:
            out = j.take_output()
            notes.append(j.summary() + (f" Output:\n{out}" if out else " No output."))


def run_script(skill: Any, script: Any, args: Any = None) -> str:
    """Run ``Skills/<skill>/scripts/<script>`` and return what it printed.

    Waits up to SCRIPT_WAIT_S: a script done by then returns its output (and
    its exit code, if not 0); one still running returns a job id and its output
    so far, and goes on in the background until SCRIPT_MAX_S.
    """
    s, fname, path = _resolve_script(skill, script)
    argv = _clean_args(args)

    key = _script_key(s.name, fname)
    digest = _digest(path)
    with _approval_lock:
        once = _approved_once.pop(key, None)
    if not digest or not (once == digest or _load_allowlist().get(key) == digest):
        audit("EXEC", s.name, fname, "denied")
        if once or _load_allowlist().get(key):
            raise SkillsError(f"{fname} has changed since my friend okayed it, so I need a new okay")
        raise SkillsError(f"I need my friend's okay before running {fname}, and I don't have it")

    env = _script_env()
    try:
        cmd = _interpreter(fname, env)
    except SkillsError:
        audit("EXEC", s.name, fname, "failure")
        raise
    job = start_job([*cmd, str(path), *argv], cwd=s.dir, skill=s.name, script=fname, env=env)
    return job_report(job)


if __name__ == "__main__":
    for sk in scan():
        ui.event(sk.name, detail=sk.description)
    ui.block(prompt_block() or "(no skills)")
