"""Milo's skills: OpenClaw-style knowledge + scripts he writes for himself.

A skill is a folder on the desktop, ``Skills/<name>/``, holding a ``SKILL.md``
(a ``---`` frontmatter block with ``name`` and ``description``, then markdown
steps) and optionally ``scripts/*.py``. Only the name and description go into
the system prompt; the body is read on demand with the ``read_skill`` tool,
the way OpenClaw keeps a big catalog cheap. The folder is rescanned every turn,
so a skill Milo just wrote, or one edited in Notepad, is live on the next turn
with no reload step.

``write`` is ungated and keeps one ``.prev`` copy of whatever it replaces, so
``undo`` can put it back. Scripts can be Python, Bash, or Node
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
  max_s=None, notify=True)`` starts ``argv`` with no shell. ``env`` defaults to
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
write, or delete anything that user can, and reach the network. ``.prev``
undoes the skill files, not what a script did.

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
PREV = ".prev"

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

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ALLOWLIST_FILE = DATA_DIR / "script_allowlist.json"   # {"Skills/x/scripts/y.py": "<sha256>"}
AUDIT_LOG = DATA_DIR / "script_audit.log"             # append-only, tab-separated
RUNS_DIR = DATA_DIR / "script_runs"                   # <job>.log: each run's full output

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
    has_prev: bool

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


def render(name: str, description: str, body: str) -> str:
    desc = " ".join(description.split()).replace('"', "'")
    return f'---\nname: {name}\ndescription: "{desc}"\n---\n\n{body.strip()}\n'


# --------------------------------------------------------------------------
# Scan + prompt
# --------------------------------------------------------------------------

def scan() -> list[Skill]:
    """Every usable skill, sorted by name. Never raises: a broken skill is
    skipped with one warning, and a missing folder is just no skills."""
    try:
        base = root()
        if not base.is_dir() or _is_link(base):
            return []
        dirs = sorted(p for p in base.iterdir() if p.is_dir() and not _is_link(p))
    except (OSError, docs.DocsError):
        return []

    found: list[Skill] = []
    for d in dirs:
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
        has_prev = (d / (SKILL_FILE + PREV)).exists() or bool(_script_prevs(sdir))
        # The folder name is the skill's name: it's what read_skill takes and
        # what write_skill creates, so a frontmatter name can't disagree with it.
        found.append(Skill(d.name, desc, d, scripts, has_prev))
        if len(found) >= MAX_SKILLS:
            break
    return found


def prompt_block(skills: list[Skill] | None = None) -> str:
    """The list injected into the system prompt, or "" with no skills.

    Over MAX_PROMPT_CHARS it degrades the way OpenClaw's does: descriptions go
    first, then names, so every skill stays reachable as long as one fits.
    """
    skills = scan() if skills is None else skills
    if not skills:
        return ""

    def _desc(s: Skill) -> str:
        d = s.description
        if len(d) > MAX_DESC_CHARS:
            d = d[:MAX_DESC_CHARS - 1].rstrip() + "…"
        return d + (" (has a script)" if s.scripts else "")

    full = "\n".join([PROMPT_HEADER] + [f"- {s.name}: {_desc(s)}" for s in skills])
    if len(full) <= MAX_PROMPT_CHARS:
        return full

    head = PROMPT_HEADER + "\n"
    names: list[str] = []
    for i, s in enumerate(skills):
        more = f" (and {len(skills) - i} more, too many to list)"
        if len(head) + len(", ".join(names + [s.name])) + len(more) > MAX_PROMPT_CHARS:
            return head + ", ".join(names) + more
        names.append(s.name)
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
    have = ", ".join(s.name for s in skills) or "none yet"
    raise SkillsError(f"I don't have a skill called {name!r} (I have: {have})")


# --------------------------------------------------------------------------
# Read / write / undo
# --------------------------------------------------------------------------

def read(name: Any) -> str:
    """A skill's body, ready for the model: ``{baseDir}`` resolved to the
    skill's folder (relative to the desktop, so read_file paths just work)
    and its scripts listed."""
    s = find(name)
    text, _ = docs.read_doc(f"{s.rel}/{SKILL_FILE}")
    _, body = parse(text)
    body = body.replace("{baseDir}", s.rel)
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS] + "\n\n[Cut off - this skill is longer than I can read at once.]"
    if s.scripts:
        body += "\n\nScripts I can run with run_script: " + ", ".join(s.scripts)
    return f"Skill {s.name}: {s.description}\n\n{body}"


@dataclass(frozen=True)
class WriteResult:
    name: str
    rel: str
    created: bool
    backed_up: tuple[str, ...]
    scripts: tuple[str, ...]


def write(name: Any, description: Any, body: Any,
          scripts: dict[str, Any] | None = None) -> WriteResult:
    """Create or replace a skill. Everything is validated before anything is
    written, so a bad script never leaves a half-updated skill. A replaced
    SKILL.md or script is kept as ``<file>.prev`` (one level of undo)."""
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
    if scripts:
        if not isinstance(scripts, dict):
            raise SkillsError("scripts must be a mapping of file name to source")
        if len(scripts) > MAX_SCRIPTS_PER_WRITE:
            raise SkillsError(f"at most {MAX_SCRIPTS_PER_WRITE} scripts at once")
        for raw, src in scripts.items():
            fname = _script_name(raw)
            # LF only: Bash chokes on CRLF ("$'\r': command not found").
            src = str(src or "").replace("\r\n", "\n")
            if not src.strip():
                raise SkillsError(f"{fname} is empty")
            if len(src) > MAX_SCRIPT_CHARS:
                raise SkillsError(f"{fname} is too long - keep it under {MAX_SCRIPT_CHARS} characters")
            if fname.endswith(".py"):   # the one runtime we can syntax-check in-process
                try:
                    compile(src, fname, "exec")
                except SyntaxError as e:
                    raise SkillsError(f"{fname} has a syntax error on line {e.lineno}: {e.msg}") from None
            planned[fname] = src

    d = _skill_dir(name)
    created = not (d / SKILL_FILE).exists()
    backed: list[str] = []
    try:
        d.mkdir(parents=True, exist_ok=True)
        if _backup(d / SKILL_FILE):
            backed.append(SKILL_FILE)
        (d / SKILL_FILE).write_text(render(name, desc, text), encoding="utf-8")
        if planned:
            sdir = d / SCRIPTS_DIR
            sdir.mkdir(exist_ok=True)
            for fname, src in planned.items():
                # New code, so his friend okays it again. Unconditional (a file
                # deleted by hand could have left a stale entry for this name),
                # and first: if the allowlist can't be updated, nothing is written.
                forget(_script_key(name, fname))
                if _backup(sdir / fname):
                    backed.append(f"{SCRIPTS_DIR}/{fname}")
                # Bytes, so Windows text mode can't turn the LFs back into CRLF.
                (sdir / fname).write_bytes(src.encode("utf-8"))
                audit("CREATE", name, fname, "success")
    except OSError as e:
        raise SkillsError(f"I couldn't save that skill: {e.strerror or e}") from None
    return WriteResult(name, f"{SKILLS_REL}/{name}", created, tuple(backed), tuple(planned))


def _backup(path: Path) -> bool:
    if not path.exists():
        return False
    os.replace(path, path.with_name(path.name + PREV))
    return True


def undo(name: Any) -> list[str]:
    """Swap every ``.prev`` back in. Swapping (rather than restoring) means a
    second undo redoes. Scripts that had no earlier version are left as is."""
    s = find(name)
    pairs = [(s.dir / SKILL_FILE, s.dir / (SKILL_FILE + PREV))]
    sdir = s.dir / SCRIPTS_DIR
    pairs += [(p.with_name(p.name[:-len(PREV)]), p) for p in _script_prevs(sdir)]
    swapped: list[str] = []
    try:
        for cur, prev in pairs:
            if not prev.exists():
                continue
            if cur.parent == sdir:
                forget(_script_key(s.name, cur.name))   # different code now
            if cur.exists():
                tmp = cur.with_name(cur.name + ".swap")
                os.replace(cur, tmp)
                os.replace(prev, cur)
                os.replace(tmp, prev)
            else:
                os.replace(prev, cur)
            swapped.append(docs.rel_path(cur).removeprefix(s.rel + "/"))
    except OSError as e:
        raise SkillsError(f"I couldn't put that back: {e.strerror or e}") from None
    if not swapped:
        raise SkillsError(f"there's no earlier version of {s.name} to go back to")
    return swapped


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
                 log: Path, max_s: float, notify: bool) -> None:
        self.id, self.proc, self.skill, self.script = job_id, proc, skill, script
        self.log, self.max_s, self.notify = log, max_s, notify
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
              notify: bool = True) -> Job:
    """Start ``argv`` as a job. No approval check: callers gate it. ``env``
    defaults to _script_env(), ``max_s`` to SCRIPT_MAX_S. ``notify`` queues the
    job on ``finished`` when it ends, if job_report sent it to the background.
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
            raise SkillsError(f"I couldn't start {script}: {e.strerror or e}") from None
        job = Job(job_id, proc, skill, script, log, max_s, notify)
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
