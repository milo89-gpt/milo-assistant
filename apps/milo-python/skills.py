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
keys, and a timeout. **Running one needs his friend's okay**: ``run_script``
refuses unless the script is on the persisted allowlist
(``data/script_allowlist.json``) or was approved once via ``approve``. The
asking itself happens in ``loop._confirm_script``, which owns the mic and the
keyboard; the refusal lives here, so no caller can skip it. Rewriting or
undoing a script drops its allowlist entry. Every script written and every run
(or refusal) is appended to ``data/script_audit.log``.

An approved script is still his code running as the Windows user: it can read,
write, or delete anything that user can, and reach the network. ``.prev``
undoes the skill files, not what a script did.

Imports only ``docs``, ``ui`` and ``counters`` -- every path goes through
``docs.resolve_in_dir``, the one containment chokepoint.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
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
SCRIPT_TIMEOUT_S = 30
MAX_SCRIPT_OUTPUT = 4000
MAX_SCRIPT_ARGS = 10
MAX_ARG_CHARS = 200

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ALLOWLIST_FILE = DATA_DIR / "script_allowlist.json"   # {"Skills/x/scripts/y.py": true}
AUDIT_LOG = DATA_DIR / "script_audit.log"             # append-only, tab-separated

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
_approved_once: set[str] = set()   # consumed by the next run of that script


class Pending(NamedTuple):
    """A script that needs his friend's okay before it runs."""
    key: str      # allowlist key, e.g. "Skills/word-count/scripts/count.py"
    skill: str
    script: str   # file name


def _script_key(skill_name: str, fname: str) -> str:
    return f"{SKILLS_REL}/{skill_name}/{SCRIPTS_DIR}/{fname}"


def _load_allowlist() -> dict[str, bool]:
    try:
        data = json.loads(ALLOWLIST_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        # Unreadable means nothing is pre-approved: fail closed, ask every time.
        ui.warn_once("script-allowlist", f"script allowlist unreadable, asking every time: {e}")
        return {}
    return {k: True for k, v in data.items() if v is True} if isinstance(data, dict) else {}


def _save_allowlist(entries: dict[str, bool]) -> None:
    """Raises OSError: a failed forget() has to stop the write that needed it."""
    ALLOWLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ALLOWLIST_FILE.with_name(ALLOWLIST_FILE.name + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(entries.items())), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, ALLOWLIST_FILE)


def is_allowed(key: str) -> bool:
    return _load_allowlist().get(key) is True


def approve(key: str, *, always: bool = False) -> None:
    """His friend said yes. ``always`` persists it; otherwise it covers one run."""
    with _approval_lock:
        if always:
            entries = _load_allowlist()
            entries[key] = True
            try:
                _save_allowlist(entries)
            except OSError as e:
                ui.warn(f"couldn't save the script allowlist, so it's a one-time yes: {e}")
        _approved_once.add(key)


def forget(key: str) -> None:
    """Drop a script's approvals, standing and one-shot. Raises OSError if the
    allowlist can't be rewritten."""
    with _approval_lock:
        _approved_once.discard(key)
        entries = _load_allowlist()
        if entries.pop(key, None) is not None:
            _save_allowlist(entries)


def audit(action: str, skill_name: str, script: str, result: str,
          exit_code: int | None = None, pid: int | None = None) -> None:
    """One tab-separated line in data/script_audit.log. Never raises."""
    fields = (time.strftime("%Y-%m-%dT%H:%M:%S"), action, skill_name, script, result,
              "-" if exit_code is None else str(exit_code), "-" if pid is None else str(pid))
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
    with _approval_lock:
        if key in _approved_once:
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


# --- running ----------------------------------------------------------------

_active_scripts: dict[int, dict[str, Any]] = {}
_scripts_lock = threading.Lock()

def run_script(skill: Any, script: Any, args: Any = None) -> str:
    """Run ``Skills/<skill>/scripts/<script>`` in the background.
    
    Returns a message that the script has started. Output is captured in the 
    background and appended to the system prompt.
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
    with _approval_lock:
        once = key in _approved_once
        _approved_once.discard(key)
    if not (once or is_allowed(key)):
        audit("EXEC", s.name, fname, "denied")
        raise SkillsError(f"I need my friend's okay before running {fname}, and I don't have it")

    env = _script_env()
    try:
        cmd = _interpreter(fname, env)
    except SkillsError:
        audit("EXEC", s.name, fname, "failure")
        raise
    counters.bump(counters.SKILL_RUNS)
    try:
        proc = subprocess.Popen(
            [*cmd, str(path), *argv],
            cwd=str(s.dir), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
    except OSError as e:
        counters.bump(counters.SKILL_RUN_FAIL)
        audit("EXEC", s.name, fname, "failure")
        raise SkillsError(f"I couldn't start {fname}: {e.strerror or e}") from None
    
    with _scripts_lock:
        _active_scripts[proc.pid] = {
            "proc": proc,
            "name": fname,
            "skill": s.name,
            "output": [],
            "finished": False,
            "exit_code": None
        }

    def monitor():
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                with _scripts_lock:
                    _active_scripts[proc.pid]["output"].append(line)
                    if len(_active_scripts[proc.pid]["output"]) > 50:
                        _active_scripts[proc.pid]["output"].pop(0)
        except Exception:
            pass
        finally:
            proc.wait()  # stdout EOF can land before the process has exited
            with _scripts_lock:
                _active_scripts[proc.pid]["finished"] = True
                _active_scripts[proc.pid]["exit_code"] = proc.returncode
                audit("EXEC", s.name, fname, "success" if proc.returncode == 0 else "failure",
                      proc.returncode, proc.pid)

    threading.Thread(target=monitor, daemon=True).start()
    return f"Started {fname} in the background."

def get_active_scripts_status() -> str:
    """Returns a summary of running scripts and their tail output."""
    with _scripts_lock:
        if not _active_scripts:
            return ""
        
        lines = ["Background Scripts:"]
        finished_pids = []
        for pid, info in _active_scripts.items():
            status = "Done" if info["finished"] else "Running"
            exit_info = f" (exit {info['exit_code']})" if info["finished"] else ""
            tail = "".join(info["output"][-10:]) # Last 10 lines
            lines.append(f"- {info['skill']}/{info['name']}: {status}{exit_info}\n  Output: {tail.strip() or '(no output)'}")
            if info["finished"]:
                finished_pids.append(pid)
        
        for pid in finished_pids:
            del _active_scripts[pid]
            
        return "\n".join(lines)


if __name__ == "__main__":
    for sk in scan():
        ui.event(sk.name, detail=sk.description)
    ui.block(prompt_block() or "(no skills)")
