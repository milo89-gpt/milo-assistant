"""Addons: skills someone else made, installed and taken off in one go.

Idea credit: u/fireburgerfries on Reddit ("for people to create small
mods/addons or for others to use those").

An addon is skills plus a label. It is a folder or a ``.zip`` holding one or
more skill folders (``<name>/SKILL.md`` and ``scripts/``) and, optionally, an
``ADDON.md`` whose frontmatter gives ``name``, ``description``, ``version`` and
``author``. A single skill folder on its own (``SKILL.md`` at the top) is a
one-skill addon named after it. Nothing new runs inside Milo: once installed,
an addon's skills are ordinary skills in ``Skills/``.

* ``install(path)`` unpacks into a scratch folder, checks **every** skill with
  the same rules as ``write_skill`` (``skills._plan_write``) before writing
  any, refuses a name that's already taken, then writes each through
  ``skills.write``, so each gets ``.history``, an audit line, and no script
  approval. Installing is never an okay to run: the first run of an installed
  script asks, like any script he writes.
* ``remove(name)`` moves the addon's skills to ``Skills/.removed/<name>-<time>/``
  (not a delete, so they can be put back by hand) and drops their approvals.
* ``installed()`` reads ``data/addons.json``: name, version, author, source,
  skills and when each went in.
* ``pack(skill_names, name=None, version="1")`` is the other half: it writes
  ``Addons/<name>-<version>.zip`` on the desktop holding ``ADDON.md`` and each
  skill's ``SKILL.md`` and ``scripts/`` (never ``.history``, ``.prev``, stats or
  approvals), ready for another Milo's ``install``. The author is
  ``MILO_ADDON_AUTHOR`` from ``.env``, default ``Milo``.

These are typed commands (``/addons``), not tools: Milo can't install an
addon himself from an email or a web page.

Imports only ``skills``, ``docs`` and ``ui``, so its smoke runs on stdlib alone.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import docs
import skills
import ui

ADDON_FILE = "ADDON.md"
ADDONS_OUT_REL = "Addons"                      # on the desktop: zips made by pack()
DEFAULT_AUTHOR = "Milo"                        # MILO_ADDON_AUTHOR overrides it
REMOVED_REL = f"{skills.SKILLS_REL}/.removed"   # skipped by skills.scan (no SKILL.md)
REGISTRY = skills.DATA_DIR / "addons.json"      # {name: {version, author, source, skills, installed}}

MAX_ADDON_FILES = 200           # files in one addon, zip or folder
MAX_ADDON_BYTES = 2_000_000     # unpacked, all files together
MAX_ADDON_SKILLS = 20           # skills in one addon


class AddonError(RuntimeError):
    """Anything /addons should print as one sentence."""


@dataclass
class Plan:
    """An addon checked and ready to write: nothing has touched Skills/ yet."""
    name: str
    version: str
    author: str
    description: str
    source: str
    skills: list[tuple[str, str, str, dict[str, str], tuple[str, ...]]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)   # files that aren't SKILL.md or a script


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

def installed() -> dict[str, dict]:
    """Every installed addon by name. Never raises."""
    try:
        data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        ui.warn_once("addons-registry", f"addon list unreadable: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict[str, dict]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_name(REGISTRY.name + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, REGISTRY)


def addon_of(skill_name: str) -> str:
    """The addon a skill came from, or "" for one of his own."""
    for name, entry in installed().items():
        if skill_name in (entry.get("skills") or []):
            return name
    return ""


# --------------------------------------------------------------------------
# Unpacking
# --------------------------------------------------------------------------

def _source(raw: Any) -> Path:
    """The path his friend typed: absolute anywhere, or relative to the desktop."""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        raise AddonError("which addon? give me the path to a .zip or a folder")
    p = Path(text).expanduser()
    if not p.is_absolute():
        try:
            p = docs.resolve_in_dir(text)
        except docs.DocsError as e:
            raise AddonError(str(e)) from None
    if not p.exists():
        raise AddonError(f"I can't find {text}")
    return p


def _safe_member(name: str) -> PurePosixPath:
    """A zip member's path, refused if it climbs out or is absolute."""
    clean = name.replace("\\", "/")
    p = PurePosixPath(clean)
    if (clean.startswith("/") or ".." in p.parts
            or (p.parts and ":" in p.parts[0])):
        raise AddonError(f"that zip has a path I won't unpack: {name}")
    return p


def _unzip(src: Path, dest: Path) -> None:
    try:
        zf = zipfile.ZipFile(src)
    except (zipfile.BadZipFile, OSError) as e:
        raise AddonError(f"{src.name} isn't a zip I can open: {e}") from None
    with zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > MAX_ADDON_FILES:
            raise AddonError(f"that zip has {len(members)} files - an addon is at most {MAX_ADDON_FILES}")
        if sum(m.file_size for m in members) > MAX_ADDON_BYTES:
            raise AddonError(f"that zip unpacks to more than {MAX_ADDON_BYTES:,} bytes")
        for m in zf.infolist():
            rel = _safe_member(m.filename)
            if stat.S_ISLNK(m.external_attr >> 16):
                raise AddonError(f"that zip holds a link, which I won't unpack: {m.filename}")
            if m.is_dir() or not rel.parts:
                continue
            out = dest.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as fin:
                data = fin.read(MAX_ADDON_BYTES + 1)
            if len(data) > MAX_ADDON_BYTES:
                raise AddonError(f"{m.filename} is too big for an addon")
            out.write_bytes(data)


def _copy_folder(src: Path, dest: Path) -> None:
    count = size = 0
    for p in sorted(src.rglob("*")):
        if p.is_symlink() or skills._is_link(p):
            raise AddonError(f"that folder holds a link, which I won't copy: {p.name}")
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if any(part.startswith(".") for part in rel.parts) or p.name.endswith(skills.PREV):
            continue   # .history, .prev, .git: his own trail, not part of what was shared
        count += 1
        size += p.stat().st_size
        if count > MAX_ADDON_FILES:
            raise AddonError(f"that folder has more than {MAX_ADDON_FILES} files")
        if size > MAX_ADDON_BYTES:
            raise AddonError(f"that folder holds more than {MAX_ADDON_BYTES:,} bytes")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out)


def _root(base: Path) -> Path:
    """Where the addon starts: zips often wrap everything in one folder."""
    here = base
    while True:
        if (here / ADDON_FILE).is_file() or (here / skills.SKILL_FILE).is_file():
            return here
        kids = [p for p in here.iterdir() if not p.name.startswith((".", "__MACOSX"))]
        # Unwrap one folder, but not a skill folder: "seeds/plant/SKILL.md"
        # is the addon "seeds" holding the skill "plant".
        if len(kids) == 1 and kids[0].is_dir() and not (kids[0] / skills.SKILL_FILE).is_file():
            here = kids[0]
            continue
        return here


def _read_md(p: Path) -> tuple[dict[str, str], str]:
    try:
        return skills.parse(docs._decode(p.read_bytes()[:64_000], p.name))
    except (OSError, docs.DocsError) as e:
        raise AddonError(f"I can't read {p.name}: {e}") from None


# --------------------------------------------------------------------------
# Plan, install, remove
# --------------------------------------------------------------------------

def _plan_skill(d: Path, name_hint: str, plan: Plan) -> None:
    meta, body = _read_md(d / skills.SKILL_FILE)
    scripts: dict[str, str] = {}
    sdir = d / skills.SCRIPTS_DIR
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(d).as_posix()
        if rel == skills.SKILL_FILE:
            continue
        if p.parent == sdir and p.suffix.lower() in skills.INTERPRETERS:
            try:
                scripts[p.name] = docs._decode(p.read_bytes(), p.name)
            except (OSError, docs.DocsError) as e:
                raise AddonError(f"I can't read {name_hint}/{rel}: {e}") from None
        else:
            plan.skipped.append(f"{name_hint}/{rel}")
    try:
        name, desc, text, planned = skills._plan_write(name_hint, meta.get("description"),
                                                       body, scripts)
    except (skills.SkillsError, docs.DocsError) as e:
        raise AddonError(f"skill {name_hint}: {e}") from None
    plan.skills.append((name, desc, text, planned, skills._when_phrases(meta.get("when"))))


def plan(path: Any) -> tuple[Plan, tempfile.TemporaryDirectory]:
    """Unpack and check an addon without touching Skills/. The caller keeps
    the temp dir alive until it's done with the plan."""
    src = _source(path)
    tmp = tempfile.TemporaryDirectory(prefix="milo-addon-")
    try:
        work = Path(tmp.name)
        if src.is_file():
            if src.suffix.lower() != ".zip":
                raise AddonError(f"{src.name} isn't a .zip or a folder")
            _unzip(src, work)
            fallback = src.stem
        else:
            _copy_folder(src, work)
            fallback = src.name
        root = _root(work)
        if root != work:
            fallback = root.name
        meta, _ = _read_md(root / ADDON_FILE) if (root / ADDON_FILE).is_file() else ({}, "")
        try:
            name = skills.clean_name(meta.get("name") or fallback)
        except skills.SkillsError as e:
            raise AddonError(f"that addon's name won't do: {e}") from None
        p = Plan(name=name, version=(meta.get("version") or "1")[:20],
                 author=" ".join((meta.get("author") or "unknown").split())[:60],
                 description=" ".join((meta.get("description") or "").split())[:300],
                 source=str(src))
        if (root / skills.SKILL_FILE).is_file():
            _plan_skill(root, fallback if not meta.get("name") else name, p)
        else:
            for d in sorted(x for x in root.iterdir() if x.is_dir()):
                if (d / skills.SKILL_FILE).is_file():
                    _plan_skill(d, d.name, p)
                elif not d.name.startswith("."):
                    p.skipped.append(f"{d.name}/")
            for f in sorted(x for x in root.iterdir() if x.is_file() and x.name != ADDON_FILE):
                p.skipped.append(f.name)
        if not p.skills:
            raise AddonError("I found no skills in that addon (each one is a folder with a SKILL.md)")
        if len(p.skills) > MAX_ADDON_SKILLS:
            raise AddonError(f"that addon has {len(p.skills)} skills - at most {MAX_ADDON_SKILLS}")
        names = [s[0] for s in p.skills]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise AddonError(f"that addon has two skills called {', '.join(dupes)}")
        return p, tmp
    except BaseException:
        tmp.cleanup()
        raise


def _clashes(p: Plan) -> list[str]:
    try:
        base = skills.root()
    except docs.DocsError as e:
        raise AddonError(str(e)) from None
    return [s[0] for s in p.skills if (base / s[0]).exists()]


def install(path: Any) -> str:
    """Install an addon. Everything is checked before anything is written.
    Returns one sentence for /addons."""
    p, tmp = plan(path)
    with tmp:
        reg = installed()
        if p.name in reg:
            raise AddonError(f"an addon called {p.name} is already installed - "
                             f"/addons remove {p.name} first")
        clash = _clashes(p)
        if clash:
            raise AddonError(f"I already have a skill called {', '.join(clash)}, so I installed "
                             "nothing (I never overwrite a skill)")
        written: list[str] = []
        try:
            for name, desc, text, planned, when in p.skills:
                skills.write(name, desc, text, planned, when=when)
                skills.audit("INSTALL", name, "-", p.name)
                written.append(name)
        except (skills.SkillsError, docs.DocsError) as e:
            if written:
                _move_out(p.name, written)
            raise AddonError(f"installing stopped at a skill: {e} (nothing stayed installed)") from None
        reg[p.name] = {"version": p.version, "author": p.author, "description": p.description,
                       "source": p.source, "skills": written,
                       "installed": time.strftime("%Y-%m-%dT%H:%M:%S")}
        try:
            _save(reg)
        except OSError as e:
            raise AddonError(f"the skills are in, but I couldn't save the addon list: {e}") from None
    has_scripts = any(s[3] for s in p.skills)
    out = (f"installed {p.name} {p.version} by {p.author}: {', '.join(written)}"
           + (". Its scripts still need my friend's okay the first time they run" if has_scripts else ""))
    if p.skipped:
        out += f". Skipped (not a skill or a script): {', '.join(p.skipped[:8])}"
        if len(p.skipped) > 8:
            out += f" and {len(p.skipped) - 8} more"
    return out


def _move_out(addon: str, names: list[str]) -> Path:
    """Move skills to Skills/.removed/<addon>-<time>/ and drop their script
    approvals and stats. Never a delete."""
    stem = f"{REMOVED_REL}/{addon}-{time.strftime('%Y%m%d-%H%M%S')}"
    dest, n = docs.resolve_in_dir(stem), 1
    while dest.exists():
        n += 1
        dest = docs.resolve_in_dir(f"{stem}-{n}")
    dest.mkdir(parents=True)
    for name in names:
        try:
            d = skills._skill_dir(name)
        except (skills.SkillsError, docs.DocsError):
            continue
        if not d.exists():
            continue
        for f in skills._list_scripts(d / skills.SCRIPTS_DIR):
            skills.forget(skills._script_key(name, f))
        shutil.move(str(d), str(dest / name))
        skills._update_stats(name, lambda e: e.clear())
        skills.audit("REMOVE", name, "-", addon)
    return dest


def remove(name: Any) -> str:
    """Take an addon off: its skills move to Skills/.removed/. One sentence."""
    key = str(name or "").strip().lower()
    reg = installed()
    if key not in reg:
        have = ", ".join(sorted(reg)) or "none"
        raise AddonError(f"no addon called {name!r} is installed (installed: {have})")
    names = [str(s) for s in (reg[key].get("skills") or [])]
    try:
        dest = _move_out(key, names)
    except (OSError, docs.DocsError) as e:
        raise AddonError(f"I couldn't move {key}'s skills out: {e}") from None
    del reg[key]
    _save(reg)
    return f"removed {key} ({', '.join(names)}); its files are in {docs.rel_path(dest)}"


def lines() -> list[str]:
    """One line per installed addon, for /addons."""
    out = []
    for name, e in sorted(installed().items()):
        out.append(f"{name} {e.get('version', '?')} by {e.get('author', 'unknown')}: "
                   f"{', '.join(e.get('skills') or []) or 'no skills'}")
    return out


# --------------------------------------------------------------------------
# Pack: his own skills into a zip someone else can install
# --------------------------------------------------------------------------

def render_addon(name: str, description: str, version: str, author: str) -> str:
    """ADDON.md: the label that install() reads."""
    def _q(v: str) -> str:
        return '"' + " ".join(v.split()).replace('"', "'") + '"'
    return (f"---\nname: {name}\ndescription: {_q(description)}\nversion: {_q(version)}\n"
            f"author: {_q(author)}\n---\n")


def _version(raw: Any) -> str:
    v = "".join(ch for ch in str(raw or "1").strip().lstrip("vV") if ch.isalnum() or ch in ".-")
    if not v:
        raise AddonError(f"{raw!r} isn't a version I can put in a file name (try 1 or 1.2)")
    return v[:20]


def pack(skill_names: Any, name: Any = None, version: Any = "1") -> str:
    """Zip some of his skills as an addon on the desktop. One sentence back."""
    raw = skill_names.split() if isinstance(skill_names, str) else list(skill_names or [])
    if not raw:
        raise AddonError("which skills? /addons pack <skill> [<skill> ...] [as <name>]")
    try:
        picked = []
        for r in raw:
            s = skills.find(r)
            if s not in picked:
                picked.append(s)
        addon = skills.clean_name(name or picked[0].name)
    except skills.SkillsError as e:
        raise AddonError(str(e)) from None
    ver = _version(version)
    author = " ".join(os.environ.get("MILO_ADDON_AUTHOR", DEFAULT_AUTHOR).split())[:60] or DEFAULT_AUTHOR
    desc = (picked[0].description if len(picked) == 1
            else "Skills: " + ", ".join(s.name for s in picked))
    try:
        out = docs.resolve_in_dir(f"{ADDONS_OUT_REL}/{addon}-{ver}.zip")
    except docs.DocsError as e:
        raise AddonError(str(e)) from None
    if out.exists():
        raise AddonError(f"{docs.rel_path(out)} is already there - pack it as a new version "
                         f"(/addons pack ... version 2) or move the old one")
    files: list[tuple[str, bytes]] = [(f"{addon}/{ADDON_FILE}",
                                       render_addon(addon, desc, ver, author).encode("utf-8"))]
    for s in picked:
        if skills._is_link(s.dir):
            raise AddonError(f"{s.name} is a link to somewhere else, so I'm leaving it out")
        try:
            files.append((f"{addon}/{s.name}/{skills.SKILL_FILE}", (s.dir / skills.SKILL_FILE).read_bytes()))
            for f in s.scripts:
                sp = s.dir / skills.SCRIPTS_DIR / f
                if skills._is_link(sp):
                    raise AddonError(f"{s.name}/{f} is a link, so I'm leaving it out")
                files.append((f"{addon}/{s.name}/{skills.SCRIPTS_DIR}/{f}", sp.read_bytes()))
        except OSError as e:
            raise AddonError(f"I couldn't read {s.name}: {e}") from None
    if sum(len(b) for _, b in files) > MAX_ADDON_BYTES or len(files) > MAX_ADDON_FILES:
        raise AddonError("that's more than one addon can hold - pack fewer skills")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for arc, data in files:
                zf.writestr(arc, data)
        os.replace(tmp, out)
    except OSError as e:
        raise AddonError(f"I couldn't write the zip: {e}") from None
    drafts = [s.name for s in picked if s.draft or s.needs_repair]
    note = f" (heads up: {', '.join(drafts)} didn't pass its last test or run)" if drafts else ""
    return (f"packed {', '.join(s.name for s in picked)} as {docs.rel_path(out)}, "
            f"version {ver} by {author}{note}")


def parse_pack_args(arg: str) -> tuple[list[str], str | None, str]:
    """"a b as house version 2" -> (["a", "b"], "house", "2")."""
    words = arg.split()
    names: list[str] = []
    name, ver = None, "1"
    i = 0
    while i < len(words):
        w = words[i].lower()
        if w == "as" and i + 1 < len(words):
            name, i = words[i + 1], i + 2
        elif w in ("version", "v") and i + 1 < len(words):
            ver, i = words[i + 1], i + 2
        else:
            names.append(words[i])
            i += 1
    return names, name, ver
