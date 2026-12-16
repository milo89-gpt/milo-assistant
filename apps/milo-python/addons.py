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

**Modpacks** are flavours: ``Modpacks/<name>.md`` on the desktop, frontmatter
``name`` and ``description``, then one addon per ``- `` line. ``modpack_use``
switches every addon skill outside the pack off (``skills.set_switched_off``,
so ``scan`` leaves them out); his own skills always stay on. ``modpack_off``
turns every addon back on. ``modpack_save`` writes what's installed now as a
pack. A zip with ``MODPACK.md`` at the top installs every addon inside it and
saves the pack file. The pack that's on is kept in ``data/modpack`` and
applied again after every install or remove.

These are typed commands (``/addons``, ``/pack``), not tools: Milo can't install an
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
MODPACKS_REL = "Modpacks"                      # on the desktop: <name>.md, one per modpack
MODPACK_FILE = "MODPACK.md"                    # at the top of a modpack zip
DEFAULT_AUTHOR = "Milo"                        # MILO_ADDON_AUTHOR overrides it
REMOVED_REL = f"{skills.SKILLS_REL}/.removed"   # skipped by skills.scan (no SKILL.md)
REGISTRY = skills.DATA_DIR / "addons.json"      # {name: {version, author, source, skills, installed}}
ACTIVE_FILE = skills.DATA_DIR / "modpack"       # the modpack that's on, one line; none: all on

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


def _unpack(path: Any) -> tuple[Path, tempfile.TemporaryDirectory, Path, str]:
    """Copy or unzip an addon (or a modpack) into a scratch folder: the source,
    the temp dir (the caller cleans it up), where it starts, and the name to
    fall back on."""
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
        return src, tmp, root, (root.name if root != work else fallback)
    except BaseException:
        tmp.cleanup()
        raise


def _plan_root(root: Path, fallback: str, source: str) -> Plan:
    """Check every skill under ``root`` without touching Skills/."""
    meta, _ = _read_md(root / ADDON_FILE) if (root / ADDON_FILE).is_file() else ({}, "")
    try:
        name = skills.clean_name(meta.get("name") or fallback)
    except skills.SkillsError as e:
        raise AddonError(f"that addon's name won't do: {e}") from None
    p = Plan(name=name, version=(meta.get("version") or "1")[:20],
             author=" ".join((meta.get("author") or "unknown").split())[:60],
             description=" ".join((meta.get("description") or "").split())[:300],
             source=source)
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
        raise AddonError(f"I found no skills in {name} (each one is a folder with a SKILL.md)")
    if len(p.skills) > MAX_ADDON_SKILLS:
        raise AddonError(f"{name} has {len(p.skills)} skills - at most {MAX_ADDON_SKILLS}")
    names = [s[0] for s in p.skills]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise AddonError(f"{name} has two skills called {', '.join(dupes)}")
    return p


def plan(path: Any) -> tuple[Plan, tempfile.TemporaryDirectory]:
    """Unpack and check an addon without touching Skills/. The caller keeps
    the temp dir alive until it's done with the plan."""
    src, tmp, root, fallback = _unpack(path)
    try:
        return _plan_root(root, fallback, str(src)), tmp
    except BaseException:
        tmp.cleanup()
        raise


def _clashes(plans: list[Plan]) -> list[str]:
    try:
        base = skills.root()
    except docs.DocsError as e:
        raise AddonError(str(e)) from None
    return [s[0] for p in plans for s in p.skills if (base / s[0]).exists()]


def _write_plans(plans: list[Plan], reg: dict[str, dict]) -> None:
    """Write every planned skill and add each addon to ``reg`` (not saved).
    A failure part way moves what was written out again."""
    done: list[tuple[str, list[str]]] = []
    try:
        for p in plans:
            written: list[str] = []
            done.append((p.name, written))
            for name, desc, text, planned, when in p.skills:
                skills.write(name, desc, text, planned, when=when)
                skills.audit("INSTALL", name, "-", p.name)
                written.append(name)
            reg[p.name] = {"version": p.version, "author": p.author, "description": p.description,
                           "source": p.source, "skills": written,
                           "installed": time.strftime("%Y-%m-%dT%H:%M:%S")}
    except (skills.SkillsError, docs.DocsError) as e:
        for addon, written in done:
            reg.pop(addon, None)
            if written:
                _move_out(addon, written)
        raise AddonError(f"installing stopped at a skill: {e} (nothing stayed installed)") from None


def install(path: Any) -> str:
    """Install an addon, or every addon in a modpack zip. Everything is
    checked before anything is written. Returns one sentence for /addons."""
    src, tmp, root, fallback = _unpack(path)
    with tmp:
        if (root / MODPACK_FILE).is_file():
            return _install_modpack(root, src)
        p = _plan_root(root, fallback, str(src))
        reg = installed()
        if p.name in reg:
            raise AddonError(f"an addon called {p.name} is already installed - "
                             f"/addons remove {p.name} first")
        clash = _clashes([p])
        if clash:
            raise AddonError(f"I already have a skill called {', '.join(clash)}, so I installed "
                             "nothing (I never overwrite a skill)")
        _write_plans([p], reg)
        written = reg[p.name]["skills"]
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
    return out + _reapply([p.name])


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
    _reapply()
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


# --------------------------------------------------------------------------
# Modpacks: a named set of addons, a flavour of Milo
# --------------------------------------------------------------------------

def render_modpack(name: str, description: str, addon_names: list[str]) -> str:
    desc = " ".join(description.split()).replace('"', "'")
    lines = "\n".join(f"- {a}" for a in addon_names) or "(no addons yet)"
    return f'---\nname: {name}\ndescription: "{desc}"\n---\n\n{lines}\n'


def _pack_file(name: Any) -> Path:
    try:
        return docs.resolve_in_dir(f"{MODPACKS_REL}/{skills.clean_name(name)}.md")
    except (skills.SkillsError, docs.DocsError) as e:
        raise AddonError(str(e)) from None


def _read_modpack(f: Path) -> dict:
    meta, body = _read_md(f)
    addons_in: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(("- ", "* ")):
            try:
                addons_in.append(skills.clean_name(line[2:].split("#", 1)[0].strip()))
            except skills.SkillsError:
                continue
    return {"description": " ".join((meta.get("description") or "").split()),
            "addons": list(dict.fromkeys(addons_in))}


def modpacks() -> dict[str, dict]:
    """Every pack file on the desktop by name. Never raises."""
    try:
        base = docs.resolve_in_dir(MODPACKS_REL)
        files = sorted(base.glob("*.md")) if base.is_dir() else []
    except (OSError, docs.DocsError):
        return {}
    out: dict[str, dict] = {}
    for f in files:
        try:
            out[skills.clean_name(f.stem)] = _read_modpack(f)
        except (AddonError, skills.SkillsError) as e:
            ui.warn_once(f"modpack-{f.name}", f"modpack {f.name}: {e}")
    return out


def active() -> str:
    """The modpack that's on, or "" when every addon is on."""
    try:
        return ACTIVE_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _off_for(pack_addons: list[str]) -> list[str]:
    keep = set(pack_addons)
    return [sk for a, e in installed().items() if a not in keep for sk in (e.get("skills") or [])]


def _reapply(added: Any = ()) -> str:
    """Apply the pack that's on again (after an install or remove). Returns a
    note for the install message when an addon just ``added`` is left off."""
    name = active()
    if not name:
        return ""
    pack = modpacks().get(name)
    if pack is None:
        return f". The {name} modpack is on but its file is gone - /pack off turns everything on"
    off = _off_for(pack["addons"])
    try:
        skills.set_switched_off(off)
    except OSError as e:
        return f". I couldn't update the switched-off list: {e}"
    left_off = [a for a in added if a not in pack["addons"]]
    return (f". The {name} modpack is on and doesn't list {', '.join(left_off)}, so it's "
            f"switched off until it's added to Modpacks/{name}.md (then /pack use {name})"
            if left_off else "")


def modpack_use(name: Any) -> str:
    """Switch to a modpack: addon skills outside it are switched off."""
    packs = modpacks()
    try:
        key = skills.clean_name(name)
    except skills.SkillsError as e:
        raise AddonError(str(e)) from None
    if key not in packs:
        raise AddonError(f"no modpack called {key} (have: {', '.join(packs) or 'none'})")
    pack = packs[key]
    off = _off_for(pack["addons"])
    try:
        skills.set_switched_off(off)
        ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
        ACTIVE_FILE.write_text(key + "\n", encoding="utf-8")
    except OSError as e:
        raise AddonError(f"I couldn't switch packs: {e}") from None
    reg = installed()
    on = [a for a in pack["addons"] if a in reg]
    missing = [a for a in pack["addons"] if a not in reg]
    out = f"{key} is on: {', '.join(on) or 'no addons'}"
    if off:
        out += f"; switched off {len(off)} addon skill{'s' if len(off) != 1 else ''}"
    if missing:
        out += f"; not installed: {', '.join(missing)}"
    return out + ". My own skills stay on"


def modpack_off() -> str:
    """Every installed addon on again."""
    try:
        skills.set_switched_off([])
        ACTIVE_FILE.unlink(missing_ok=True)
    except OSError as e:
        raise AddonError(f"I couldn't turn the addons back on: {e}") from None
    return "no modpack: every addon is on"


def modpack_save(name: Any) -> str:
    """Write the addons installed now as a new pack file. Never overwrites."""
    f = _pack_file(name)
    if f.exists():
        raise AddonError(f"{docs.rel_path(f)} is already there - pick another name")
    names = sorted(installed())
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(render_modpack(f.stem, "Saved from the addons installed on "
                                    + time.strftime("%Y-%m-%d"), names), encoding="utf-8")
    except OSError as e:
        raise AddonError(f"I couldn't save that modpack: {e}") from None
    return f"saved {docs.rel_path(f)} with {', '.join(names) or 'no addons'}"


def modpack_lines() -> list[str]:
    """One line per pack, for /pack."""
    on, reg = active(), installed()
    out = []
    for name, pack in modpacks().items():
        missing = [a for a in pack["addons"] if a not in reg]
        out.append(("* " if name == on else "  ") + f"{name}: {', '.join(pack['addons']) or 'no addons'}"
                   + (f"  (not installed: {', '.join(missing)})" if missing else ""))
    return out


def _install_modpack(root: Path, src: Path) -> str:
    """Every addon in a modpack zip or folder, checked together, then the pack
    file. An addon already installed under the same name is kept as it is."""
    meta, body = _read_md(root / MODPACK_FILE)
    f = _pack_file(meta.get("name") or root.name)
    if f.exists():
        raise AddonError(f"a modpack called {f.stem} is already on the desktop - I installed nothing")
    reg = installed()
    plans: list[Plan] = []
    kept: list[str] = []
    tmps: list[tempfile.TemporaryDirectory] = []
    try:
        for entry in sorted(root.iterdir()):
            if entry.name.startswith((".", "__MACOSX")) or entry.name == MODPACK_FILE:
                continue
            if entry.is_dir():
                p = _plan_root(entry, entry.name, f"{src} > {entry.name}")
            elif entry.suffix.lower() == ".zip":
                p, t = plan(str(entry))
                tmps.append(t)
                p.source = f"{src} > {entry.name}"
            else:
                continue
            if p.name in reg:
                kept.append(p.name)
                continue
            if any(q.name == p.name for q in plans):
                raise AddonError(f"that modpack holds two addons called {p.name}")
            plans.append(p)
        if not plans and not kept:
            raise AddonError("I found no addons in that modpack")
        all_skills = [s[0] for p in plans for s in p.skills]
        dupes = sorted({n for n in all_skills if all_skills.count(n) > 1})
        if dupes:
            raise AddonError(f"two addons in that modpack both have {', '.join(dupes)}")
        clash = _clashes(plans)
        if clash:
            raise AddonError(f"I already have a skill called {', '.join(clash)}, so I installed "
                             "nothing (I never overwrite a skill)")
        _write_plans(plans, reg)
        _save(reg)
    finally:
        for t in tmps:
            t.cleanup()
    listed = _read_modpack(root / MODPACK_FILE)["addons"] or [p.name for p in plans] + kept
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(render_modpack(f.stem, " ".join((meta.get("description") or "").split()), listed),
                     encoding="utf-8")
    except OSError as e:
        raise AddonError(f"the addons are in, but I couldn't save the modpack file: {e}") from None
    out = f"installed the {f.stem} modpack: {', '.join(p.name for p in plans) or 'nothing new'}"
    if kept:
        out += f" (already had {', '.join(kept)}, kept mine)"
    if any(s[3] for p in plans for s in p.skills):
        out += ". Their scripts still need my friend's okay the first time they run"
    return out + f". /pack use {f.stem} switches to it" + _reapply([p.name for p in plans])
