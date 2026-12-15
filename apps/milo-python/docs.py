"""Milo's own documents folder: write markdown, browse it, read and extend files,
and keep it tidy with folders.

Fully local — this is plain filesystem work. Milo can leave a document behind
for his friend to open, look at what's in the folder, read a file back, add to
the end of one that already exists, make folders, move and rename things, and
remove a folder once it's empty.

There is deliberately **no delete and no overwrite**: nothing that holds content
is ever removed or replaced. Every writer enforces that through the *operation
itself* rather than through checks that could race — ``write_doc`` opens with
``"x"`` (exclusive create, so it can never clobber), ``append_doc`` opens with
``"r+b"`` and only ever seeks to the end (so it can never create or truncate),
``move_item`` uses ``os.rename`` (which on Windows raises rather than replace an
existing target), and the one removal, ``remove_folder``, is ``os.rmdir`` — which
the OS refuses on any folder that isn't empty. There is no trash: the Recycle Bin
isn't under the documents folder, and a folder *named* like one is refused so
"throw it away" can't become a delete in disguise.

Containment
-----------
Every path Milo supplies is *relative* to ``DOCS_DIR`` and goes through
``resolve_in_dir()`` — the one chokepoint. It rejects absolute paths, drive
letters, UNC prefixes, and ``..`` segments, then resolves and verifies the result
still sits under ``DOCS_DIR`` (which also catches symlinks pointing out of the
tree). Milo can drill arbitrarily deep *beneath* the folder and never above it.
Paths come off a voice transcript by way of an LLM, so this is enforced in code,
not just asked for in a prompt.

Configuration, all optional, read once at import:

- ``MILO_DOCS_DIR``  — where documents live. Default: the desktop.
"""
from __future__ import annotations

import difflib
import os
import re
import stat
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

# Where Milo's documents live. Default is the desktop so a doc he writes shows
# up where his friend will actually see it. Override with MILO_DOCS_DIR.
DOCS_DIR = Path(os.environ.get("MILO_DOCS_DIR") or (Path.home() / "Desktop")).expanduser()

# Caps. read_doc's output is fed to the LLM and often spoken, and list_files'
# output is read aloud, so both are bounded rather than unbounded.
MAX_READ_CHARS = 20_000
# check_files shows a whole folder in one call. There is no paging: with a cap of
# 20 he'd invent an `offset` argument, get the same 20 back, and loop. This is
# only a ceiling for a pathological folder.
MAX_LIST_ITEMS = 200

# Longest filename stem we'll write (before the .md suffix).
MAX_NAME_CHARS = 80

# What append_doc will touch. Deliberately narrow: the desktop is a shared
# folder, so Milo's friend's files are in here too. .md covers everything Milo
# writes (write_doc always produces .md) and .txt covers a plain note left for
# him. A .csv/.json/.ini stays off-limits because appending prose to one
# silently corrupts the format without raising anything.
APPENDABLE_SUFFIXES = {".md", ".txt"}

# Cap on a single append. Bounds a runaway model, and keeps the file readable
# by read_doc afterwards.
MAX_APPEND_CHARS = 10_000

# Retries when a name is taken: notes.md -> notes-2.md -> ... -> notes-50.md.
MAX_DUP_TRIES = 50

# Most things move_items will move in one call. Bounds a runaway model; tidying
# a whole folder of meeting notes fits comfortably.
MAX_MOVE_ITEMS = 50

# Folder names Milo won't create, rename to, or move into, compared with case,
# spaces, dashes, underscores, dots, and a leading "$" ignored. Kept narrow on
# purpose: "bin", "deleted", or "garbage" are plausible real folder names, and
# the prompt already says plainly that there's no throwing anything away. This
# only stops the obvious fake delete - a "Trash" folder used as a bin.
_TRASH_NAMES = {"trash", "recyclebin", "recyclingbin"}

# Hidden or system entries (desktop.ini, mostly) stay where Windows put them.
_HIDDEN_ATTRS = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM

# Characters allowed in a filename. Windows forbids <>:"/\|?* and we're stricter
# than that on purpose — the name arrives via speech recognition.
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9 _.\-]")
_WHITESPACE_RE = re.compile(r"\s+")
_DASHES_RE = re.compile(r"-{2,}")


class DocsError(RuntimeError):
    """Raised for anything the caller should turn into friendly prose: a path
    outside the documents folder, a missing file, a folder where a file was
    expected. Mirrors mail.MailConfigError's role."""


def _norm_rel(rel: Any) -> PurePosixPath:
    """Normalize a caller-supplied relative path, rejecting anything that could
    escape DOCS_DIR. Returns a PurePosixPath (possibly empty = the folder itself).

    Rejects absolute paths, drive letters (``C:\\...``), UNC prefixes
    (``\\\\server\\share``), and any ``..`` segment. Accepts either slash style
    since the model emits both.
    """
    if rel is None:
        return PurePosixPath("")
    text = str(rel).strip().strip('"').strip("'")
    if not text:
        return PurePosixPath("")

    text = text.replace("\\", "/")
    if text.startswith("//"):
        raise DocsError("that looks like a network path, and I only read my own documents folder")
    if text.startswith("/"):
        raise DocsError("that's an absolute path, and I only read my own documents folder")
    # "C:", "C:/Users/..." — a drive letter anywhere in the string is a red flag.
    if re.match(r"^[A-Za-z]:", text) or ":" in text:
        raise DocsError("that's a full path, and I only read my own documents folder")

    parts = [p for p in text.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise DocsError("I can't look outside my own documents folder")
    return PurePosixPath("/".join(parts))


def resolve_in_dir(rel: Any) -> Path:
    """Resolve a relative path inside DOCS_DIR. **The one containment chokepoint** —
    every read, list, and write goes through here; nothing composes paths itself.

    Raises DocsError if the result would land outside DOCS_DIR.
    """
    parts = _norm_rel(rel)
    base = DOCS_DIR.expanduser()
    # strict=False: the target may not exist yet (a doc about to be written).
    target = (base / parts).resolve()
    base_resolved = base.resolve()
    if target != base_resolved and not target.is_relative_to(base_resolved):
        raise DocsError("I can't look outside my own documents folder")
    return target


def rel_path(path: Path) -> str:
    """Path as Milo says it: relative to DOCS_DIR, forward slashes. Falls back to
    the bare filename if the path somehow isn't under DOCS_DIR."""
    try:
        return path.resolve().relative_to(DOCS_DIR.expanduser().resolve()).as_posix()
    except (ValueError, OSError):
        return path.name


def safe_name(raw: Any, title: Any = None) -> str:
    """Sanitize the *final component* of a filename (resolve_in_dir handles the
    directory part) and guarantee a .md suffix.

    Falls back to a slug of ``title``, then to a timestamped name, so this never
    returns an empty string no matter what speech recognition produced.
    """
    for candidate in (raw, title):
        name = _clean_name(candidate)
        if name:
            return name
    return f"note-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"


def _clean_name(candidate: Any) -> str:
    """Best-effort clean of one candidate name. Returns "" if nothing survives."""
    if not candidate:
        return ""
    stem = PurePosixPath(str(candidate).strip().replace("\\", "/")).name
    if stem.lower().endswith(".md"):
        stem = stem[:-3]
    stem = _clean_stem(stem)
    return f"{stem}.md" if stem else ""


def _clean_stem(candidate: Any) -> str:
    """Clean one name component with no suffix handling: the shared rule for
    document names, folder names, and renames. Returns "" if nothing survives
    (which also covers "." and "..", since leading dots are stripped)."""
    if not candidate:
        return ""
    stem = PurePosixPath(str(candidate).strip().replace("\\", "/")).name
    stem = _UNSAFE_CHARS_RE.sub(" ", stem)
    stem = _WHITESPACE_RE.sub("-", stem.strip())
    stem = _DASHES_RE.sub("-", stem).strip("-._")
    return stem[:MAX_NAME_CHARS].rstrip("-._")


def _numbered(path: Path, n: int) -> Path:
    """notes.md -> notes-2.md (n=2). Suffix stays put."""
    return path.with_name(f"{path.stem}-{n}{path.suffix}")


def plan_path(rel: Any, title: Any = None) -> Path:
    """The path a doc *would* be written to, before duplicate handling.

    Split out from write_doc so a caller can name the file it asked for and
    compare it against what was actually written (safe_name's timestamp fallback
    isn't stable across calls, so recomputing it would lie).

    ``rel`` may be a filename, a subfolder + filename, just a subfolder, or
    empty; the sanitized name owns the last component either way.
    """
    parts = _norm_rel(rel)
    target = resolve_in_dir(parts)
    if not parts.name or target.is_dir():
        parent, raw_name = target, ""    # named a folder (or nothing): title supplies the name
    else:
        parent, raw_name = target.parent, target.name
    return parent / safe_name(raw_name, title)


def write_doc(rel: Any, content: str, title: str | None = None) -> Path:
    """Write a new markdown doc under DOCS_DIR and return the path actually used.

    Never overwrites and never fails on a duplicate name: the file is created
    with mode ``"x"`` (exclusive), and a taken name falls through to
    ``notes-2.md``, ``notes-3.md``, ... The exclusive create is what makes this
    race-free — there's no exists()-then-write window to lose.
    """
    path = plan_path(rel, title)
    parent = path.parent
    body = _render(content, title)
    parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_DUP_TRIES + 1):
        candidate = path if attempt == 1 else _numbered(path, attempt)
        try:
            with open(candidate, "x", encoding="utf-8") as f:
                f.write(body)
            return candidate
        except FileExistsError:
            continue
    # 50 collisions on one name: give up on the pretty name, not on the write.
    stamped = path.with_name(f"{path.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}{path.suffix}")
    with open(stamped, "x", encoding="utf-8") as f:
        f.write(body)
    return stamped


def _render(content: Any, title: Any) -> str:
    """Markdown body: an H1 from the title unless the content already opens with
    a heading. Always ends with exactly one newline."""
    text = (content or "").strip() if isinstance(content, str) else str(content or "").strip()
    heading = str(title).strip() if title else ""
    if heading and not text.startswith("#"):
        text = f"# {heading}\n\n{text}" if text else f"# {heading}"
    return text + "\n"


def append_doc(rel: Any, text: str) -> tuple[Path, int]:
    """Add `text` to the end of an **existing** document. Returns (path, chars).

    Append-only, and the three restrictions are all enforced here rather than
    asked for in a prompt:

    - **Never creates.** Opened ``"r+b"``, which raises FileNotFoundError on a
      missing file instead of creating one. Mode ``"a"`` would have created it
      silently, which would let this tool create a brand-new file without
      ``create_doc`` ever being called. Same spirit as write_doc's exclusive ``"x"``: the mode does
      the enforcing, so there's no exists()-then-act window to lose.
    - **Never overwrites.** Only ever seeks to the end before writing; no
      truncation, no seek backwards.
    - **Never deletes.** Nothing in this module removes content; the only
      removal anywhere is remove_folder's ``os.rmdir`` of an empty folder.

    The appended text inherits the file's own encoding and line endings, so
    adding to a UTF-16 CRLF file (Notepad's default on Windows) doesn't produce
    a mojibake tail. A blank line separates the addition from what was there.
    """
    target = resolve_in_dir(rel)
    if target.is_dir():
        raise DocsError(f"{rel_path(target)!r} is a folder, not a file")
    if target.suffix.lower() not in APPENDABLE_SUFFIXES:
        allowed = " or ".join(sorted(APPENDABLE_SUFFIXES))
        raise DocsError(f"I can only add to {allowed} files, and that one isn't")

    body = (text or "").strip() if isinstance(text, str) else str(text or "").strip()
    if not body:
        raise DocsError("there's nothing to add")
    if len(body) > MAX_APPEND_CHARS:
        raise DocsError(f"that's too much to add at once - I cap it at "
                        f"{MAX_APPEND_CHARS} characters")

    try:
        handle = open(target, "r+b")
    except FileNotFoundError:
        raise DocsError(
            f"there's no file called {str(rel).strip()!r} in my documents folder - "
            "I can only add to a document that already exists"
        ) from None
    except OSError as e:
        raise DocsError(f"I couldn't open that file: {e.strerror or e}") from None

    with handle as f:
        head = f.read(4096)
        encoding, bom_len = _append_encoding(head, rel_path(target))
        sample = head.decode(encoding, errors="replace")
        newline = "\r\n" if "\r\n" in sample else "\n"

        f.seek(0, os.SEEK_END)
        size = f.tell()
        payload = _lf(body).replace("\n", newline) + newline
        f.write((_append_prefix(f, size, bom_len, encoding, newline) + payload)
                .encode(encoding))
    return target, len(body)


def _append_encoding(head: bytes, name: str) -> tuple[str, int]:
    """(encoding to append with, BOM length) for an existing file's first bytes.

    The BOM is checked *before* the NUL heuristic, exactly as _decode does it:
    UTF-16 text is half NUL bytes and would otherwise read as binary. Note the
    encodings here are explicitly LE/BE and BOM-less — the file already starts
    with its BOM, and re-emitting one mid-file would show up as a stray
    zero-width space.
    """
    for bom, encoding in ((b"\xff\xfe", "utf-16-le"),
                          (b"\xfe\xff", "utf-16-be"),
                          (b"\xef\xbb\xbf", "utf-8")):
        if head.startswith(bom):
            return encoding, len(bom)
    if b"\x00" in head:
        raise DocsError(f"{name!r} isn't a text file, so I'm not going to write to it")
    return "utf-8", 0


def _append_prefix(f: Any, size: int, bom_len: int, encoding: str, newline: str) -> str:
    """Blank line between the old content and the new, without doubling up.

    Reads the file's last few bytes to see what it already ends with, so
    appending twice doesn't leave a widening gap of empty lines.
    """
    if size - bom_len <= 0:
        return ""  # empty file (or BOM only): start at the top
    back = min(8, size - bom_len)
    if encoding.startswith("utf-16") and back % 2:
        back -= 1  # keep 2-byte alignment or the decode is garbage
    if back <= 0:
        return ""
    f.seek(size - back)
    tail = _lf(f.read(back).decode(encoding, errors="replace"))
    if tail.endswith("\n\n"):
        return ""
    if tail.endswith("\n"):
        return newline
    return newline * 2


# --------------------------------------------------------------------------
# Folders: make, move/rename, remove-if-empty.
# --------------------------------------------------------------------------

_TRASH_MSG = ("there's no trash here and I don't throw anything away - "
              "I can move it into a folder instead")


def _is_trashy(name: Any) -> bool:
    key = re.sub(r"[\s_.\-]+", "", str(name or "").casefold()).lstrip("$")
    return key in _TRASH_NAMES


def _reject_link(parts: PurePosixPath) -> None:
    """Refuse when any component of ``parts`` is a symlink or junction.

    resolve_in_dir follows links, which is right for reading and containment
    (a link pointing *out* resolves outside and is refused there). But a link
    pointing elsewhere *inside* the folder resolves cleanly, and then a move or
    rmdir would act on the link's target rather than the link. Deliberately not
    a blanket reparse-point ban: OneDrive placeholders are reparse points too.
    """
    p = DOCS_DIR.expanduser()
    for part in parts.parts:
        p = p / part
        if p.is_symlink() or p.is_junction():
            raise DocsError(f"{part!r} is a link to somewhere else, so I'm leaving it alone")


def folder_label(folder: Path) -> str:
    """A folder as Milo says it: its relative path, or "my documents folder"."""
    rel = rel_path(folder)
    return "my documents folder" if rel in ("", ".") else rel


def make_folder(rel: Any) -> Path:
    """Make a new folder (parents included) under DOCS_DIR. Returns its path.

    Components that already exist keep their real names verbatim; only the new
    ones are cleaned. Otherwise "My Projects/New" would clean to My-Projects/New
    and fork a second folder beside the real one. ``exist_ok=False`` means an
    existing folder is reported, not silently accepted.
    """
    parts = _norm_rel(rel).parts
    if not parts:
        raise DocsError("I need a name for the folder")

    built = PurePosixPath("")
    for i, raw in enumerate(parts):
        last = i == len(parts) - 1
        here = resolve_in_dir(built / raw)
        if here.exists():
            if last:
                what = "folder" if here.is_dir() else "file"
                raise DocsError(f"I already have a {what} called {rel_path(here)!r}")
            if not here.is_dir():
                raise DocsError(f"{rel_path(here)!r} is a file, not a folder")
            built /= raw       # existing folder: keep its real name
            continue
        name = _clean_stem(raw)
        if not name:
            raise DocsError(f"{raw!r} doesn't leave me a usable folder name")
        if _is_trashy(raw) or _is_trashy(name):
            raise DocsError(_TRASH_MSG)
        built /= name

    target = resolve_in_dir(built)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # The cleaned name was already taken ("my notes" -> existing My-notes).
        raise DocsError(f"I already have something called {rel_path(target)!r}") from None
    except OSError as e:
        raise DocsError(f"I couldn't make that folder: {e.strerror or e}") from None
    return target


def move_item(src: Any, to: Any = None, new_name: Any = None) -> Path:
    """Move and/or rename one file or folder under DOCS_DIR. Returns the new path.

    ``to`` is the destination folder (``"."`` = the documents folder itself);
    None leaves it where it is, which with ``new_name`` is a rename in place.
    The destination folder must already exist - moving never creates one.

    **Never overwrites.** The move is a single ``os.rename``, which on Windows
    raises FileExistsError when anything is already at the target, so the
    operation itself enforces it - the same spirit as write_doc's ``"x"``. There
    is deliberately no exists() pre-check: besides racing, it would refuse a
    case-only rename (notes.md -> Notes.md), which os.rename handles fine.
    Never shutil.move or Path.replace: both overwrite.
    """
    src_parts = _norm_rel(src)
    if not src_parts.parts:
        raise DocsError("I can't move my whole documents folder")
    source = resolve_in_dir(src_parts)
    _reject_link(src_parts)
    try:
        attrs = getattr(os.lstat(source), "st_file_attributes", 0)
    except FileNotFoundError:
        raise DocsError(f"there's nothing called {str(src).strip()!r} in my documents folder") from None
    if attrs & _HIDDEN_ATTRS:
        raise DocsError(f"{source.name!r} is a hidden system file, so I'm leaving it where it is")

    if to is None:
        folder = source.parent
    else:
        to_parts = _norm_rel(to)
        if any(_is_trashy(p) for p in to_parts.parts):
            raise DocsError(_TRASH_MSG)
        folder = resolve_in_dir(to_parts)
        if not folder.exists():
            raise DocsError(f"there's no folder called {str(to).strip()!r} - make it first")
        if not folder.is_dir():
            raise DocsError(f"{rel_path(folder)!r} is a file, not a folder")
        if folder == source or folder.is_relative_to(source):
            raise DocsError(f"I can't put {source.name!r} inside itself")

    name = source.name
    if new_name is not None and str(new_name).strip():
        raw = str(new_name).strip()
        if "/" in raw or "\\" in raw:
            raise DocsError("a new name can't include a folder - say where to move it instead")
        # Files keep their type: renaming a .lnk or .md must not change how it opens.
        suffix = source.suffix if source.is_file() else ""
        stem = raw[:-len(suffix)] if suffix and raw.lower().endswith(suffix.lower()) else raw
        cleaned = _clean_stem(stem)
        if not cleaned:
            raise DocsError(f"{raw!r} doesn't leave me a usable name")
        if source.is_dir() and (_is_trashy(raw) or _is_trashy(cleaned)):
            raise DocsError(_TRASH_MSG)
        name = cleaned + suffix

    dest = folder / name
    # Exact string compare: WindowsPath equality ignores case, which would call
    # a case-only rename a no-op.
    if str(dest) == str(source):
        raise DocsError(f"{rel_path(source)!r} is already there with that name")
    try:
        os.rename(source, dest)
    except FileExistsError:
        raise DocsError(f"{folder_label(folder)} already has something called {name!r}") from None
    except PermissionError:
        raise DocsError(f"{source.name!r} is open or locked by something else right now") from None
    except OSError as e:
        raise DocsError(f"I couldn't move {source.name!r}: {e.strerror or e}") from None
    return dest


def remove_folder(rel: Any) -> Path:
    """Remove an **empty** folder under DOCS_DIR. Returns the path removed.

    ``os.rmdir`` is the enforcement: the OS refuses a folder with anything in
    it, so "empty only" is a property of the call rather than a check that
    could race. A folder holding only a hidden desktop.ini counts as not empty,
    which is fine. Files are never removed by anything in this module.
    """
    parts = _norm_rel(rel)
    if not parts.parts:
        raise DocsError("I can't remove my whole documents folder")
    target = resolve_in_dir(parts)
    _reject_link(parts)
    if not target.exists():
        raise DocsError(f"there's no folder called {str(rel).strip()!r}")
    if not target.is_dir():
        raise DocsError(f"{rel_path(target)!r} is a file, and I don't delete files")
    try:
        os.rmdir(target)
    except OSError as e:
        # Diagnosis only, after the fact - the rmdir already did the refusing.
        if target.is_dir() and any(target.iterdir()):
            raise DocsError(f"{rel_path(target)!r} isn't empty, and I only remove empty folders") from None
        raise DocsError(f"I couldn't remove that folder: {e.strerror or e}") from None
    return target


def list_files(rel: Any = "") -> list[dict[str, Any]]:
    """One level of the folder, newest first. Folders are included and flagged.

    Each entry: ``{name, path, is_dir, size, mtime, items}`` where ``path`` is
    the relative path to pass back to list_files/read_doc and ``items`` is the
    child count for folders (0 for files). A missing folder returns []; a *file*
    raises DocsError.
    """
    target = resolve_in_dir(rel)
    if target.is_file():
        raise DocsError(f"{rel_path(target)!r} is a file, not a folder")
    if not target.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    for child in target.iterdir():
        try:
            st = child.stat()
            is_dir = child.is_dir()
            items = sum(1 for _ in child.iterdir()) if is_dir else 0
        except OSError:
            # Locked / permission-denied / vanished mid-scan: skip it rather than
            # failing the whole listing.
            continue
        entries.append({
            "name": child.name,
            "path": rel_path(child),
            "is_dir": is_dir,
            "size": 0 if is_dir else st.st_size,
            "mtime": st.st_mtime,
            "items": items,
        })
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries


def read_doc(rel: Any) -> tuple[str, bool]:
    """Read a file under DOCS_DIR. Returns ``(text, truncated)``.

    Decoding is BOM-aware (plenty of Windows text files are UTF-16 — Notepad and
    ``desktop.ini`` both do it) and falls back to UTF-8 with ``errors="replace"``.
    Anything that still looks binary raises DocsError rather than handing the TTS
    path a wall of junk. Text is capped at MAX_READ_CHARS.
    """
    target = resolve_in_dir(rel)
    if target.is_dir():
        raise DocsError(f"{rel_path(target)!r} is a folder, not a file")
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        raise DocsError(f"there's no file called {str(rel).strip()!r} in my documents folder") from None
    except OSError as e:
        raise DocsError(f"I couldn't read that file: {e.strerror or e}") from None

    text = _decode(raw, rel_path(target))
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS], True
    return text, False


MAX_FIND_FILES = 5000   # files find_file looks through before giving up on a name


def _walk_files() -> list[Path]:
    """Every visible file under DOCS_DIR, links and hidden folders skipped."""
    out: list[Path] = []
    for root, dirs, files in os.walk(DOCS_DIR.expanduser()):
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   and not (Path(root) / d).is_junction()]
        for f in files:
            p = Path(root) / f
            if not f.startswith(".") and not p.is_symlink():
                out.append(p)
                if len(out) >= MAX_FIND_FILES:
                    return out
    return out


def find_file(rel: Any) -> Path:
    """An existing file in DOCS_DIR, forgiving about how it was named.

    The path comes off a transcript by way of an LLM, so: a full path into the
    folder is taken as relative, and a name not at that path is looked for
    everywhere in the folder (with or without its extension). One match is used.
    Otherwise DocsError says exactly what to do next: which matches to pick
    between, a close spelling, or check_files.
    """
    text = str(rel or "").strip().strip('"').strip("'")
    if not text:
        raise DocsError("no file path was given")
    p = Path(text).expanduser()
    if p.is_absolute() or re.match(r"^[A-Za-z]:", text):
        try:
            text = p.resolve().relative_to(DOCS_DIR.expanduser().resolve()).as_posix()
        except (ValueError, OSError):
            raise DocsError(f"{text!r} is outside my documents folder, and I can only "
                            "use files from there") from None
    target = resolve_in_dir(text)
    if target.is_dir():
        raise DocsError(f"{rel_path(target)!r} is a folder, not a file - name the files inside it")
    if target.is_file():
        _reject_link(_norm_rel(text))
        return target

    name = PurePosixPath(text.replace("\\", "/")).name.casefold()
    files = _walk_files()
    hits = [f for f in files if f.name.casefold() == name
            or ("." not in name and f.stem.casefold() == name)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise DocsError(f"there are {len(hits)} files called {name!r}: "
                        + ", ".join(repr(rel_path(h)) for h in hits[:5])
                        + " - use the full path of one")
    by_name = {f.name.casefold(): f for f in files}
    close = difflib.get_close_matches(name, list(by_name), n=3, cutoff=0.6)
    hint = (" Did you mean " + " or ".join(repr(rel_path(by_name[c])) for c in close) + "?"
            if close else " check_files shows what's there.")
    raise DocsError(f"there's no file called {name!r} in my documents folder.{hint}")


def _decode(raw: bytes, name: str) -> str:
    """Bytes -> text, honoring a BOM and normalizing line endings (we read bytes,
    so nothing else undoes CRLF). Raises DocsError if it isn't text at all."""
    for bom, encoding in ((b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"), (b"\xef\xbb\xbf", "utf-8-sig")):
        if raw.startswith(bom):
            try:
                return _lf(raw.decode(encoding, errors="replace"))
            except (UnicodeDecodeError, LookupError):
                break
    # A NUL byte in the first few KB means binary (an image, a .lnk, an exe).
    if b"\x00" in raw[:4096]:
        raise DocsError(f"{name!r} isn't a text file, so there's nothing for me to read")
    return _lf(raw.decode("utf-8", errors="replace"))


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
