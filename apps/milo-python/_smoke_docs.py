"""Smoke test for Milo's documents folder (create_doc / check_files / read_file /
append_to_doc / create_folder / move_items / remove_folder).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_docs.py

Fully offline: no mic, no servers, no LLM, no email. Points docs.DOCS_DIR at a
temp directory before doing anything, so it never writes to the real desktop.
Covers path containment, duplicate-name suffixing, drill-down listing, reading,
truncation, and the create_doc confirmed flag via tools.dispatch.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import docs
import tools

# Redirect the documents folder *before* any test runs. docs functions read the
# module global at call time, so overriding the symbol is enough (same trick
# _smoke_meeting.py uses for chat_once_json).
_TMP = Path(tempfile.mkdtemp(prefix="milo-docs-smoke-"))
docs.DOCS_DIR = _TMP
_REAL_DESKTOP = Path.home() / "Desktop"


def _test_containment() -> None:
    escapes = [
        "..",
        "../token.json",
        "../../token.json",
        "sub/../../token.json",
        "..\\..\\token.json",
        "C:\\Users\\Milo\\milo\\token.json",
        "C:",
        "/etc/passwd",
        "\\\\server\\share\\secret.txt",
    ]
    for bad in escapes:
        for fn, label in ((docs.read_doc, "read_doc"), (docs.list_files, "list_files")):
            try:
                fn(bad)
            except docs.DocsError:
                pass
            else:
                raise AssertionError(f"{label}({bad!r}) should have raised DocsError")
        try:
            docs.write_doc(bad, "nope")
        except docs.DocsError:
            pass
        else:
            raise AssertionError(f"write_doc({bad!r}) should have raised DocsError")

    # Legitimate nested paths resolve, either slash style.
    assert docs.resolve_in_dir("a/b/c.md") == (_TMP / "a" / "b" / "c.md").resolve()
    assert docs.resolve_in_dir("a\\b\\c.md") == (_TMP / "a" / "b" / "c.md").resolve()
    assert docs.resolve_in_dir("") == _TMP.resolve()
    assert docs.resolve_in_dir("./notes.md") == (_TMP / "notes.md").resolve()
    print("[ok] containment: escapes rejected, nested paths resolve")


def _test_safe_name() -> None:
    assert docs.safe_name("grocery list") == "grocery-list.md"
    assert docs.safe_name("notes.md") == "notes.md"
    assert docs.safe_name('bad<>:"|?*chars') == "bad-chars.md", docs.safe_name('bad<>:"|?*chars')
    assert docs.safe_name("", "My Title") == "My-Title.md"
    long = docs.safe_name("x" * 200)
    assert len(long) == docs.MAX_NAME_CHARS + 3, long
    fallback = docs.safe_name("", None)
    assert fallback.startswith("note-") and fallback.endswith(".md"), fallback
    print("[ok] safe_name: sanitizes, falls back to title then timestamp")


def _test_duplicates() -> None:
    p1 = docs.write_doc("dupe.md", "first")
    p2 = docs.write_doc("dupe.md", "second")
    p3 = docs.write_doc("dupe.md", "third")
    assert p1.name == "dupe.md", p1
    assert p2.name == "dupe-2.md", p2
    assert p3.name == "dupe-3.md", p3
    assert p1.read_text(encoding="utf-8").strip() == "first"
    assert p2.read_text(encoding="utf-8").strip() == "second"
    assert p3.read_text(encoding="utf-8").strip() == "third"
    print("[ok] duplicates: dupe.md / dupe-2.md / dupe-3.md, nothing overwritten")


def _test_write_and_read() -> None:
    path = docs.write_doc("", "Milk, eggs, and a smart quote: don\u2019t forget.", title="Grocery List")
    assert path.name == "Grocery-List.md", path
    text, truncated = docs.read_doc("Grocery-List.md")
    assert text.startswith("# Grocery List\n\n"), text[:40]
    assert "don\u2019t" in text, "utf-8 round-trip lost the smart quote"
    assert not truncated

    # Content that already opens with a heading isn't given a second one.
    p2 = docs.write_doc("headed.md", "# Mine\n\nbody", title="Ignored")
    assert p2.read_text(encoding="utf-8").startswith("# Mine"), "title should not double up"

    # Subfolders are created inside the docs dir.
    p3 = docs.write_doc("Projects/specs/note.md", "spec body")
    assert p3 == (_TMP / "Projects" / "specs" / "note.md"), p3
    assert docs.read_doc("Projects/specs/note.md")[0].strip() == "spec body"
    print("[ok] write_doc: title heading, utf-8, subfolder creation; read_doc round-trips")


def _test_read_errors() -> None:
    try:
        docs.read_doc("nope-not-here.md")
    except docs.DocsError as e:
        assert "nope-not-here.md" in str(e), e
    else:
        raise AssertionError("read_doc on a missing file should raise DocsError")

    try:
        docs.read_doc("Projects")
    except docs.DocsError as e:
        assert "folder" in str(e), e
    else:
        raise AssertionError("read_doc on a folder should raise DocsError")

    # UTF-16 (what Notepad and desktop.ini produce) decodes via the BOM...
    (_TMP / "utf16.txt").write_bytes("café notes".encode("utf-16"))
    assert docs.read_doc("utf16.txt")[0].strip() == "café notes", docs.read_doc("utf16.txt")
    # ...but a real binary is refused instead of spoken as junk.
    (_TMP / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00stuff")
    try:
        docs.read_doc("blob.bin")
    except docs.DocsError as e:
        assert "text file" in str(e), e
    else:
        raise AssertionError("read_doc on binary should raise DocsError")

    big = _TMP / "big.md"
    big.write_text("x" * (docs.MAX_READ_CHARS + 500), encoding="utf-8")
    text, truncated = docs.read_doc("big.md")
    assert truncated, "oversized file should report truncated"
    assert len(text) == docs.MAX_READ_CHARS, len(text)
    print("[ok] read_doc: missing file, folder, utf-16, binary, and truncation all handled")


def _test_drill_down() -> None:
    top = {e["name"]: e for e in docs.list_files()}
    assert "Projects" in top, sorted(top)
    assert top["Projects"]["is_dir"], top["Projects"]
    assert top["Projects"]["items"] == 1, top["Projects"]
    assert not top["dupe.md"]["is_dir"]

    mid = docs.list_files("Projects")
    assert [e["name"] for e in mid] == ["specs"], mid
    assert mid[0]["path"] == "Projects/specs", mid[0]

    leaf = docs.list_files("Projects/specs")
    assert [e["name"] for e in leaf] == ["note.md"], leaf
    assert leaf[0]["path"] == "Projects/specs/note.md", leaf[0]

    assert docs.list_files("Projects/specs/nowhere") == [], "missing folder should list empty"
    try:
        docs.list_files("dupe.md")
    except docs.DocsError as e:
        assert "file" in str(e), e
    else:
        raise AssertionError("list_files on a file should raise DocsError")
    print("[ok] drill-down: folder -> subfolder -> file, one level per call")


def _test_append() -> None:
    """append_doc: adds to the end, and refuses everything else."""
    d = _TMP / "Append"
    d.mkdir(exist_ok=True)

    # Plain UTF-8, no trailing newline. Repeat appends must not widen the gap.
    (d / "list.md").write_bytes(b"# List\n\n- milk")
    docs.append_doc("Append/list.md", "- coffee")
    docs.append_doc("Append/list.md", "- tea")
    assert (d / "list.md").read_bytes() == b"# List\n\n- milk\n\n- coffee\n\n- tea\n", \
        (d / "list.md").read_bytes()

    # The file's own encoding and line endings win: appending UTF-8 to a UTF-16
    # CRLF file (Notepad's default) would otherwise produce a mojibake tail.
    (d / "note.txt").write_bytes("\ufeffhello\r\n".encode("utf-16-le"))
    docs.append_doc("Append/note.txt", "added")
    raw = (d / "note.txt").read_bytes()
    assert raw.startswith(b"\xff\xfe"), "BOM must survive"
    assert raw.count(b"\xff\xfe") == 1, "must not re-emit a BOM mid-file"
    assert b"\r\x00\n\x00" in raw, "CRLF must be preserved in UTF-16"
    assert docs.read_doc("Append/note.txt")[0] == "hello\n\nadded\n"

    # UTF-8 BOM: same, one BOM only.
    (d / "bom.md").write_bytes(b"\xef\xbb\xbfhi\n")
    docs.append_doc("Append/bom.md", "more")
    assert (d / "bom.md").read_bytes() == b"\xef\xbb\xbfhi\n\nmore\n"

    # Empty file gets no leading blank line; a file already ending blank gets no
    # extra one.
    (d / "empty.md").write_bytes(b"")
    docs.append_doc("Append/empty.md", "first")
    assert (d / "empty.md").read_bytes() == b"first\n"
    (d / "gap.md").write_bytes(b"x\n\n")
    docs.append_doc("Append/gap.md", "y")
    assert (d / "gap.md").read_bytes() == b"x\n\ny\n"

    # Refusals. The missing-file case is the important one: mode "a" would have
    # created it without create_doc ever being called.
    (d / "data.json").write_bytes(b'{"a":1}')
    (d / "pic.md").write_bytes(b"\x89PNG\x00\x00\x00\x0d")
    (d / "sub").mkdir(exist_ok=True)
    refusals = [
        ("Append/ghost.md", "x", "already exists"),
        ("Append/data.json", "x", "only add to"),
        ("Append/pic.md", "x", "isn't a text file"),
        ("Append/sub", "x", "is a folder"),
        ("../escape.md", "x", "outside my own"),
        ("C:/Users/Milo/milo/token.json", "x", "full path"),
        ("Append/list.md", "   ", "nothing to add"),
        ("Append/list.md", "z" * (docs.MAX_APPEND_CHARS + 1), "too much"),
    ]
    for path, text, want in refusals:
        try:
            docs.append_doc(path, text)
            raise AssertionError(f"append_doc({path!r}) should have raised")
        except docs.DocsError as e:
            assert want in str(e), f"{path!r}: {e}"
    assert not (d / "ghost.md").exists(), "a missing file must NOT be created"
    assert (d / "data.json").read_bytes() == b'{"a":1}', "non-appendable file was touched"
    print("[ok] append_doc: encodings, line endings, separators, and every refusal")


def _test_append_dispatch() -> None:
    """The append_to_doc tool: same structural gate as create_doc."""
    target = _TMP / "gated.md"
    target.write_bytes(b"start\n")

    # First call never writes, even with confirmed=true.
    first = tools.dispatch("append_to_doc",
                           {"path": "gated.md", "text": "one", "confirmed": True})
    assert first.startswith("Not added yet."), first
    assert target.read_bytes() == b"start\n", "first call must not write"

    # Unconfirmed repeat still refuses.
    assert tools.dispatch("append_to_doc", {"path": "gated.md", "text": "one"}) \
        .startswith("Not added yet.")
    assert target.read_bytes() == b"start\n", "unconfirmed call must not write"

    # Same payload with confirmed=true: this is the write.
    ok = tools.dispatch("append_to_doc",
                        {"path": "gated.md", "text": "one", "confirmed": True})
    assert ok.startswith("Added that to the end of gated.md"), ok
    assert target.read_bytes() == b"start\n\none\n", target.read_bytes()

    # Different text is a different payload, so it re-gates rather than riding
    # the previous confirmation.
    other = tools.dispatch("append_to_doc",
                           {"path": "gated.md", "text": "two", "confirmed": True})
    assert other.startswith("Not added yet."), other
    assert target.read_bytes() == b"start\n\none\n", "new text must re-gate"

    # Errors come back as prose, never as the dispatch catch-all.
    for args in ({"path": "ghost.md", "text": "x", "confirmed": True},
                 {"path": "../token.json", "text": "x", "confirmed": True}):
        tools.dispatch("append_to_doc", args)          # clears the gate
        out = tools.dispatch("append_to_doc", args)
        assert out.startswith("I couldn't add to that:"), out
    assert "No file name given." == tools.dispatch("append_to_doc", {"text": "x"})
    assert "Nothing to add (empty text)." == tools.dispatch("append_to_doc",
                                                            {"path": "gated.md"})
    print("[ok] append_to_doc: structural gate, re-gates on new text, prose errors")


def _refused(fn, *args, want: str = "") -> str:
    try:
        fn(*args)
    except docs.DocsError as e:
        assert want in str(e), f"{fn.__name__}{args!r}: {e}"
        return str(e)
    raise AssertionError(f"{fn.__name__}{args!r} should have raised DocsError")


def _set_hidden(path: Path) -> None:
    import ctypes
    import stat
    ok = ctypes.windll.kernel32.SetFileAttributesW(str(path), stat.FILE_ATTRIBUTE_HIDDEN)
    assert ok, f"couldn't mark {path} hidden"


def _test_folders() -> None:
    """make_folder / move_item / remove_folder: never overwrite, never escape,
    never delete content."""
    root = _TMP / "Tidy"
    root.mkdir()
    base = "Tidy"

    # -- make_folder --
    assert docs.make_folder(f"{base}/Meetings") == (root / "Meetings").resolve()
    assert docs.make_folder(f"{base}/a/b/c").is_dir(), "nested folders"
    (root / "My Projects").mkdir()
    made = docs.make_folder(f"{base}/My Projects/New Stuff")
    assert made == (root / "My Projects" / "New-Stuff").resolve(), made
    assert not (root / "My-Projects").exists(), "existing parent must be kept verbatim, not forked"
    _refused(docs.make_folder, f"{base}/Meetings", want="already have a folder")
    (root / "file.md").write_bytes(b"f")
    _refused(docs.make_folder, f"{base}/file.md", want="already have a file")
    _refused(docs.make_folder, f"{base}/file.md/sub", want="is a file")
    for trashy in ("Trash", "recycle bin", "Recycling-Bin", "$RECYCLE.BIN"):
        _refused(docs.make_folder, f"{base}/{trashy}", want="no trash")
    for bad in ("../escape", "C:/escape", "", "..."):
        _refused(docs.make_folder, bad)
    assert not (_TMP.parent / "escape").exists()

    # -- move_item: in, out, rename --
    for n in ("m1.md", "m2.md", "m3.md"):
        (root / n).write_bytes(n.encode())
    dest = docs.move_item(f"{base}/m1.md", f"{base}/Meetings")
    assert dest == (root / "Meetings" / "m1.md").resolve() and dest.read_bytes() == b"m1.md"
    assert not (root / "m1.md").exists()
    out = docs.move_item(f"{base}/Meetings/m1.md", ".")
    assert out == (_TMP / "m1.md").resolve(), out
    docs.move_item("m1.md", base)                                 # and back

    renamed = docs.move_item(f"{base}/m2.md", None, "plan")
    assert renamed.name == "plan.md", "file keeps its suffix"
    assert docs.move_item(f"{base}/plan.md", None, "agenda.md").name == "agenda.md", \
        "repeated suffix isn't doubled"
    docs.move_item(f"{base}/agenda.md", None, "Agenda")
    assert "Agenda.md" in os.listdir(root), "case-only rename must change the on-disk case"
    (root / "v1.2").mkdir()
    assert docs.move_item(f"{base}/v1.2", None, "v1.3").name == "v1.3", "folders keep dots"
    _refused(docs.move_item, f"{base}/m3.md", None, "Meetings/x", want="can't include a folder")
    _refused(docs.move_item, f"{base}/m3.md", None, "???", want="usable name")
    _refused(docs.move_item, f"{base}/v1.3", None, "Trash", want="no trash")
    _refused(docs.move_item, f"{base}/m3.md", None, "m3", want="already there")

    # -- move_item: collisions never overwrite --
    (root / "Meetings" / "m3.md").write_bytes(b"inside")
    _refused(docs.move_item, f"{base}/m3.md", f"{base}/Meetings", want="already has something")
    assert (root / "m3.md").read_bytes() == b"m3.md", "source changed on a refused move"
    assert (root / "Meetings" / "m3.md").read_bytes() == b"inside", "destination was overwritten"
    (root / "a" / "dupe.md").write_bytes(b"a")
    (root / "My Projects" / "dupe.md").write_bytes(b"b")
    docs.move_item(f"{base}/a/dupe.md", f"{base}/Meetings")
    _refused(docs.move_item, f"{base}/My Projects/dupe.md", f"{base}/Meetings",
             want="already has something")
    assert (root / "Meetings" / "dupe.md").read_bytes() == b"a"

    # -- move_item: refusals --
    _refused(docs.move_item, f"{base}/a", f"{base}/a", want="inside itself")
    _refused(docs.move_item, f"{base}/a", f"{base}/a/b/c", want="inside itself")
    _refused(docs.move_item, f"{base}/m3.md", f"{base}/Nowhere", want="make it first")
    assert not (root / "Nowhere").exists(), "moving must never create the destination"
    _refused(docs.move_item, f"{base}/m3.md", f"{base}/file.md", want="is a file")
    _refused(docs.move_item, f"{base}/ghost.md", f"{base}/Meetings", want="nothing called")
    for src in ("", "."):
        _refused(docs.move_item, src, base, want="whole documents folder")
    _refused(docs.move_item, "../outside.md", base)
    _refused(docs.move_item, f"{base}/m3.md", "../")
    _refused(docs.move_item, f"{base}/m3.md", "C:/Users")
    (root / "Trash").mkdir()                                       # made by hand
    _refused(docs.move_item, f"{base}/m3.md", f"{base}/Trash", want="no trash")
    (root / "desktop.ini").write_bytes(b"[.ShellClassInfo]")
    _set_hidden(root / "desktop.ini")
    _refused(docs.move_item, f"{base}/desktop.ini", f"{base}/Meetings", want="hidden")

    # -- remove_folder: empty only --
    (root / "Empty").mkdir()
    docs.remove_folder(f"{base}/Empty")
    assert not (root / "Empty").exists()
    _refused(docs.remove_folder, f"{base}/Meetings", want="isn't empty")
    assert (root / "Meetings" / "m1.md").exists() or (root / "Meetings" / "m3.md").exists()
    _refused(docs.remove_folder, f"{base}/m3.md", want="don't delete files")
    _refused(docs.remove_folder, "", want="whole documents folder")
    _refused(docs.remove_folder, f"{base}/Ghost", want="no folder called")
    _refused(docs.remove_folder, "..")

    # A junction pointing at an empty folder elsewhere *inside* the docs dir:
    # rmdir/move must not act on the target through it.
    (root / "Target").mkdir()
    try:
        import _winapi
        _winapi.CreateJunction(str((root / "Target").resolve()), str(root / "Link"))
    except (ImportError, OSError) as e:
        print(f"[skip] junction case: {e}")
    else:
        _refused(docs.remove_folder, f"{base}/Link", want="link")
        _refused(docs.move_item, f"{base}/Link", f"{base}/Meetings", want="link")
        assert (root / "Target").is_dir(), "the junction's target was touched"
    print("[ok] folders: make, move, rename, collisions, refusals, remove-empty-only")


def _test_folder_dispatch() -> None:
    root = _TMP / "Desk"
    root.mkdir()
    for i in range(5):
        (root / f"meeting-{i}.md").write_bytes(b"x")

    assert tools.dispatch("create_folder", {"path": "Desk/Meetings"}) \
        == "Made the folder Desk/Meetings on the desktop."
    assert "already have" in tools.dispatch("create_folder", {"path": "Desk/Meetings"})
    assert tools.dispatch("create_folder", {}) == "No folder name given."

    paths = [f"Desk/meeting-{i}.md" for i in range(5)] + ["Desk/ghost.md"]
    out = tools.dispatch("move_items", {"paths": paths, "to": "Desk/Meetings"})
    assert out.startswith("Moved 5 things into Desk/Meetings."), out
    assert "Couldn't move 1: Desk/ghost.md (" in out, out
    assert len(list((root / "Meetings").iterdir())) == 5

    few = tools.dispatch("move_items", {"paths": ["Desk/Meetings/meeting-0.md"], "to": "."})
    assert few == "Moved meeting-0.md into my documents folder.", few

    # A folder and a file inside it in one batch: whichever goes second fails
    # cleanly rather than crashing the batch.
    (root / "Box").mkdir()
    (root / "Box" / "in.md").write_bytes(b"x")
    mixed = tools.dispatch("move_items", {"paths": ["Desk/Box", "Desk/Box/in.md"],
                                          "to": "Desk/Meetings"})
    assert mixed.startswith("Moved Box into Desk/Meetings.") and "Couldn't move 1" in mixed, mixed

    # Rename with the whole object re-sent: empty `to` must mean "stay put".
    ren = tools.dispatch("move_items", {"paths": ["meeting-0.md"], "to": "", "new_name": "first"})
    assert ren == "Renamed meeting-0.md to first.md.", ren
    assert (_TMP / "first.md").exists()

    assert "one thing at a time" in tools.dispatch(
        "move_items", {"paths": ["a.md", "b.md"], "new_name": "c"})
    assert "which folder" in tools.dispatch("move_items", {"paths": ["first.md"], "to": ""})
    assert "no paths" in tools.dispatch("move_items", {"paths": []})
    assert "too many" in tools.dispatch(
        "move_items", {"paths": [f"x{i}.md" for i in range(docs.MAX_MOVE_ITEMS + 1)], "to": "."})
    assert tools.dispatch("move_items", {"paths": "first.md", "to": "Desk"}) \
        == "Moved first.md into Desk.", "a bare string is accepted as one path"

    # Batch rename: each item on its own, files keep their type, no overwrite.
    for n in ("r1", "r2", "r3", "r4", "taken"):
        (root / f"{n}.md").write_bytes(b"x")
    rn = tools.dispatch("rename_items", {"renames": [
        {"path": "Desk/r1.md", "new_name": "one"},
        {"path": "Desk/r2.md", "new_name": "two.md"},
        {"path": "Desk/r3.md", "new_name": "taken"},
        {"path": "Desk/ghost.md", "new_name": "boo"},
        {"path": "Desk/r4.md"},
    ]})
    assert rn.startswith("Renamed Desk/r1.md to Desk/one.md; Desk/r2.md to Desk/two.md."), rn
    assert "Couldn't rename 3:" in rn and "needs both" in rn, rn
    assert (root / "r3.md").exists() and (root / "taken.md").read_bytes() == b"x"
    many = tools.dispatch("rename_items", {"renames": [
        {"path": f"Desk/Meetings/meeting-{i}.md", "new_name": f"m{i}"} for i in range(1, 5)]})
    assert many == "Renamed 4 things.", many
    assert "no renames" in tools.dispatch("rename_items", {"renames": []})
    assert "too many" in tools.dispatch("rename_items", {"renames": [
        {"path": f"x{i}.md", "new_name": "y"} for i in range(docs.MAX_MOVE_ITEMS + 1)]})

    (root / "Oops").mkdir()
    assert tools.dispatch("remove_folder", {"path": "Desk/Oops"}) \
        == "Removed the empty folder Desk/Oops."
    assert "isn't empty" in tools.dispatch("remove_folder", {"path": "Desk/Meetings"})
    assert "don't delete files" in tools.dispatch("remove_folder", {"path": "Desk/first.md"})
    print("[ok] folder dispatch: batch summary, per-item failures, rename, remove")


def _test_dispatch() -> None:
    # Loose check: confirmed=true writes on the first call; unconfirmed never writes.
    unsure = tools.dispatch("create_doc", {"title": "Unsure", "content": "maybe"})
    assert unsure.startswith("Not saved.") and "confirmed=true" in unsure, unsure
    assert not (_TMP / "Unsure.md").exists(), "unconfirmed calls must not write"

    args = '{"title": "Via Dispatch", "content": "hi", "confirmed": true}'
    ok = tools.dispatch("create_doc", args)
    assert "Via-Dispatch.md" in ok and ok.startswith("Saved as"), ok
    assert (_TMP / "Via-Dispatch.md").exists()

    # Same document again -> numbered, and Milo is told the name he used.
    dup = {"filename": "Via-Dispatch.md", "content": "hi", "confirmed": True}
    again = tools.dispatch("create_doc", dup)
    assert "Via-Dispatch-2.md" in again and "already taken" in again, again

    empty_dir = _TMP / "Empty"
    empty_dir.mkdir(exist_ok=True)
    assert tools.dispatch("check_files", {"path": "Empty"}) == "There's nothing in Empty."
    assert "no folder called" in tools.dispatch("check_files", {"path": "Ghost"})

    listing = tools.dispatch("check_files", {})
    assert "Via-Dispatch.md" in listing and "Projects (folder" in listing, listing
    nested = tools.dispatch("check_files", {"path": "Projects"})
    assert "specs (folder" in nested, nested

    # No filename and no title: the timestamped fallback must not be mistaken
    # for a taken name (plan_path is computed once, not recomputed).
    bare = {"content": "just a thought", "confirmed": True}
    unnamed = tools.dispatch("create_doc", bare)
    assert unnamed.startswith("Saved as note-") and "already taken" not in unnamed, unnamed

    body = tools.dispatch("read_file", {"path": "Projects/specs/note.md"})
    assert body.strip() == "spec body", body

    denied = tools.dispatch("read_file", {"path": "../../token.json"})
    assert "couldn't open" in denied and "check_files" in denied, denied

    missing = tools.dispatch("read_file", {"path": "ghost.md"})
    assert "couldn't open" in missing, missing
    print("[ok] dispatch: loose confirm, dup notice, listing, drill-down, denial")


def main() -> int:
    print(f"[ok] docs dir redirected to {_TMP}")
    try:
        _test_containment()
        _test_safe_name()
        _test_duplicates()
        _test_write_and_read()
        _test_read_errors()
        _test_drill_down()
        _test_append()
        _test_append_dispatch()
        _test_dispatch()
        _test_folders()
        _test_folder_dispatch()
        # Nothing should have landed on the real desktop.
        strays = [p.name for p in _REAL_DESKTOP.glob("*") if "Dispatch" in p.name or "Grocery" in p.name]
        assert not strays, f"wrote to the real desktop: {strays}"
        print("[ok] real desktop untouched")
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)

    print("\n[ok] docs smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
