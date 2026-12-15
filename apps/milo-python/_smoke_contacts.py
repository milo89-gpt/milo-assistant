"""Smoke test for Milo's contact book (find / list / add / edit_contact).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_contacts.py

Fully offline: no mic, no servers, no LLM, no email. Points contacts.DB_PATH at
a temp directory before doing anything, so it never touches the real
data/contacts.db - and asserts that at the end.

Covers the seed row and its idempotency, name keying, phone normalization, email
validation, the resolution tiers, the ambiguity refusal, both structural confirm
gates, the resolved-id fingerprint rebinding, blanking, renaming, and dispatch
routing for all four tools.

Note this imports contacts + tools but NOT loop (the _smoke_docs.py precedent),
which keeps it off numpy/sounddevice. The TOOL_LABEL_TEXTS and SYSTEM_PROMPT
coverage lives in _smoke.py's `== tool wiring ==` block instead.
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

import contacts
import tools

# Redirect the database *before* any test runs. contacts._init_schema and
# _get_db read the module global at call time, so overriding the symbol is
# enough (same trick _smoke_docs.py uses for DOCS_DIR).
_TMP = Path(tempfile.mkdtemp(prefix="milo-contacts-smoke-"))
contacts.DB_PATH = _TMP / "contacts.db"
_REAL_DB = contacts.DATA_DIR / "contacts.db"

_PHONE_RE = re.compile(r"\d{3}-\d{3}-\d{4}")


def _stat(p: Path) -> tuple[bool, int | None, float | None]:
    if not p.exists():
        return (False, None, None)
    st = p.stat()
    return (True, st.st_size, st.st_mtime)


_REAL_BEFORE = _stat(_REAL_DB)


def _reset() -> None:
    """Start a test from a freshly bootstrapped database.

    Drops the file rather than deleting rows, because there's no delete in
    contacts.py by design. Clearing _SCHEMA_READY is what makes the next call
    re-bootstrap (and re-seed) the new file.
    """
    for suffix in ("", "-wal", "-shm"):
        Path(str(contacts.DB_PATH) + suffix).unlink(missing_ok=True)
    contacts._SCHEMA_READY.clear()
    tools._pending_adds.clear()
    tools._pending_edits.clear()


def _names() -> list[str]:
    return [c["name"] for c in contacts.list_all()]


def _by_name(name: str) -> dict:
    matches = contacts.resolve(name)
    assert len(matches) == 1, (name, [m["name"] for m in matches])
    return matches[0]


def _test_seed() -> None:
    _reset()
    rows = contacts.list_all()
    assert len(rows) == 1, f"fresh DB should hold exactly the seed row, got {rows}"
    seed = rows[0]
    assert seed["id"] == contacts.SEED_ID, seed
    assert seed["name"] == contacts.SEED["name"], seed
    assert seed["emails"] == [contacts.SEED["email"]], seed
    assert seed["notes"] == contacts.SEED["notes"], seed
    assert seed["phone"] == contacts.normalize_phone(contacts.SEED["phone"]), seed
    assert seed["name_key"] == contacts.name_key(contacts.SEED["name"]), seed

    # The drift guard: if the canonical phone format is ever changed without
    # revisiting SEED, this is the assertion that says so.
    assert contacts.normalize_phone(contacts.SEED["phone"]) == contacts.SEED["phone"], \
        contacts.normalize_phone(contacts.SEED["phone"])

    assert [m["id"] for m in contacts.resolve("will rice")] == [contacts.SEED_ID]
    assert [m["id"] for m in contacts.resolve("Will")] == [contacts.SEED_ID]

    out = tools.dispatch("find_contact", {"name": "Will"})
    assert out.splitlines() == [
        "Name: Will Rice",
        "Email: william.rice@promazo.com",
        "Phone: 317-689-8527",
        "Notes: This is my very closest friend",
    ], out
    assert tools._MISSING_FIELD not in out, out
    print("[ok] seed: one row, normalized phone, resolvable by full and partial name")


def _test_seed_idempotent() -> None:
    _reset()
    contacts.list_all()                       # force bootstrap
    contacts._SCHEMA_READY.clear()
    assert len(contacts.list_all()) == 1, contacts.list_all()

    # Edit the seed, then re-bootstrap: INSERT OR IGNORE must leave the edit
    # alone. This is the test that fails if somebody "tidies" it to OR REPLACE.
    contacts.update(contacts.SEED_ID, {"phone": "3175559999"})
    contacts._SCHEMA_READY.clear()
    rows = contacts.list_all()
    assert len(rows) == 1, rows
    assert rows[0]["phone"] == "317-555-9999", rows[0]
    assert rows[0]["emails"] == [contacts.SEED["email"]], rows[0]

    # A duplicate name is refused by the UNIQUE index, not by a check.
    try:
        contacts.add("will  RICE")
    except contacts.ContactsError as e:
        assert "already have a contact called 'Will Rice'" in str(e), e
        assert "fuller name" in str(e), e
    else:
        raise AssertionError("duplicate name was accepted")
    assert len(contacts.list_all()) == 1, contacts.list_all()
    print("[ok] seed idempotent: edits survive re-bootstrap, duplicate name refused")


def _test_keys_and_cleaners() -> None:
    k = contacts.name_key
    assert k("Austin Reed") == "austin reed"
    assert k("AUSTIN  REED") == "austin reed"
    assert k("O'Neill") == "o neill"
    assert k("José") == k("Jose")
    # Possessive stripping has to be symmetric, or a stored "Austin's Diner"
    # becomes unfindable by its own name.
    assert k("Austin's") == k("Austin")
    assert k("Austin’s") == k("Austin")
    assert k("Austin's Diner") == k("Austin Diner")
    assert k("") == "" and k(None) == ""

    assert contacts.clean_notes(" plays\n bass  now ") == "plays bass now"
    for bad, label in [("", "empty name"), ("   ", "blank name"),
                       ("x" * 200, "over-long name"), ("!!!", "punctuation-only name")]:
        try:
            contacts.clean_name(bad)
        except contacts.ContactsError:
            pass
        else:
            raise AssertionError(f"{label} was accepted")
    try:
        contacts.clean_notes("n" * (contacts.MAX_NOTES_CHARS + 1))
    except contacts.ContactsError:
        pass
    else:
        raise AssertionError("over-long note was accepted")
    print("[ok] keys/cleaners: casefold, diacritics, symmetric possessive, caps")


def _test_email_validation() -> None:
    assert contacts.validate_email("a@b.co") == "a@b.co"
    assert contacts.validate_email("First.Last+tag@Sub.Example.COM") == \
        "first.last+tag@sub.example.com"
    assert contacts.validate_email("<a@b.com>") == "a@b.com"
    assert contacts.validate_email("") == "" and contacts.validate_email(None) == ""

    for bad in ["austin at gmail dot com", "austin@gmail", "a@b.c", "a b@c.com",
                "a@b.com,c@d.com", "@b.com", "a@", "x" * 300 + "@b.com"]:
        try:
            contacts.validate_email(bad)
        except contacts.ContactsError as e:
            if len(bad) < 100:
                assert "at sign" in str(e), (bad, str(e))
        else:
            raise AssertionError(f"accepted a bad address: {bad!r}")
    print("[ok] email validation: shape enforced, spoken forms refused, never coerced")


def _test_phone_normalization() -> None:
    cases = {
        "": "",
        "   ": "",
        "3175550134": "317-555-0134",
        "(317) 555-0134": "317-555-0134",
        "317.555.0134": "317-555-0134",
        "1-317-555-0134": "317-555-0134",
        "+1 (317) 555-0134": "317-555-0134",
        "317-555-0134 x89": "317-555-0134 extension 89",
        "317-555-0134 ext. 89": "317-555-0134 extension 89",
        "317-555-0134 extension 89": "317-555-0134 extension 89",
        "+44 20 7123 4567": "+44 20 7123 4567",
        "555-0134": "555-0134",
    }
    for raw, want in cases.items():
        got = contacts.normalize_phone(raw)
        assert got == want, (raw, got, want)
        # Idempotency is relied on by the seed and by tools.py's fingerprint.
        assert contacts.normalize_phone(got) == got, (raw, got, contacts.normalize_phone(got))

    for bad in ["call him at the gym", "12345", "9" * 60]:
        try:
            contacts.normalize_phone(bad)
        except contacts.ContactsError:
            pass
        else:
            raise AssertionError(f"accepted a bad number: {bad!r}")
    print("[ok] phone: canonical display form, extensions spelled out, idempotent")


def _test_tiers_pure() -> None:
    rows = [{"name_key": k} for k in
            ("austin reed", "austin reeds", "austin chen", "maria gomez")]
    t = contacts._tiers
    # Exact must beat substring, or "Austin Reed" is ambiguous forever and with
    # no delete there'd be no name left that reaches it.
    assert t(rows, "austin reed") == [{"name_key": "austin reed"}]
    assert [r["name_key"] for r in t(rows, "reed")] == ["austin reed"]
    assert [r["name_key"] for r in t(rows, "reed austin")] == ["austin reed"]
    assert len(t(rows, "austin")) == 3
    assert [r["name_key"] for r in t(rows, "austin r")] == ["austin reed", "austin reeds"]
    assert t(rows, "zzz") == []
    assert t([], "austin") == []
    print("[ok] tiers: pure, exact-first, whole-word order-independent")


def _test_resolution() -> None:
    _reset()
    for n in ("Austin Reed", "Austin Chen", "Austin Reeds", "Maria Gomez"):
        contacts.add(n)

    def r(q: str) -> list[str]:
        return [m["name"] for m in contacts.resolve(q)]

    assert r("Austin Reed") == ["Austin Reed"], r("Austin Reed")
    assert r("austin reed") == ["Austin Reed"]
    assert r("Reed") == ["Austin Reed"], r("Reed")
    assert r("Reed Austin") == ["Austin Reed"]
    assert sorted(r("Austin")) == ["Austin Chen", "Austin Reed", "Austin Reeds"]
    assert sorted(r("Austin's")) == ["Austin Chen", "Austin Reed", "Austin Reeds"]
    assert r("Gomez") == ["Maria Gomez"]
    assert r("zzz") == [] and r("") == []
    assert _names() == ["Austin Chen", "Austin Reed", "Austin Reeds",
                        "Maria Gomez", "Will Rice"], _names()
    print("[ok] resolution: exact reachable past a superstring, alphabetical order")


def _test_ambiguity_refusal() -> None:
    _reset()
    for n in ("Austin Reed", "Austin Chen"):
        contacts.add(n, phone="3175550000")

    out = tools.dispatch("find_contact", {"name": "Austin"})
    assert out.startswith("More than one contact matches"), out
    assert "Austin Reed" in out and "Austin Chen" in out, out
    assert "@" not in out and not _PHONE_RE.search(out), out

    before = {c["name"]: c["phone"] for c in contacts.list_all()}
    out = tools.dispatch("edit_contact",
                         {"name": "Austin", "phone": "3175559999", "confirmed": True})
    assert "More than one contact matches" in out, out
    assert "haven't changed anything" in out, out
    assert not tools._pending_edits, tools._pending_edits
    assert {c["name"]: c["phone"] for c in contacts.list_all()} == before
    print("[ok] ambiguity: both tools refuse, no details spoken, nothing written")


def _test_add_gate() -> None:
    _reset()
    n0 = len(contacts.list_all())
    args = {"name": "Austin Reed", "phone": "(317) 555-0199",
            "notes": "plays bass", "confirmed": True}

    # First call with confirmed=true must write nothing: the gate is structural.
    out = tools.dispatch("add_contact", dict(args))
    assert out.startswith("Not saved yet."), out
    assert len(contacts.list_all()) == n0, contacts.list_all()
    # The gate message is the disclosure, so it carries the *normalized* number.
    assert "317-555-0199" in out, out

    # An unconfirmed repeat still refuses.
    out = tools.dispatch("add_contact", dict(args, confirmed=False))
    assert out.startswith("Not saved yet."), out
    assert len(contacts.list_all()) == n0

    # Re-saying the same number in another format must NOT re-gate: tools.py
    # normalizes before fingerprinting.
    out = tools.dispatch("add_contact", dict(args, phone="317.555.0199"))
    assert out == "Saved Austin Reed to my contacts.", out
    assert len(contacts.list_all()) == n0 + 1
    saved = _by_name("Austin Reed")
    assert saved["phone"] == "317-555-0199" and saved["emails"] == [], saved

    # A changed payload re-gates.
    out = tools.dispatch("add_contact",
                         {"name": "Maria Gomez", "notes": "one", "confirmed": True})
    assert out.startswith("Not saved yet."), out
    out = tools.dispatch("add_contact",
                         {"name": "Maria Gomez", "notes": "two", "confirmed": True})
    assert out.startswith("Not saved yet."), out
    assert len(contacts.list_all()) == n0 + 1

    # A bad address is refused before the gate, so it occupies no slot.
    pending = len(tools._pending_adds)
    out = tools.dispatch("add_contact",
                         {"name": "Sam Vale", "email": "sam at vale dot com",
                          "confirmed": True})
    assert out.startswith("I can't save that:") and "at sign" in out, out
    assert len(tools._pending_adds) == pending, tools._pending_adds
    assert not contacts.resolve("Sam Vale")
    print("[ok] add gate: structural, normalize-before-fingerprint, validates first")


def _test_edit_fingerprint_rebinding() -> None:
    _reset()
    contacts.add("Austin Reed", phone="3175550001")
    args = {"name": "Reed", "phone": "3175559999", "confirmed": True}

    out = tools.dispatch("edit_contact", dict(args))
    assert out.startswith("Not changed yet."), out
    assert "317-555-0001" in out and "317-555-9999" in out, out
    assert len(tools._pending_edits) == 1, tools._pending_edits

    # Out of band, "Reed" comes to mean a different single contact.
    contacts.update(_by_name("Austin Reed")["id"], {"name": "Austin Beed"})
    contacts.add("Sam Reed", phone="3175550002")

    # Byte-identical args, but the resolved id differs -> must re-gate, not write.
    out = tools.dispatch("edit_contact", dict(args))
    assert out.startswith("Not changed yet."), out
    assert len(tools._pending_edits) == 2, tools._pending_edits
    assert _by_name("Sam Reed")["phone"] == "317-555-0002"
    assert _by_name("Austin Beed")["phone"] == "317-555-0001"

    # And if resolution goes ambiguous between the turns, the refusal comes
    # first - the handler never reaches the gate.
    _reset()
    contacts.add("Austin Reed", phone="3175550001")
    out = tools.dispatch("edit_contact",
                         {"name": "Austin", "phone": "3175559999", "confirmed": True})
    assert out.startswith("Not changed yet."), out
    contacts.add("Austin Chen")
    out = tools.dispatch("edit_contact",
                         {"name": "Austin", "phone": "3175559999", "confirmed": True})
    assert "More than one contact matches" in out, out
    assert _by_name("Austin Reed")["phone"] == "317-555-0001"
    print("[ok] edit gate: fingerprint is id-bound, so a re-resolution can't ride it")


def _confirm_edit(args: dict) -> str:
    """Drive edit_contact through both turns and return the final result."""
    first = tools.dispatch("edit_contact", dict(args, confirmed=True))
    assert first.startswith("Not changed yet."), first
    return tools.dispatch("edit_contact", dict(args, confirmed=True))


def _test_edit_changes() -> None:
    _reset()
    contacts.add("Austin Reed", emails="a@old.com", phone="3175550001", notes="old note")
    created = _by_name("Austin Reed")["created_at"]

    # edit_contact's email adds to the addresses already there.
    out = _confirm_edit({"name": "Austin Reed", "email": "A.Reed@Example.COM"})
    assert out == "Updated Austin Reed in my contacts.", out
    assert _by_name("Austin Reed")["emails"] == ["a@old.com", "a.reed@example.com"], \
        _by_name("Austin Reed")

    _confirm_edit({"name": "Austin Reed", "phone": "(317) 555-0134"})
    assert _by_name("Austin Reed")["phone"] == "317-555-0134"

    _confirm_edit({"name": "Austin Reed", "notes": "plays bass"})
    row = _by_name("Austin Reed")
    assert row["notes"] == "plays bass"

    # Blanking touches only the named field.
    _confirm_edit({"name": "Austin Reed", "clear": ["phone"]})
    row = _by_name("Austin Reed")
    assert row["phone"] == "" and row["emails"] == ["a@old.com", "a.reed@example.com"], row
    assert row["notes"] == "plays bass", row

    # Rename: the new name resolves, the old one stops, name_key is recomputed.
    _confirm_edit({"name": "Austin Reed", "new_name": "Austin Reed From Work"})
    row = _by_name("Austin Reed From Work")
    assert row["name_key"] == "austin reed from work", row
    assert not [m for m in contacts.resolve("Austin Reed")
                if m["name"] == "Austin Reed"], contacts.resolve("Austin Reed")

    assert row["created_at"] == created, (row["created_at"], created)
    assert row["updated_at"] >= created, row

    # find_contact renders a blanked field rather than dropping the line.
    out = tools.dispatch("find_contact", {"name": "Austin Reed From Work"})
    assert out.splitlines()[2] == f"Phone: {tools._MISSING_FIELD}", out
    assert len(out.splitlines()) == 4, out
    print("[ok] edit: fields change independently, blanking is scoped, rename rekeys")


def _test_edit_refusals() -> None:
    _reset()
    contacts.add("Austin Reed", emails="a@b.com", phone="3175550001", notes="note")
    contacts.add("Maria Gomez")
    tools._pending_edits.clear()

    # Named a field but never gave a value: refuse before the gate.
    out = tools.dispatch("edit_contact", {"name": "Austin Reed", "confirmed": True})
    assert out.startswith("Nothing to change."), out
    assert not tools._pending_edits, tools._pending_edits

    # Empty values are "no change", never "blank it".
    out = tools.dispatch("edit_contact",
                         {"name": "Austin Reed", "email": "", "phone": "",
                          "notes": "", "confirmed": True})
    assert out.startswith("Nothing to change."), out
    assert not tools._pending_edits, tools._pending_edits
    row = _by_name("Austin Reed")
    assert (row["emails"], row["phone"], row["notes"]) == (["a@b.com"], "317-555-0001", "note")

    # A value equal to what's stored isn't a change.
    out = tools.dispatch("edit_contact",
                         {"name": "Austin Reed", "phone": "(317) 555-0001",
                          "confirmed": True})
    assert out.startswith("Nothing to change."), out

    for clear, label in [(["name"], "clear the name"), (["address"], "clear unknown")]:
        out = tools.dispatch("edit_contact",
                             {"name": "Austin Reed", "clear": clear, "confirmed": True})
        assert out.startswith("I can't blank out"), (label, out)
        assert "can't delete a contact" in out, (label, out)
        assert not tools._pending_edits, (label, tools._pending_edits)

    # Change and clear the same field: refuse rather than invent a precedence rule.
    out = tools.dispatch("edit_contact",
                         {"name": "Austin Reed", "email": "c@d.com",
                          "clear": ["email"], "confirmed": True})
    assert "both to add and to clear the email addresses" in out, out
    assert not tools._pending_edits, tools._pending_edits

    out = tools.dispatch("edit_contact", {"name": "nobody", "notes": "x", "confirmed": True})
    assert out.startswith("I don't have anyone called"), out

    # A bad address is refused before the gate.
    out = tools.dispatch("edit_contact",
                         {"name": "Austin Reed", "email": "nope", "confirmed": True})
    assert out.startswith("I can't change that:") and "at sign" in out, out
    assert not tools._pending_edits, tools._pending_edits

    # A rename onto a taken name clears the gate and then fails in prose.
    out = _confirm_edit({"name": "Austin Reed", "new_name": "Maria Gomez"})
    assert out.startswith("I couldn't change that:"), out
    assert "already have a contact called 'Maria Gomez'" in out, out
    assert _by_name("Austin Reed")["name"] == "Austin Reed"
    print("[ok] edit refusals: empty is never a wipe, conflicts and collisions refuse")


def _test_multiple_emails() -> None:
    _reset()
    # A string holding several addresses splits; duplicates collapse, order kept.
    assert contacts.clean_emails("A@x.com, b@y.com;a@x.com  c@z.org") == \
        ["a@x.com", "b@y.com", "c@z.org"]
    assert contacts.clean_emails(None) == [] and contacts.clean_emails("") == []
    try:
        contacts.clean_emails([f"p{i}@x.com" for i in range(contacts.MAX_EMAILS + 1)])
    except contacts.ContactsError as e:
        assert "more email addresses" in str(e), e
    else:
        raise AssertionError("accepted more addresses than MAX_EMAILS")

    contacts.add("Austin Reed", emails=["austin@work.com", "austin@home.net"])
    austin = _by_name("Austin Reed")
    assert austin["emails"] == ["austin@work.com", "austin@home.net"], austin

    # Every address finds the contact - this is what the mail watcher relies on.
    assert contacts.find_by_email("austin@home.net")["name"] == "Austin Reed"
    assert contacts.find_by_email("AUSTIN@WORK.COM")["name"] == "Austin Reed"
    assert contacts.find_by_email("austin@elsewhere.com") is None
    assert contacts.find_by_email("") is None

    out = tools.dispatch("find_contact", {"name": "Austin Reed"})
    assert out.splitlines()[1] == "Email: austin@work.com, austin@home.net", out

    # Adding through edit_contact keeps the existing ones, in order.
    out = _confirm_edit({"name": "Austin Reed", "email": ["austin@uni.edu"]})
    assert out == "Updated Austin Reed in my contacts.", out
    assert _by_name("Austin Reed")["emails"] == \
        ["austin@work.com", "austin@home.net", "austin@uni.edu"]
    # Re-adding one already held is a no-op, not a change.
    out = tools.dispatch("edit_contact",
                         {"name": "Austin Reed", "email": ["austin@work.com"],
                          "confirmed": True})
    assert out.startswith("Nothing to change."), out

    # An address already on someone else is refused before the gate, both ways.
    contacts.add("Maria Gomez")
    out = tools.dispatch("add_contact", {"name": "Sam Vale", "email": ["austin@home.net"],
                                         "confirmed": True})
    assert out.startswith("I can't save that:") and "Austin Reed's address" in out, out
    assert not tools._pending_adds, tools._pending_adds
    out = tools.dispatch("edit_contact", {"name": "Maria Gomez", "email": "austin@uni.edu",
                                          "confirmed": True})
    assert out.startswith("I can't change that:") and "Austin Reed's address" in out, out
    assert not tools._pending_edits, tools._pending_edits
    assert _by_name("Maria Gomez")["emails"] == []

    # A list that would pass the cap is refused before the gate.
    out = tools.dispatch("edit_contact", {
        "name": "Austin Reed", "confirmed": True,
        "email": [f"x{i}@cap.com" for i in range(contacts.MAX_EMAILS)]})
    assert "more email addresses" in out, out
    assert not tools._pending_edits, tools._pending_edits

    # Blanking removes every address at once.
    _confirm_edit({"name": "Austin Reed", "clear": ["email"]})
    assert _by_name("Austin Reed")["emails"] == []
    assert contacts.find_by_email("austin@work.com") is None
    out = tools.dispatch("find_contact", {"name": "Austin Reed"})
    assert out.splitlines()[1] == f"Email: {tools._MISSING_FIELD}", out

    # Freed addresses can be claimed by someone else.
    _confirm_edit({"name": "Maria Gomez", "email": "austin@work.com"})
    assert contacts.find_by_email("austin@work.com")["name"] == "Maria Gomez"
    print("[ok] multiple emails: list in, any address finds the contact, one owner per address")


def _test_email_migration() -> None:
    """An existing book with the old single `email` column is carried over, not lost."""
    import sqlite3
    _reset()
    old = _TMP / "old.db"
    conn = sqlite3.connect(str(old))
    conn.executescript(
        "CREATE TABLE contacts (id TEXT PRIMARY KEY, name TEXT NOT NULL, "
        "name_key TEXT NOT NULL, email TEXT NOT NULL DEFAULT '', "
        "phone TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '', "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL);"
        "INSERT INTO contacts VALUES ('old-1', 'Austin Reed', 'austin reed', "
        "'austin@old.com', '', '', '2026-01-01', '2026-01-01');"
        "INSERT INTO contacts VALUES ('old-2', 'Maria Gomez', 'maria gomez', "
        "'', '', '', '2026-01-01', '2026-01-01');")
    conn.commit()
    conn.close()

    first = contacts.DB_PATH
    contacts.DB_PATH = old
    contacts._SCHEMA_READY.clear()
    try:
        rows = {c["name"]: c for c in contacts.list_all()}
        assert rows["Austin Reed"]["emails"] == ["austin@old.com"], rows
        assert rows["Maria Gomez"]["emails"] == [], rows
        assert contacts.find_by_email("austin@old.com")["name"] == "Austin Reed"
        conn = sqlite3.connect(str(old))
        cols = [r[1] for r in conn.execute("PRAGMA table_info(contacts)")]
        conn.close()
        assert "email" not in cols, cols
        # A second bootstrap is a no-op on the migrated file.
        contacts._SCHEMA_READY.clear()
        assert contacts.find_by_email("austin@old.com")["name"] == "Austin Reed"
    finally:
        contacts.DB_PATH = first
        contacts._SCHEMA_READY.clear()
    print("[ok] migration: old single email column becomes a contact_emails row, column dropped")


def _test_list_contacts() -> None:
    # Unreachable through the DB - the seed plus no-delete means it's never
    # empty - so the pure renderer is the only way to cover this branch.
    assert tools._render_names([]) == "I don't have any contacts saved yet."
    assert tools._render_names(["Solo"]) == "I have 1 contact saved: Solo."

    _reset()
    for i in range(contacts.MAX_LIST_ITEMS):
        contacts.add(f"Person {i:02d}")
    out = tools.dispatch("list_contacts", {})
    total = contacts.MAX_LIST_ITEMS + 1                 # + the seed
    assert out.startswith(f"I have {total} contacts saved:"), out
    assert out.endswith("...and 1 more."), out
    assert "@" not in out and not _PHONE_RE.search(out), out
    assert _names()[-1] == "Will Rice", _names()[-1]
    print("[ok] list_contacts: alphabetical, capped, names only")


def _test_dispatch_routing() -> None:
    _reset()
    names = [t["function"]["name"] for t in tools.TOOLS_SCHEMA]
    for name in ("find_contact", "list_contacts", "add_contact", "edit_contact"):
        assert name in tools._HANDLERS, name
        assert name in names, name
        # A handler that raises on missing args would be turned into a spoken
        # traceback by dispatch's catch-all, so check the shape of an empty call.
        out = tools.dispatch(name, {})
        assert isinstance(out, str) and out, (name, out)
        assert not out.startswith("Tool "), (name, out)
        assert not out.startswith("Unknown tool"), (name, out)

    assert tools.dispatch("find_contact", {}) == "No name given."
    assert tools.dispatch("add_contact", {}) == "No name given."
    assert tools.dispatch("edit_contact", {}) == "No name given."
    assert tools.dispatch("list_contacts", {}).startswith("I have 1 contact saved:")

    # Args also arrive as a JSON string from the streaming tool-call path.
    out = tools.dispatch("find_contact", '{"name": "Will Rice"}')
    assert out.startswith("Name: Will Rice"), out
    assert tools.dispatch("find_contact", "not json").startswith("No name given.")
    print("[ok] dispatch: all four route, empty args answer in prose, JSON args work")


def _test_two_databases() -> None:
    """The per-path _SCHEMA_READY guard. Fails with memory.py's single bool."""
    _reset()
    contacts.add("Austin Reed")
    first = contacts.DB_PATH
    second = _TMP / "other.db"
    contacts.DB_PATH = second
    try:
        rows = contacts.list_all()
        assert len(rows) == 1 and rows[0]["id"] == contacts.SEED_ID, rows
    finally:
        contacts.DB_PATH = first
    assert _names() == ["Austin Reed", "Will Rice"], _names()
    print("[ok] two databases: each path bootstraps and seeds independently")


def main() -> int:
    print(f"[ok] contacts db redirected to {contacts.DB_PATH}")
    try:
        _test_seed()
        _test_seed_idempotent()
        _test_keys_and_cleaners()
        _test_email_validation()
        _test_phone_normalization()
        _test_tiers_pure()
        _test_resolution()
        _test_ambiguity_refusal()
        _test_add_gate()
        _test_edit_fingerprint_rebinding()
        _test_edit_changes()
        _test_edit_refusals()
        _test_multiple_emails()
        _test_email_migration()
        _test_list_contacts()
        _test_dispatch_routing()
        _test_two_databases()

        # The real contact book must be exactly as we found it, journals included.
        assert _stat(_REAL_DB) == _REAL_BEFORE, (_stat(_REAL_DB), _REAL_BEFORE)
        for suffix in ("-wal", "-shm"):
            stray = Path(str(_REAL_DB) + suffix)
            assert not stray.exists(), f"left a journal behind: {stray}"
        print("[ok] real contacts.db untouched")
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)

    print("\n[ok] contacts smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
