"""Milo's own contact book: names, email addresses, phone numbers, and notes.

One SQLite file, deliberately separate from ``memory.db``. A memory is something
Milo recalls and that fades a little every session; a contact is a row he looks a
phone number up in. Sharing the file would put a decay score on a phone number,
and a corrupt ``memory.db`` would take the contact book down with it.

**Stdlib only, and zero project imports** -- the rule ``counters.py`` follows, for
a related reason: this module must never import ``memory``, which disables itself
when ``chromadb`` is missing. A contact lookup has no business failing because an
embedding server is down.

Contacts is therefore a **hard dependency, not a best-effort subsystem**. The
guarded-import idiom (``memory``, ``mail``) exists for two failure classes: a
third-party package that may not be installed, and a network service that may be
down. There is neither here, so a ``try: import contacts`` guard would be a guard
that can never fire and a ``_CONTACTS_OK`` flag every handler would check for
nothing. The failure modes that *do* exist are per-call and local -- a locked
database, a full disk, a bad email address off a voice transcript -- and those
raise ``ContactsError`` at the call site exactly as ``docs.DocsError`` does, with
``tools.dispatch``'s catch-all as the backstop.

There is deliberately **no delete**, the same rule ``docs.py`` follows. A field
can be blanked and a contact can be renamed, but a row never goes away. Two
useful consequences: an id, once resolved, always still resolves; and the seeded
first contact (see ``SEED``) can never reappear as a duplicate.

Names resolve in **tiers** -- exact, then whole-word, then substring -- and the
narrowest non-empty tier wins. A name matching more than one contact resolves to
*nothing*; the caller asks which one is meant. ``name_key`` is UNIQUE, so the
exact tier can never itself be ambiguous.

Ids are internal. They never appear in a string returned to a caller, so nothing
Milo says can contain one.

Configuration, all optional, read once at import:

- ``MILO_CONTACTS_DB``  -- path to the database file. Default: ``data/contacts.db``.
"""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(r"C:\Users\Milo\milo\data")

# Where the contact book lives. Override with MILO_CONTACTS_DB. The smoke test
# redirects this symbol directly, which works because _get_db and _init_schema
# read the global at call time.
DB_PATH = Path(os.environ.get("MILO_CONTACTS_DB") or (DATA_DIR / "contacts.db")).expanduser()

# Caps. Every one of these values is read aloud, so the ceiling is "how much of
# this does a spoken answer survive", not "what fits in a column".
MAX_NAME_CHARS = 80        # matches docs.MAX_NAME_CHARS; a spoken name is short
MAX_EMAIL_CHARS = 254      # the RFC 5321 ceiling on a full address
MAX_EMAILS = 5             # addresses per contact: a spoken list, not an archive
MAX_PHONE_CHARS = 40       # an international number with an extension, no more
MAX_NOTES_CHARS = 500      # ~35 seconds of speech: a note, not a document
MAX_LIST_ITEMS = 20        # same value and reason as docs.MAX_LIST_ITEMS: how many
                           # names get read out before "...and N more."

# Fewer digits than this isn't a phone number, it's a transcription artifact.
MIN_PHONE_DIGITS = 7

# What edit_contact may change, and what it may blank. `name` is changeable (via
# new_name) but NOT clearable: it is the identity and the UNIQUE key.
EDITABLE_FIELDS = ("name", "email", "phone", "notes")
CLEARABLE_FIELDS = frozenset(("email", "phone", "notes"))

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_POSSESSIVE_RE = re.compile(r"[\u2019']s\b", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d")
_NON_DIGIT_RE = re.compile(r"\D")
# Longest alternative first, so "extension" isn't half-eaten by "ext".
_EXT_RE = re.compile(r"\s*(?:extension|ext\.?|x)\s*(\d{1,6})\s*$", re.IGNORECASE)
# Deliberately shaped, not RFC 5322. The job is to catch what a voice transcript
# by way of an LLM actually produces: "austin at gmail dot com" (no at sign),
# "austin@gmail" (no dot after it), two addresses run together, a stray space.
_EMAIL_RE = re.compile(r"^[^@\s,;:<>]{1,64}@[^@\s,;:<>]{1,190}\.[A-Za-z]{2,24}$")


class ContactsError(RuntimeError):
    """Raised for anything the caller should turn into friendly prose: a name I
    don't have, an email address that doesn't look like one, a name already
    taken. Mirrors docs.DocsError's role."""


# ---------------------------------------------------------------------------
# Normalizing and cleaning. All public: tools.py fingerprints on these and the
# smoke test asserts against them directly.
# ---------------------------------------------------------------------------


def name_key(raw: Any) -> str:
    """The comparison form of a name.

    Diacritics are folded and punctuation dropped so "Jose" and "Jose" with an
    accent are the same person, and a trailing possessive is removed so
    "Austin's" -- which is what a transcript of "what's Austin's number"
    actually contains -- keys the same as "Austin".

    Applied to the stored name and to the query alike. Stripping the possessive
    on the query side only would key a stored "Austin's Diner" to
    "austin s diner" while the identical query keyed to "austin diner", making
    that contact unfindable by its own name. The display form keeps the
    apostrophe, so the symmetry costs nothing.
    """
    text = _POSSESSIVE_RE.sub("", str(raw or ""))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", text)).strip().casefold()


def clean_name(raw: Any) -> str:
    """The display form of a name. Raises rather than store an empty one: the
    name is the identity and the only way back to the row."""
    text = _WS_RE.sub(" ", str(raw or "").strip())
    if not text:
        raise ContactsError("I need a name to save a contact")
    if len(text) > MAX_NAME_CHARS:
        raise ContactsError("that name is longer than I can keep track of")
    if not name_key(text):
        raise ContactsError("that name is all punctuation, so I'd never find them again")
    return text


def clean_notes(raw: Any) -> str:
    """Notes collapse to a single line. Not cosmetic: a newline in here would add
    a fifth line to find_contact's fixed four-line shape."""
    text = _WS_RE.sub(" ", str(raw or "").strip())
    if len(text) > MAX_NOTES_CHARS:
        raise ContactsError("that note is longer than I can say in one breath")
    return text


def normalize_phone(raw: Any) -> str:
    """A phone number in the form it will be **spoken**: "317-555-0134".

    The display form is what gets stored, deliberately. find_contact's output
    shape is fixed, so storing the spoken form means the renderer has no
    formatting logic at all, and the database reads correctly to a human. There's
    no dialer here and no dedupe-by-number, so the usual
    store-E.164-and-format-on-read trade buys nothing.

    Idempotent: normalize_phone(normalize_phone(x)) == normalize_phone(x). The
    seed row relies on that, and so does tools.py, which normalizes once for the
    confirm fingerprint and then hands the same value to add()/update().

    Anything that isn't a plain North American number is cleaned but left
    **verbatim** rather than mangled -- a +44 number reformatted into
    ###-###-#### is worse than useless. An extension is split off and spelled
    out, because "x89" gets read aloud as "x eighty-nine".
    """
    text = _WS_RE.sub(" ", str(raw or "").strip())
    if not text:
        return ""                  # no number is a normal state, not an error
    if len(text) > MAX_PHONE_CHARS:
        raise ContactsError("that phone number is longer than any number I know how to say")
    if not _DIGITS_RE.search(text):
        raise ContactsError("I didn't catch any digits in that phone number")

    ext = ""
    m = _EXT_RE.search(text)
    if m:
        ext = f" extension {m.group(1)}"
        text = text[: m.start()].strip()

    digits = _NON_DIGIT_RE.sub("", text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]        # covers "1-317-..." and "+1 (317) ..."
    if len(digits) == 10:
        return f"{digits[0:3]}-{digits[3:6]}-{digits[6:10]}" + ext
    if len(digits) < MIN_PHONE_DIGITS:
        raise ContactsError("that doesn't sound like a whole phone number")
    return text + ext


def validate_email(raw: Any) -> str:
    """An email address, cleaned, or ContactsError with something Milo can say.

    Shaped rather than RFC-conformant on purpose: what arrives here is a voice
    transcript filtered through an LLM, so the failures worth catching are
    "austin at gmail dot com" (no at sign at all), "austin@gmail" (no dot after
    it), two addresses run together, and a stray space -- not exotic quoted
    local parts.

    This only **validates**. It never coerces a spoken "at"/"dot" into an
    address, because guessing at an address is how mail reaches a stranger.
    """
    text = str(raw or "").strip().strip("<>").strip()
    if not text:
        return ""                  # no address is a normal state, not an error
    if len(text) > MAX_EMAIL_CHARS:
        raise ContactsError("that email address is too long to be a real one")
    text = text.casefold()
    if not _EMAIL_RE.match(text):
        # Spells out "an at sign" rather than embedding the symbol: this is the
        # string Milo reads aloud when he asks for the address again.
        raise ContactsError(
            "that doesn't look like an email address to me - I need a name, then an "
            "at sign, then a domain with a dot in it. Ask my friend to say it again"
        )
    return text


def clean_emails(raw: Any) -> list[str]:
    """A contact's addresses, cleaned and de-duplicated, in the order given.

    Accepts one address, a list, or a string that holds several separated by
    commas, semicolons, or spaces. Splitting a string is the fallback for a model
    that sends "a@x.com, b@y.com" as one value; the list form is the normal one.
    Empty is a normal state (no addresses), so this returns [] rather than raising.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,;\s]+", raw)
    elif isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
    else:
        parts = [str(raw)]
    out: list[str] = []
    for part in parts:
        addr = validate_email(part)
        if addr and addr not in out:
            out.append(addr)
    if len(out) > MAX_EMAILS:
        raise ContactsError(
            f"that's more email addresses than I keep for one person - the most is {MAX_EMAILS}")
    return out


# ---------------------------------------------------------------------------
# Database plumbing
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS contacts (
  id         TEXT PRIMARY KEY,
  name       TEXT NOT NULL,
  name_key   TEXT NOT NULL,
  phone      TEXT NOT NULL DEFAULT '',
  notes      TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_contacts_name_key ON contacts(name_key);
-- One row per address. The address is the primary key, so an address belongs to
-- at most one contact: the mail watcher asks "whose address is this?" and must
-- get exactly one answer. `position` keeps the order they were given in.
CREATE TABLE IF NOT EXISTS contact_emails (
  email      TEXT PRIMARY KEY,
  contact_id TEXT NOT NULL,
  position   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_contact_emails_contact ON contact_emails(contact_id, position);
"""
# Three things about that schema worth knowing before changing it:
#
# - NOT NULL DEFAULT '' on the optional fields gives "missing" exactly one
#   representation, so there's no `IS NULL OR = ''` anywhere and the renderer
#   has one branch instead of two. sqlite3.Row never hands back None for them.
# - UNIQUE(name_key) is a mechanism, not a nicety. It makes exact-tier ambiguity
#   impossible: without it, two rows both named "Austin Reed" would make the
#   ambiguity refusal read "Austin Reed or Austin Reed?" - a dead end, with no
#   delete to escape it. It is also add()'s duplicate check, which means there's
#   no SELECT-then-INSERT window to lose, the same spirit as docs.write_doc's
#   exclusive "x" mode.
# - No score, no last_recalled. Contacts don't decay. Don't copy memory's
#   columns in here.

# The contact book ships with one row in it. Seeded in the schema bootstrap
# rather than by a script somebody has to remember to run, and rather than from
# loop.main(): a seed that only landed on the voice-loop path would mean
# _smoke_contacts.py, `python contacts.py`, and any future caller each get a
# *different* database - the by-entry-point divergence the per-path guard below
# exists to prevent. Bootstrap also leaves this module with no caller
# obligations: nobody has to remember to initialize it.
#
# What makes bootstrap seeding safe *here specifically*: no-delete plus a fixed
# id means the seed lands exactly once for the lifetime of the DB file,
# unconditionally. The row can be renamed (id unchanged -> PK conflict ->
# ignored) and its fields blanked (name isn't clearable, so it always keeps an
# identity), but it can never vanish - so it can never resurrect after a removal
# or reappear as a duplicate. In a system *with* delete this would be a bug.
#
# On CLAUDE.md's no-owner-name rule: that rule denies Milo an *owner*. Will Rice
# is already named in code as the meeting-summary recipient (mail.friend_address()), and
# the note below calls him a friend - the exact category the rule contemplates.
# Seeding a friend is the rule working, not an exception to it.
SEED_ID = "seed-0001"      # fixed, not uuid4: it has to be stable across runs
SEED: dict[str, str] = {
    "name": "Will Rice",
    "email": "william.rice@promazo.com",
    "phone": "317-689-8527",
    "notes": "This is my very closest friend",
}

_SCHEMA_READY: set[str] = set()


def _migrate_email_column(conn: sqlite3.Connection) -> None:
    """Move the old single `contacts.email` column into `contact_emails`.

    Runs on every bootstrap but is a no-op once the column is gone. The copy and
    the DROP share the caller's open transaction, so a failure part-way leaves the
    old column (and every address in it) exactly as it was. An address already
    claimed by another contact is skipped with a warning rather than failing the
    whole migration - and the warning names it, so nothing vanishes silently.
    """
    cols = [r[1] for r in conn.execute("PRAGMA table_info(contacts)")]
    if "email" not in cols:
        return
    rows = conn.execute(
        "SELECT id, name, email FROM contacts WHERE TRIM(email) <> ''").fetchall()
    for contact_id, name, email in rows:
        try:
            addr = validate_email(email)
        except ContactsError:
            print(f"[contacts] couldn't carry over {email!r} for {name} - not a valid address")
            continue
        cur = conn.execute(
            "INSERT OR IGNORE INTO contact_emails (email, contact_id, position) "
            "VALUES (?, ?, 0)", (addr, contact_id))
        if cur.rowcount == 0:
            print(f"[contacts] {addr} is already on another contact - not copied for {name}")
    conn.execute("ALTER TABLE contacts DROP COLUMN email")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _init_schema() -> None:
    """Bootstrap the DB file once per *path* per process: WAL, DDL, seed row.

    Keyed on the resolved path rather than memory.py's single _SCHEMA_READY bool.
    That divergence is load-bearing for the smoke test: with a bool, the first
    call against the real database would latch the flag, and a later DB_PATH
    redirect would then be handed an *uninitialized* file - no table, no seed -
    so the test would either die on "no such table" or, worse, quietly exercise
    a different schema than production.

    The mkdir is here rather than at import (memory.py:54) for the same reason:
    after a redirect, the directory that needs creating is the new one.
    """
    key = str(DB_PATH)
    if key in _SCHEMA_READY:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(key)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        _migrate_email_column(conn)
        # INSERT OR IGNORE, never OR REPLACE (which memory.store_hot uses, because
        # a memory *is* rebuilt wholesale on promote). Two reasons:
        #   1. Once Milo has edited this row, a later process start must not stomp
        #      the edit back to the seed values - silently, with no delete to undo.
        #   2. OR IGNORE absorbs a name_key collision too, so a hand-added
        #      "Will Rice" can't make every contacts call raise IntegrityError
        #      out of here forever.
        # The values go through name_key()/normalize_phone() rather than being
        # hardcoded, so the seed follows a future format change instead of
        # silently diverging, and the seeded row is indistinguishable from one
        # Milo added himself. Timestamps are _now_iso(), not literals: a baked
        # literal would claim the contact predates the database.
        now = _now_iso()
        cur = conn.execute(
            "INSERT OR IGNORE INTO contacts "
            "(id, name, name_key, phone, notes, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (SEED_ID, SEED["name"], name_key(SEED["name"]),
             normalize_phone(SEED["phone"]), SEED["notes"], now, now),
        )
        for pos, addr in enumerate(clean_emails(SEED["email"])):
            conn.execute(
                "INSERT OR IGNORE INTO contact_emails (email, contact_id, position) "
                "VALUES (?, ?, ?)", (addr, SEED_ID, pos))
        conn.commit()
        if cur.rowcount == 1:
            print("[contacts] seeded the first contact")
    finally:
        conn.close()
    _SCHEMA_READY.add(key)


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    """Short-lived connection per call, same shape as memory._get_db.

    Never cached and never shared across threads: check_same_thread is left at
    its default True, which matters because tools.dispatch runs each tool call on
    a fresh daemon thread (loop.py's _run). `with conn:` drives commit/rollback;
    the finally always closes, so no journal lingers on an abrupt shutdown.
    """
    _init_schema()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list_all() -> list[dict[str, Any]]:
    """Every contact, alphabetical.

    No LIMIT on purpose: MAX_LIST_ITEMS is a *rendering* cap that lives in
    tools.py, and resolve() needs every row to rank them. Ordering by name_key
    gives list_contacts a stable read-out and makes the ambiguity list
    alphabetical for free - "newest first" means nothing for a contact book.
    """
    with _get_db() as conn:
        rows = conn.execute("SELECT * FROM contacts ORDER BY name_key ASC").fetchall()
        return _with_emails(conn, [dict(r) for r in rows])


def _with_emails(conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach each row's addresses as `emails`, in the order they were given.

    One query for the whole list rather than one per row: list_all() runs on every
    tool call that resolves a name, and the book is small but the cost is still
    needless.
    """
    by_id: dict[str, list[str]] = {r["id"]: [] for r in rows}
    if by_id:
        for contact_id, addr in conn.execute(
                "SELECT contact_id, email FROM contact_emails ORDER BY contact_id, position"):
            if contact_id in by_id:
                by_id[contact_id].append(addr)
    for r in rows:
        r["emails"] = by_id[r["id"]]
    return rows


def find_by_email(addr: str) -> dict[str, Any] | None:
    """The contact who has `addr` among their addresses (case-insensitive), or
    None. Used by the mail watcher to decide whether a sender is someone I know.

    Any of a contact's addresses counts. Each address belongs to at most one
    contact (the primary key on contact_emails), so this is one answer or none.
    """
    addr = (addr or "").strip().casefold()
    if not addr:
        return None
    with _get_db() as conn:
        row = conn.execute(
            "SELECT contact_id FROM contact_emails WHERE email = ?", (addr,)
        ).fetchone()
    return get(row["contact_id"]) if row else None


def ensure_emails_free(addrs: Sequence[str], own_id: str | None = None) -> None:
    """Raise ContactsError if any of `addrs` already belongs to a contact other
    than `own_id`. Called before the confirm gate, so the refusal happens on the
    first turn rather than after his friend has said yes."""
    for addr in addrs:
        owner = find_by_email(addr)
        if owner is not None and owner["id"] != own_id:
            raise ContactsError(
                f"{addr} is already {owner['name']}'s address, and an address can only "
                "belong to one person")


def get(contact_id: str) -> dict[str, Any] | None:
    with _get_db() as conn:
        row = conn.execute(
            "SELECT * FROM contacts WHERE id = ?", (contact_id,)
        ).fetchone()
        if row is None:
            return None
        return _with_emails(conn, [dict(row)])[0]


def _tiers(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """The narrowest non-empty match tier. Pure, so the smoke test drives it on
    literals with no database at all.

    Exact comes first, and that ordering is what keeps every contact
    *reachable*: without it, "Austin Reed" substring-matches "Austin Reeds" too
    and is ambiguous forever - and with no delete tool there'd be no name left
    that ever reaches it again.

    Whole-word matching is order-independent, so "Reed Austin" - a plausible
    transcript - still finds Austin Reed.
    """
    tokens = key.split()
    exact = [r for r in rows if r["name_key"] == key]
    whole = [r for r in rows if all(t in r["name_key"].split() for t in tokens)]
    part = [r for r in rows if key in r["name_key"]]
    for tier in (exact, whole, part):
        if tier:
            return tier
    return []


def resolve(name: Any) -> list[dict[str, Any]]:
    """Contacts matching `name`: 0 = I don't have them, 1 = resolved, 2+ = ask
    which one. The caller branches on the length; which tier hit is nobody's
    business."""
    key = name_key(name)
    if not key:
        return []
    return _tiers(list_all(), key)


# ---------------------------------------------------------------------------
# Writes. No delete, ever - see the module docstring.
# ---------------------------------------------------------------------------


def _taken(name: str) -> ContactsError:
    """The duplicate-name refusal. Offers the way out rather than only reporting
    the problem, so Milo can say "or save this one under a fuller name" and both
    contacts stay reachable by their own exact names.

    Names the *stored* contact rather than echoing the caller's spelling back:
    "austin  reed" collides with "Austin Reed", and reading the collision back
    in the caller's casing would sound like Milo didn't recognize his own row.
    """
    with _get_db() as conn:
        row = conn.execute(
            "SELECT name FROM contacts WHERE name_key = ?", (name_key(name),)
        ).fetchone()
    return ContactsError(
        f"I already have a contact called {(row['name'] if row else name)!r}. I can "
        "change that one instead, or save this one under a fuller name"
    )


def add(name: Any, emails: Any = (), phone: Any = "", notes: Any = "") -> dict[str, Any]:
    """Save a new contact. Raises ContactsError if the name is already taken or
    an address already belongs to someone else."""
    clean = clean_name(name)
    addrs = clean_emails(emails)
    ensure_emails_free(addrs)
    row: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "name": clean,
        "name_key": name_key(clean),
        "emails": addrs,
        "phone": normalize_phone(phone),
        "notes": clean_notes(notes),
    }
    now = _now_iso()
    try:
        with _get_db() as conn:
            conn.execute(
                "INSERT INTO contacts "
                "(id, name, name_key, phone, notes, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (row["id"], row["name"], row["name_key"], row["phone"],
                 row["notes"], now, now),
            )
            _write_emails(conn, row["id"], addrs)
    except sqlite3.IntegrityError:
        # The UNIQUE indexes *are* the duplicate checks - no exists()-then-write
        # window to lose, same spirit as docs.write_doc's exclusive "x" mode. Which
        # index fired is told apart by asking whether the name is the one taken.
        with _get_db() as conn:
            name_taken = conn.execute(
                "SELECT 1 FROM contacts WHERE name_key = ?", (name_key(clean),)
            ).fetchone() is not None
        if name_taken:
            raise _taken(clean) from None
        raise ContactsError("one of those addresses was just claimed by another contact") \
            from None
    row["created_at"] = now
    row["updated_at"] = now
    return row


def _write_emails(conn: sqlite3.Connection, contact_id: str, addrs: Sequence[str]) -> None:
    """Replace a contact's addresses wholesale. The caller has already checked
    them with ensure_emails_free, so an IntegrityError here means the address
    was claimed between that check and this write, and the caller reports it."""
    conn.execute("DELETE FROM contact_emails WHERE contact_id = ?", (contact_id,))
    for pos, addr in enumerate(addrs):
        conn.execute(
            "INSERT INTO contact_emails (email, contact_id, position) VALUES (?, ?, ?)",
            (addr, contact_id, pos))


def update(contact_id: str, changes: dict[str, Any],
           clears: Sequence[str] = ()) -> dict[str, Any]:
    """Apply `changes` and blank every field named in `clears`.

    Validates both against EDITABLE_FIELDS/CLEARABLE_FIELDS here rather than
    trusting the caller, so this module stays the enforcer even if a future
    caller forgets. The cleaners are idempotent, so tools.py normalizing first
    and this re-cleaning is a no-op rather than a double transformation.
    """
    bad = [f for f in changes if f not in EDITABLE_FIELDS]
    if bad:
        raise ContactsError(f"I don't keep a field called {bad[0]!r} on a contact")
    bad = [f for f in clears if f not in CLEARABLE_FIELDS]
    if bad:
        raise ContactsError(
            f"I can't blank out {bad[0]!r} - only an email address, a phone number, "
            "or notes. A contact always keeps its name"
        )

    if "email" in changes and "email" in clears:
        raise ContactsError("I can't both set and blank the email addresses")

    cleaners = {"name": clean_name, "phone": normalize_phone, "notes": clean_notes}
    sets: dict[str, str] = {f: cleaners[f](v) for f, v in changes.items() if f != "email"}
    for field in clears:
        if field != "email":
            sets[field] = ""
    # The address list is its own write: it lives in contact_emails, not in a
    # column. None means "leave them alone"; [] means "blank them all".
    addrs: list[str] | None = None
    if "email" in changes:
        addrs = clean_emails(changes["email"])
    elif "email" in clears:
        addrs = []
    if not sets and addrs is None:
        raise ContactsError("there's nothing to change")
    if "name" in sets:
        sets["name_key"] = name_key(sets["name"])
    if addrs:
        ensure_emails_free(addrs, own_id=contact_id)

    if get(contact_id) is None:
        raise ContactsError("I can't find that contact any more")
    # Column names come from the whitelists checked above, never from the caller,
    # so interpolating them is safe. The values stay parameterized.
    try:
        with _get_db() as conn:
            if sets:
                assignments = ", ".join(f"{col} = ?" for col in sets)
                conn.execute(
                    f"UPDATE contacts SET {assignments}, updated_at = ? WHERE id = ?",
                    [*sets.values(), _now_iso(), contact_id],
                )
            elif addrs is not None:
                conn.execute("UPDATE contacts SET updated_at = ? WHERE id = ?",
                             (_now_iso(), contact_id))
            if addrs is not None:
                _write_emails(conn, contact_id, addrs)
    except sqlite3.IntegrityError:
        if "name" in sets:
            raise _taken(sets["name"]) from None
        raise ContactsError("one of those addresses was just claimed by another contact") \
            from None
    after = get(contact_id)
    if after is None:                                   # pragma: no cover
        raise ContactsError("I can't find that contact any more")
    return after


if __name__ == "__main__":      # pragma: no cover - by-hand inspection
    print(f"[contacts] {DB_PATH}")
    for c in list_all():
        print(f"  {c['name']} | {', '.join(c['emails']) or '-'} | {c['phone'] or '-'} "
              f"| {c['notes'] or '-'}")
