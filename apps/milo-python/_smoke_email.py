"""Smoke test for Milo's Gmail integration (send / read / search).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_email.py

Requires a valid token.json — run auth_gmail.py once first. Hits the real
mailbox for read + search (harmless, read-only). The SEND test is skipped
unless MILO_SMOKE_SEND=1, in which case it emails the account's own address.
No llama-server needed.
"""
from __future__ import annotations

import os
import sys

import mail


def main() -> int:
    if not mail.is_configured():
        print("[fail] Gmail not configured. Run auth_gmail.py first.")
        return 1
    print(f"[ok] credentials load from {mail.TOKEN_PATH}")

    # --- read ---
    recent = mail.fetch_recent(3)
    assert isinstance(recent, list), "fetch_recent must return a list"
    print(f"[ok] fetch_recent(3) -> {len(recent)} message(s)")
    for i, m in enumerate(recent, 1):
        print(f"     {i}. From {m['from']}: {m['subject']!r}")

    # --- search ---
    hits = mail.search("newer_than:7d", 3)
    assert isinstance(hits, list), "search must return a list"
    print(f"[ok] search('newer_than:7d', 3) -> {len(hits)} match(es)")

    # --- send (guarded) ---
    if os.environ.get("MILO_SMOKE_SEND") == "1":
        # Send to self: derive the address from the authorized profile.
        profile = mail._service().users().getProfile(userId="me").execute()
        me = profile["emailAddress"]
        mail.send(me, "Milo smoke test", "This is an automated Milo smoke test. Ignore.")
        print(f"[ok] sent test email to {me}")
    else:
        print("[skip] send test (set MILO_SMOKE_SEND=1 to actually send)")

    print("\n[ok] email smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
