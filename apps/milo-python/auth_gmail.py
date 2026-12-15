"""One-time Gmail OAuth bootstrap for Milo. Run this by hand, once.

    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\auth_gmail.py

It opens a browser for Google consent, then writes token.json (containing the
refresh token) next to the client secret at the repo root. After that, Milo
refreshes access tokens silently forever — you never run this again unless the
token is revoked or the scope changes.

This is interactive (needs a browser), which is exactly why it can't live inside
Milo's always-on voice loop.
"""
from __future__ import annotations

import sys

from google_auth_oauthlib.flow import InstalledAppFlow

import mail  # path + scope constants live here (single source of truth)


def main() -> int:
    if mail.is_configured():
        print(f"[auth] Already authorized — token.json is valid at {mail.TOKEN_PATH}.")
        print("[auth] Nothing to do. (Delete token.json if you want to re-auth.)")
        return 0

    try:
        secret = mail.client_secret_path()
    except mail.MailConfigError as e:
        print(f"[auth] {e}")
        return 1

    print(f"[auth] Using client secret: {secret.name}")
    print(f"[auth] Requesting scope: {mail.SCOPES[0]}")
    print("[auth] A browser window will open — sign in and approve access.")

    flow = InstalledAppFlow.from_client_secrets_file(str(secret), mail.SCOPES)
    creds = flow.run_local_server(port=0)

    mail.TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    print(f"[auth] Success. Saved refresh token to {mail.TOKEN_PATH}.")
    print("[auth] Next: run _smoke_email.py to verify send/read/search.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
