"""A safe fetch for one public web page, and the text inside it.

``fetch_page(url)`` is what ``read_page`` stands on, and it is meant to be
reused by anything else that needs to read a page (a browse skill, a "watch
this page" timer). It raises ``Refused`` with one plain sentence when it won't
or can't read the page, and that sentence is what Milo hears back.

The rule it keeps: **only the public web.** Milo runs next to his own servers
(chat on 8080, embeddings on 8081, whisper on 8082) and on a home network, and
a link in a search result or a redirect from a page must never make him read
those. So:

- http and https only, no user:password@ in the link.
- The host is resolved first and *every* address it resolves to has to be a
  public one: loopback, private, link-local, multicast, reserved, shared (CGNAT)
  and unspecified addresses are refused, IPv6 included, and so are IPv4
  addresses tucked inside IPv6 ones (``::ffff:127.0.0.1``, 6to4, Teredo, NAT64).
- Redirects are followed by hand (``MAX_REDIRECTS``) and each hop is checked
  again from scratch.
- The check runs a second time on the connected socket itself
  (``_PublicOnlyAdapter``), so a hostname that resolves to a public address for
  the check and a local one a moment later (DNS rebinding) still can't get
  through. That is also why the session ignores proxy settings from the
  environment: through a proxy the socket's peer is the proxy, not the site.
- One deadline (``TIMEOUT_S``) for the whole fetch, redirects included; the
  body is streamed and stopped at ``MAX_BYTES`` whatever ``Content-Length`` says;
  only ``text/html`` and ``text/plain`` are read.

Page text is untrusted: it can say anything, including things that read like
instructions. This module only cleans it (no scripts, styles, navigation or
control characters); the caller labels it as the page's words.

Stdlib + ``requests``/``urllib3`` only. Imports nothing from the project.
"""
from __future__ import annotations

import codecs
import ipaddress
import re
import socket
import time
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.util import parse_url

TIMEOUT_S = 10.0
MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 5
ALLOWED_TYPES = frozenset({"text/html", "text/plain"})
_CHUNK = 16 * 1024
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

LOCAL_REFUSAL = ("That address points at this machine or a private network, "
                 "so I won't open it. I only read pages on the public web.")


class Refused(Exception):
    """The page can't or won't be read. ``str(e)`` is one plain sentence."""


class _BlockedPeer(ValueError):
    """Raised from inside a connection whose socket landed on a local address.
    A ValueError, not an OSError, so nothing on the way up retries it."""


@dataclass
class Page:
    url: str      # the final URL, after redirects
    site: str     # its host, without "www.", for naming the source
    title: str
    text: str


# --- the address check ------------------------------------------------------

def is_public_ip(ip: str) -> bool:
    """True only for an address on the public internet. Anything unparseable
    counts as not public."""
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
    except ValueError:
        return False
    candidates = [addr]
    if addr.version == 6:
        # An IPv4 address carried inside IPv6 has to pass on its own too.
        if addr.ipv4_mapped:
            candidates.append(addr.ipv4_mapped)
        if addr.sixtofour:
            candidates.append(addr.sixtofour)
        if addr.teredo:
            candidates.extend(addr.teredo)
        if addr in _NAT64:
            candidates.append(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
    for a in candidates:
        if (not a.is_global or a.is_loopback or a.is_private or a.is_link_local
                or a.is_multicast or a.is_reserved or a.is_unspecified
                or getattr(a, "is_site_local", False)):
            return False
    return True


def _resolve(host: str, port: int) -> list[str]:
    """Every address the host resolves to. Tests replace this."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def check_url(url: str) -> str:
    """Raise ``Refused`` unless ``url`` is an http(s) link whose host resolves
    only to public addresses. Returns the host."""
    if not isinstance(url, str) or not url.strip():
        raise Refused("I need a full web link to read, starting with http or https.")
    url = url.strip()
    # Whitespace, control characters and backslashes are where URL parsers
    # disagree with each other; a real link never needs them.
    if any(c <= " " or c == "\\" or c == "\x7f" for c in url):
        raise Refused("That link has spaces or odd characters in it, so I won't open it.")
    try:
        # urllib3's parser, because it is what requests will actually connect with.
        u = parse_url(url)
    except Exception:
        raise Refused("That doesn't look like a web link I can open.") from None
    scheme = (u.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise Refused("I can only read http and https web pages, not files or other kinds of links.")
    if u.auth:
        raise Refused("That link has a username or password in it, so I won't open it.")
    host = (u.host or "").strip("[]").rstrip(".")
    if not host:
        raise Refused("That link has no site in it.")
    port = u.port or (443 if scheme == "https" else 80)
    try:
        addrs = _resolve(host, port)
    except (OSError, UnicodeError):
        raise Refused(f"I couldn't find the site {host}.") from None
    if not addrs or not all(is_public_ip(a) for a in addrs):
        raise Refused(LOCAL_REFUSAL)
    return host


# --- the same check on the live socket (DNS rebinding) ----------------------

def _check_peer(sock) -> None:
    try:
        peer = sock.getpeername()[0]
    except OSError:
        peer = ""
    if not is_public_ip(peer):
        sock.close()
        raise _BlockedPeer(LOCAL_REFUSAL)


class _CheckedHTTPConnection(HTTPConnection):
    def _new_conn(self):
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _CheckedHTTPSConnection(HTTPSConnection):
    def _new_conn(self):
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _CheckedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _CheckedHTTPConnection


class _CheckedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _CheckedHTTPSConnection


class _PublicOnlyAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _CheckedHTTPPool, "https": _CheckedHTTPSPool}


def _make_session() -> requests.Session:
    """A session that never uses a proxy or .netrc from the environment and
    checks the peer of every socket it opens. Tests replace this."""
    s = requests.Session()
    s.trust_env = False
    adapter = _PublicOnlyAdapter(max_retries=0)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


# --- text extraction --------------------------------------------------------

_SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head",
                   "nav", "header", "footer", "aside", "iframe", "object"})
_BLOCK = frozenset({"p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table",
                    "section", "article", "main", "blockquote", "pre", "hr",
                    "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "figcaption"})


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        elif tag in _SKIP:
            self._skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip:
            # A line break in HTML source is just a space; real breaks come
            # from the block tags above.
            self.parts.append(re.sub(r"\s+", " ", data))


def clean_text(text: str) -> str:
    """Drop control and invisible format characters (zero-width, bidi
    overrides), squeeze spaces, and collapse blank lines."""
    keep = []
    for ch in text:
        if ch in "\n\t":
            keep.append(" " if ch == "\t" else ch)
        elif unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn"):
            continue
        else:
            keep.append(ch)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in "".join(keep).split("\n")]
    return "\n".join(ln for ln in lines if ln)


def html_to_text(html: str) -> tuple[str, str]:
    """(title, text) from an HTML document."""
    p = _TextParser()
    try:
        p.feed(html)
        p.close()
    except Exception:
        pass  # keep whatever was parsed before the markup went bad
    return clean_text(" ".join(p.title_parts)), clean_text("".join(p.parts))


# --- the fetch --------------------------------------------------------------

def _charset(content_type: str, body: bytes) -> str:
    m = re.search(r"charset=[\"']?([\w.:-]+)", content_type, re.I)
    if not m:
        m = re.search(rb"<meta[^>]+charset=[\"']?([\w.:-]+)", body[:2048], re.I)
    name = m.group(1) if m else "utf-8"
    if isinstance(name, bytes):
        name = name.decode("ascii", "replace")
    try:
        return codecs.lookup(name).name
    except LookupError:
        return "utf-8"


def _kind_refusal(mime: str) -> str:
    if mime == "application/pdf":
        return "That link is a PDF, and I can only read web pages and plain text."
    if mime.startswith("image/"):
        return "That link is an image, and I can only read web pages and plain text."
    if mime.startswith(("audio/", "video/")):
        return "That link is audio or video, and I can only read web pages and plain text."
    what = f" ({mime})" if mime else ""
    return f"That link isn't a web page{what}, and I can only read web pages and plain text."


def _site(host: str) -> str:
    host = host.lower()
    return host[4:] if host.startswith("www.") else host


def fetch_page(url: str) -> Page:
    """Fetch one public page and return its readable text. Raises ``Refused``."""
    deadline = time.monotonic() + TIMEOUT_S
    session = _make_session()
    try:
        current = url.strip() if isinstance(url, str) else url
        for _hop in range(MAX_REDIRECTS + 1):
            host = check_url(current)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Refused(f"The page took longer than {TIMEOUT_S:g} seconds, so I gave up.")
            try:
                r = session.get(current, stream=True, allow_redirects=False,
                                timeout=remaining,
                                headers={"User-Agent": _UA,
                                         "Accept": "text/html,text/plain;q=0.9",
                                         "Accept-Encoding": "identity"})
            except _BlockedPeer:
                raise Refused(LOCAL_REFUSAL) from None
            except requests.Timeout:
                raise Refused(f"The page took longer than {TIMEOUT_S:g} seconds, so I gave up.") from None
            except requests.RequestException as e:
                if isinstance(getattr(e, "__context__", None), _BlockedPeer):
                    raise Refused(LOCAL_REFUSAL) from None
                raise Refused(f"I couldn't reach {host}.") from None
            try:
                if r.status_code in _REDIRECTS:
                    loc = r.headers.get("Location")
                    if not loc:
                        raise Refused(f"{_site(host)} sent a redirect with nowhere to go.")
                    current = urljoin(current, loc)
                    continue
                return _read_body(r, current, host, deadline)
            finally:
                r.close()
        raise Refused(f"That link redirected more than {MAX_REDIRECTS} times, so I stopped.")
    finally:
        session.close()


def _read_body(r, url: str, host: str, deadline: float) -> Page:
    if r.status_code >= 400:
        raise Refused(f"{_site(host)} answered with an error ({r.status_code}).")
    ctype = r.headers.get("Content-Type") or ""
    mime = ctype.split(";", 1)[0].strip().lower()
    if mime not in ALLOWED_TYPES:
        raise Refused(_kind_refusal(mime))
    too_big = f"That page is over {MAX_BYTES // (1024 * 1024)} MB, too big for me to read."
    try:
        if int(r.headers.get("Content-Length") or 0) > MAX_BYTES:
            raise Refused(too_big)
    except ValueError:
        pass
    body = bytearray()
    try:
        for chunk in r.iter_content(chunk_size=_CHUNK):
            if not chunk:
                continue
            body += chunk
            if len(body) > MAX_BYTES:
                raise Refused(too_big)
            if time.monotonic() > deadline:
                raise Refused(f"The page took longer than {TIMEOUT_S:g} seconds, so I gave up.")
    except requests.RequestException:
        raise Refused(f"The connection to {_site(host)} broke while reading the page.") from None
    raw = bytes(body)
    text = raw.decode(_charset(ctype, raw), errors="replace")
    if mime == "text/html":
        title, text = html_to_text(text)
    else:
        title, text = "", clean_text(text)
    return Page(url=url, site=_site(host), title=title, text=text)
