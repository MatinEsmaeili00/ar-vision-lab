"""Who may connect. No endpoint that sees camera images or runs a model is open.

* Dashboard: one access token (from `ARVL_ACCESS_TOKEN`, or generated on first start) -> cookie.
* Phone: a one-time pairing code made in the dashboard -> cookie that can only stream into the
  one session it was paired with.

Cookies are signed (HMAC-SHA256), HttpOnly and SameSite=Strict. The signing key is random and
stays in the data directory.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import urlparse

from fastapi import HTTPException, Request, WebSocket

from ..config import Settings

COOKIE = "arvl"
ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L


def _private_file(path: Path, make) -> str:
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = make()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value)
    return value


class Auth:
    def __init__(self, settings: Settings):
        self.s = settings
        self.generated = not settings.access_token
        self.token = settings.access_token or _private_file(
            settings.data_dir / "access_token.txt", lambda: secrets.token_urlsafe(18))
        self.key = _private_file(settings.data_dir / "signing_key.txt", lambda: secrets.token_hex(32)).encode()
        self.codes: dict[str, tuple[str, float]] = {}
        self.attempts: dict[str, deque] = defaultdict(deque)

    # ---- cookies -----------------------------------------------------------
    def issue(self, role: str, session: str = "", ttl: float | None = None) -> str:
        body = {"role": role, "sid": session, "exp": time.time() + (ttl or self.s.login_ttl_s)}
        raw = base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")
        return f"{raw}.{self._sign(raw)}"

    def _sign(self, raw: str) -> str:
        return hmac.new(self.key, raw.encode(), hashlib.sha256).hexdigest()

    def read(self, cookie: str | None) -> dict | None:
        if not cookie or "." not in cookie:
            return None
        raw, sig = cookie.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(raw)):
            return None
        body = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        return body if body["exp"] > time.time() else None

    def check_token(self, token: str) -> bool:
        return hmac.compare_digest(token.encode(), self.token.encode())

    # ---- pairing -----------------------------------------------------------
    def new_code(self, session: str) -> tuple[str, float]:
        now = time.time()
        self.codes = {c: v for c, v in self.codes.items() if v[1] > now}
        code = "".join(secrets.choice(ALPHABET) for _ in range(8))
        self.codes[code] = (session, now + self.s.pairing_ttl_s)
        return code, self.codes[code][1]

    def redeem(self, code: str) -> str | None:
        session, expires = self.codes.pop("".join(code.upper().split()).replace("-", ""), ("", 0))
        return session if expires > time.time() else None

    # ---- limits ------------------------------------------------------------
    def limit(self, what: str, client: str, n: int, per_s: float) -> None:
        q, now = self.attempts[f"{what}:{client}"], time.time()
        while q and q[0] < now - per_s:
            q.popleft()
        if len(q) >= n:
            raise HTTPException(429, "Too many attempts. Wait a minute.")
        q.append(now)
        if len(self.attempts) > 5000:
            self.attempts.clear()

    # ---- checks used by the routes ------------------------------------------
    def origin_ok(self, origin: str | None, host: str | None) -> bool:
        if not origin:
            return True  # not a browser; the cookie or token still has to be valid
        allowed = {o.strip() for o in self.s.allowed_origins.split(",") if o.strip()}
        return urlparse(origin).netloc == host or origin in allowed

    def admin(self, request: Request) -> dict:
        who = self.read(request.cookies.get(COOKIE))
        if who is None or who["role"] != "admin":
            raise HTTPException(401, "Sign in first.")
        if request.method != "GET" and not self.origin_ok(request.headers.get("origin"), request.headers.get("host")):
            raise HTTPException(403, "Wrong origin.")
        return who

    def socket(self, ws: WebSocket, session: str, roles=("admin",)) -> dict | None:
        if not self.origin_ok(ws.headers.get("origin"), ws.headers.get("host")):
            return None
        who = self.read(ws.cookies.get(COOKIE))
        if who is None or who["role"] not in roles:
            return None
        if who["role"] == "camera" and who["sid"] != session:
            return None
        return who
