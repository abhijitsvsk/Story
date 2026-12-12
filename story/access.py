"""Single-owner authentication for a Story instance behind HTTPS."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass
from time import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from story.db import Database, db_session


COOKIE_NAME = "__Host-story-session"
SESSION_SECONDS = 12 * 60 * 60
ATTEMPT_WINDOW = 5 * 60
MAX_ATTEMPTS = 10
OWNER_ACTOR = "owner:web"
_HASH_PATTERN = re.compile(r"pbkdf2-sha256\$([0-9a-f]{32})\$([0-9a-f]{64})")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


def _password_digest(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 600_000).hex()


def hash_password(password: str) -> str:
    if not 16 <= len(password) <= 1024:
        raise ValueError("Use an owner passphrase between 16 and 1024 characters.")
    salt = secrets.token_hex(16)
    return f"pbkdf2-sha256${salt}${_password_digest(password, salt)}"


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def local_destination(value: str) -> str:
    decoded = unquote(value)
    if decoded.startswith("/") and not decoded.startswith("//") and "\\" not in decoded:
        if not any(ord(char) < 32 for char in decoded):
            return value
    return "/"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class NeonOwnerAuth:
    base_url: str
    owner_email: str

    def __post_init__(self) -> None:
        parsed = urlsplit(self.base_url)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or not host.endswith(".neon.tech") or ".neonauth." not in host
                or parsed.username is not None or parsed.password is not None or parsed.port not in {None, 443}
                or parsed.query or parsed.fragment or not re.fullmatch(r"/[A-Za-z0-9_-]+/auth", parsed.path)):
            raise ValueError("STORY_NEON_AUTH_URL must be the official branch database’s HTTPS Neon Auth URL.")
        if len(self.owner_email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+", self.owner_email):
            raise ValueError("STORY_NEON_AUTH_OWNER_EMAIL must be the verified owner’s email address.")

    def is_owner(self, email: str) -> bool:
        return email.strip().casefold() == self.owner_email.casefold()

    def _post(self, origin: str, path: str, payload: dict[str, str]) -> tuple[int, dict]:
        request = Request(
            self.base_url + path, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json", "Origin": origin},
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=8) as response:
                result = json.loads(response.read(65536))
        except HTTPError as error:
            error.close()
            if error.code in {400, 401, 403, 422}:
                return 401, {}
            return (429 if error.code == 429 else 503), {}
        except (URLError, OSError, ValueError):
            return 503, {}
        return (200, result) if isinstance(result, dict) else (503, {})

    def send_code(self, origin: str) -> int:
        status, result = self._post(origin, "/email-otp/send-verification-otp", {
            "email": self.owner_email, "type": "sign-in",
        })
        return (200 if result.get("success") is True else 503) if status == 200 else status

    def authenticate(self, origin: str, email: str, code: str) -> int:
        if not self.is_owner(email) or not re.fullmatch(r"[0-9]{6}", code):
            return 401
        status, result = self._post(origin, "/sign-in/email-otp", {"email": self.owner_email, "otp": code})
        if status != 200:
            return status
        user = result.get("user")
        if not isinstance(user, dict):
            return 503
        returned_email = user.get("email")
        if (not isinstance(returned_email, str) or returned_email.casefold() != self.owner_email.casefold()
                or user.get("emailVerified") is not True or not user.get("id")):
            return 401
        token = result.get("token")
        return 200 if isinstance(token, str) and token else 503


@dataclass(frozen=True)
class OwnerAccess:
    origin: str
    password_hash: str = ""
    neon_auth: NeonOwnerAuth | None = None

    def __post_init__(self) -> None:
        parsed = urlsplit(self.origin)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment or self.origin != f"https://{parsed.netloc.lower()}"):
            raise ValueError("STORY_PUBLIC_ORIGIN must be a lowercase HTTPS origin without a path.")
        if self.neon_auth is None and not _HASH_PATTERN.fullmatch(self.password_hash):
            raise ValueError("STORY_OWNER_PASSWORD_HASH must come from 'python -m story hash-password'.")

    @classmethod
    def from_environment(cls) -> OwnerAccess | None:
        origin = os.environ.get("STORY_PUBLIC_ORIGIN", "")
        password_hash = os.environ.get("STORY_OWNER_PASSWORD_HASH", "")
        neon_url = os.environ.get("STORY_NEON_AUTH_URL", "").strip().rstrip("/")
        owner_email = os.environ.get("STORY_NEON_AUTH_OWNER_EMAIL", "").strip()
        if neon_url or owner_email:
            return cls(origin, neon_auth=NeonOwnerAuth(neon_url, owner_email))
        return cls(origin, password_hash) if origin or password_hash else None

    @property
    def host(self) -> str:
        return urlsplit(self.origin).hostname or ""

    @property
    def credential_id(self) -> str:
        if self.neon_auth:
            return token_digest(f"neon-auth:{self.neon_auth.base_url}:{self.neon_auth.owner_email.casefold()}")
        return token_digest(self.password_hash)

    def matches_password(self, password: str) -> bool:
        match = _HASH_PATTERN.fullmatch(self.password_hash)
        assert match is not None
        salt, expected = match.groups()
        return bool(password and len(password) <= 1024 and hmac.compare_digest(_password_digest(password, salt), expected))

    def session_active(self, db_path: Database, token: str) -> bool:
        if not _TOKEN_PATTERN.fullmatch(token):
            return False
        with db_session(db_path) as conn:
            return conn.execute(
                "SELECT 1 FROM story_owner_sessions WHERE token_hash = ? AND credential_id = ? AND expires_at > ?",
                (token_digest(token), self.credential_id, time()),
            ).fetchone() is not None

    def _claim_sign_in_attempt(self, db_path: Database, slot: int) -> bool:
        with db_session(db_path) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM story_sign_in_attempts WHERE slot < ?", (slot,))
            attempt = conn.execute(
                "SELECT attempts FROM story_sign_in_attempts WHERE slot = ?", (slot,),
            ).fetchone()
            if attempt and attempt["attempts"] >= MAX_ATTEMPTS:
                return False
            conn.execute(
                "INSERT INTO story_sign_in_attempts (slot, attempts) VALUES (?, 1) "
                "ON CONFLICT (slot) DO UPDATE SET attempts = story_sign_in_attempts.attempts + 1",
                (slot,),
            )
        return True

    def send_owner_code(self, db_path: Database, email: str) -> int:
        if self.neon_auth is None:
            return 404
        if not self.neon_auth.is_owner(email):
            return 200
        if not self._claim_sign_in_attempt(db_path, int(time()) // ATTEMPT_WINDOW):
            return 429
        return self.neon_auth.send_code(self.origin)

    def start_session(self, db_path: Database, credential: str, *, email: str = "") -> tuple[str | None, int]:
        now = time()
        slot = int(now) // ATTEMPT_WINDOW
        if not self._claim_sign_in_attempt(db_path, slot):
            return None, 429
        if self.neon_auth:
            status = self.neon_auth.authenticate(self.origin, email, credential)
            if status != 200:
                return None, status
        elif not self.matches_password(credential):
            return None, 401
        token = secrets.token_urlsafe(32)
        with db_session(db_path) as conn, conn:
            conn.execute("DELETE FROM story_owner_sessions WHERE expires_at <= ? OR credential_id <> ?",
                         (now, self.credential_id))
            conn.execute("INSERT INTO story_owner_sessions VALUES (?, ?, ?)",
                         (token_digest(token), self.credential_id, now + SESSION_SECONDS))
            conn.execute("DELETE FROM story_sign_in_attempts WHERE slot = ?", (slot,))
        return token, 303

    def end_session(self, db_path: Database, token: str) -> None:
        with db_session(db_path) as conn, conn:
            conn.execute("DELETE FROM story_owner_sessions WHERE token_hash = ?", (token_digest(token),))
