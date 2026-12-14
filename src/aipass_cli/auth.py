"""Authentication manager for Gemini Enterprise via Ardia browser bridge.

Fetches a short-lived XSRF signing key from ``/auth/getoxsrf`` inside the
user's authenticated Ardia browser session, caches it locally (0600), and
mints HS256 JWT bearer tokens in pure Python for direct Discovery Engine
API calls.
"""

from __future__ import annotations

import threading

import base64
import hashlib
import hmac
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "aipass-cli"
AUTH_CACHE_FILE = DEFAULT_CACHE_DIR / "auth.json"
ARDIA_SESSION_NAME = "aipass-cli-auth"
EXPIRY_MARGIN_SECONDS = 120


class AuthError(RuntimeError):
    """Raised when Gemini Enterprise authentication fails or cannot be refreshed."""


@dataclass
class AuthState:
    origin: str
    location: str
    config_id: str
    csesidx: str
    xsrf_token: str
    key_id: str
    issued_at: str
    expiration_time: str
    home_url: str = ""

    @property
    def api_origin(self) -> str:
        loc = self.location or "us"
        if loc == "global":
            return "https://content-discoveryengine.googleapis.com"
        return f"https://content-{loc}-discoveryengine.googleapis.com"

    @property
    def api_base(self) -> str:
        loc = self.location or "us"
        return f"{self.api_origin}/v1alpha/locations/{loc}"

    @property
    def expires_at_epoch(self) -> int:
        return parse_iso_epoch(self.expiration_time)

    def is_valid(self, margin_seconds: int = EXPIRY_MARGIN_SECONDS) -> bool:
        try:
            return int(time.time()) < (self.expires_at_epoch - margin_seconds)
        except Exception:
            return False

    def mint_jwt(self, audience: str | None = None, ttl_seconds: int = 300) -> str:
        """Mint an HS256 JWT matching Gemini Enterprise's browser signer."""
        now = int(time.time())
        remaining = self.expires_at_epoch - now
        if remaining <= 30:
            raise AuthError("Cached XSRF token is expired or about to expire.")

        aud = audience or self.api_origin
        exp = now + min(ttl_seconds, remaining)
        header = {"alg": "HS256", "typ": "JWT", "kid": self.key_id}
        payload = {
            "iss": self.origin,
            "aud": aud,
            "sub": f"csesidx/{self.csesidx}",
            "iat": now,
            "exp": exp,
            "nbf": now,
        }
        signing_input = (
            f"{_b64u_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
            f"{_b64u_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
        )
        key = _b64u_decode(self.xsrf_token)
        if len(key) < 32:
            raise AuthError("Invalid XSRF signing key length (<32 bytes).")
        sig = hmac.new(key, signing_input.encode("utf-8"), hashlib.sha256).digest()
        return f"{signing_input}.{_b64u_encode(sig)}"


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    padded = text.replace("-", "+").replace("_", "/")
    padded += "=" * (-len(padded) % 4)
    return base64.b64decode(padded)


def parse_iso_epoch(value: str) -> int:
    """Parse an ISO-8601 UTC timestamp (with optional fractional seconds) to epoch seconds."""
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def parse_gemini_enterprise_url(url: str) -> tuple[str, str, str | None, str | None]:
    """Extract (origin, location, config_id, csesidx) from a Gemini Enterprise URL."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    loc_match = re.match(r"^/([a-z0-9-]+)/home/", parsed.path, re.IGNORECASE)
    location = loc_match.group(1).lower() if loc_match else "us"
    cid_match = re.search(r"/cid/([0-9a-f-]{8,})", parsed.path, re.IGNORECASE)
    config_id = cid_match.group(1) if cid_match else None
    qs = parse_qs(parsed.query)
    csesidx = qs.get("csesidx", [None])[0]
    return origin, location, config_id, csesidx


def _strip_ardia_output(raw: str) -> str:
    """Strip Ardia's untrusted-content markers and trailing tips from eval output."""
    lines = []
    for line in raw.splitlines():
        if line.startswith("<<<UNTRUSTED_PAGE_CONTENT") or line.startswith(
            "<<<END_UNTRUSTED_PAGE_CONTENT"
        ):
            continue
        if line.startswith("→ tip:"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _run_ardia(args: list[str], timeout: float = 25.0) -> str:
    try:
        proc = subprocess.run(
            ["ardia", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AuthError(
            "Could not find the `ardia` CLI in PATH. Make sure Ardia is installed and running."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AuthError("Timed out waiting for Ardia browser response.") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        if proc.returncode == 2:
            raise AuthError(
                "Ardia browser is not running or not reachable. Open Ardia and try again."
            )
        raise AuthError(f"Ardia command failed (`ardia {' '.join(args[:3])}`): {detail}")
    return proc.stdout


def _is_tab_asleep(exc: AuthError) -> bool:
    text = str(exc)
    return "tab_asleep" in text or "isn't loaded" in text


def _list_ardia_tabs() -> list[dict[str, Any]]:
    raw = _run_ardia(["call", "tabs.list", "--json"])
    data = json.loads(raw)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("tabs"), list):
        return data["tabs"]
    return []


def _fetch_xsrf_from_selected_tab(session: str) -> dict[str, Any]:
    js = r"""(async () => {
      const u = new URL(location.href);
      const csesidx = u.searchParams.get('csesidx');
      const cidMatch = u.pathname.match(/\/cid\/([0-9a-f-]+)/i);
      const locMatch = u.pathname.match(/^\/([a-z0-9-]+)\/home\//i);
      if (!csesidx || !cidMatch) {
        return JSON.stringify({error: 'Not on a Gemini Enterprise URL', href: location.href});
      }
      const fetchJson = async (url) => {
        const r = await fetch(url, {credentials: 'include', cache: 'no-cache'});
        if (!r.ok) return {httpStatus: r.status};
        const txt = await r.text();
        return JSON.parse(txt.replace(/^\)\]\}'\n?/, ''));
      };
      let d = await fetchJson('/auth/getoxsrf?csesidx=' + encodeURIComponent(csesidx));
      if (d && d.setocookieUrl) {
        d = await fetchJson(d.setocookieUrl);
      }
      return JSON.stringify({
        origin: u.origin,
        location: locMatch ? locMatch[1].toLowerCase() : 'us',
        configId: cidMatch[1],
        csesidx,
        homeUrl: `${u.origin}/${locMatch ? locMatch[1].toLowerCase() : 'us'}/home/cid/${cidMatch[1]}?csesidx=${encodeURIComponent(csesidx)}`,
        data: d
      });
    })()"""
    raw = _run_ardia(["browse", "--session", session, "eval", js], timeout=25.0)
    cleaned = _strip_ardia_output(raw)
    parsed = json.loads(cleaned)
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    return parsed


class AuthManager:
    """Loads, caches, and refreshes Gemini Enterprise auth via Ardia."""

    def __init__(self, cache_path: Path = AUTH_CACHE_FILE) -> None:
        self.cache_path = cache_path
        self._state: AuthState | None = None

    def load_cached(self) -> AuthState | None:
        if not self.cache_path.exists():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return AuthState(**data)
        except Exception:
            return None

    def save_cached(self, state: AuthState) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.cache_path)

    def get_state(self, force_refresh: bool = False) -> AuthState:
        if not force_refresh:
            if self._state and self._state.is_valid():
                return self._state
            cached = self.load_cached()
            if cached and cached.is_valid():
                self._state = cached
                return cached
        return self.refresh()

    def refresh(self) -> AuthState:
        """Refresh XSRF signing credentials from Ardia without disrupting the user."""
        tabs = _list_ardia_tabs()
        ge_tab = next(
            (
                t
                for t in tabs
                if "vertexaisearch.cloud.google" in (t.get("url") or "")
                and "/cid/" in (t.get("url") or "")
            ),
            None,
        )

        opened_temp_tab = False
        try:
            if ge_tab is not None:
                try:
                    _run_ardia(["browse", "--session", ARDIA_SESSION_NAME, "tab", ge_tab["id"]])
                    result = _fetch_xsrf_from_selected_tab(ARDIA_SESSION_NAME)
                except AuthError as exc:
                    if not _is_tab_asleep(exc):
                        raise
                    # Ardia keeps background tabs unloaded; read from a temporary copy instead.
                    _run_ardia(
                        ["browse", "--session", ARDIA_SESSION_NAME, "open", ge_tab["url"]],
                        timeout=30.0,
                    )
                    opened_temp_tab = True
                    result = _fetch_xsrf_from_selected_tab(ARDIA_SESSION_NAME)
            else:
                cached = self._state or self.load_cached()
                if cached and cached.home_url:
                    _run_ardia(
                        ["browse", "--session", ARDIA_SESSION_NAME, "open", cached.home_url],
                        timeout=30.0,
                    )
                    opened_temp_tab = True
                else:
                    raise AuthError(
                        "No Gemini Enterprise tab found in Ardia.\n"
                        "Open AiPass (https://de.aipass.net/chat) in Ardia and click "
                        "'ใช้งาน Gemini Enterprise', then try again."
                    )
                result = _fetch_xsrf_from_selected_tab(ARDIA_SESSION_NAME)
        finally:
            if opened_temp_tab:
                try:
                    _run_ardia(["browse", "--session", ARDIA_SESSION_NAME, "close"], timeout=10.0)
                except AuthError:
                    pass

        if result.get("error"):
            raise AuthError(
                f"Could not read Gemini Enterprise auth from Ardia ({result['error']}). "
                "Make sure you are signed into Gemini Enterprise in Ardia."
            )

        data = result.get("data") or {}
        required = ("xsrfToken", "keyId", "issuedAt", "expirationTime")
        if not all(data.get(k) for k in required):
            status = data.get("httpStatus")
            raise AuthError(
                f"Gemini Enterprise session appears signed out (HTTP {status or 'unknown'}). "
                "Open AiPass in Ardia and re-enter Gemini Enterprise."
            )

        state = AuthState(
            origin=result["origin"],
            location=result.get("location") or "us",
            config_id=result["configId"],
            csesidx=result["csesidx"],
            xsrf_token=data["xsrfToken"],
            key_id=data["keyId"],
            issued_at=data["issuedAt"],
            expiration_time=data["expirationTime"],
            home_url=result.get("homeUrl", ""),
        )
        self._state = state
        self.save_cached(state)
        return state


class LockedAuth:
    """Serialize auth access so concurrent requests never refresh at the same time."""

    def __init__(self, inner: AuthManager) -> None:
        self._inner = inner
        self._lock = threading.RLock()

    def get_state(self, force_refresh: bool = False) -> AuthState:
        with self._lock:
            return self._inner.get_state(force_refresh=force_refresh)

    def refresh(self) -> AuthState:
        with self._lock:
            return self._inner.refresh()
