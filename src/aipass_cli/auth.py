"""Authentication manager for Gemini Enterprise.

``login()`` copies the Gemini Enterprise login cookies out of the user's Ardia
browser once and saves them locally (0600). After that the short-lived XSRF
signing key is fetched from ``/auth/getoxsrf`` over plain HTTP, so Ardia can be
closed until the login itself expires (about a day). HS256 JWT bearer tokens
are minted in pure Python for direct Discovery Engine API calls.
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
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "aipass-cli"
AUTH_CACHE_FILE = DEFAULT_CACHE_DIR / "auth.json"
ARDIA_SESSION_NAME = "aipass-cli-auth"
EXPIRY_MARGIN_SECONDS = 120
# Warn this long before the login runs out. It cannot be extended from here: only entering
# Gemini Enterprise from AiPass creates a new one.
LOGIN_WARN_SECONDS = 2 * 3600
SESSION_COOKIE = "__Secure-C_SES"
LOGIN_COOKIES = (SESSION_COOKIE, "__Host-C_OSES")
XSRF_FIELDS = ("xsrfToken", "keyId", "issuedAt", "expirationTime")
HTTP_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class AuthError(RuntimeError):
    """Raised when Gemini Enterprise authentication fails or cannot be refreshed."""


class LoginExpired(AuthError):
    """Raised when the saved login cookies are no longer accepted."""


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
    # Login cookies saved by `ge login`; with them the key refreshes without a browser.
    cookies: dict[str, str] = field(default_factory=dict)
    login_expires: str = ""  # when the login cookie expires (ISO-8601 UTC), if known

    @property
    def has_login(self) -> bool:
        return all(self.cookies.get(name) for name in LOGIN_COOKIES)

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


def login_warning(seconds_left: float | None) -> str:
    """What to tell the user when the saved login is about to run out, else ""."""
    if seconds_left is None or seconds_left > LOGIN_WARN_SECONDS:
        return ""
    minutes = round(seconds_left / 60)
    when = f"runs out in about {minutes} min" if minutes > 0 else "has run out"
    return (
        f"Your Gemini Enterprise login {when}. To renew it, open AiPass in Ardia, click "
        "'ใช้งาน Gemini Enterprise', then run `ge login`."
    )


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


def _read_login_cookies_from_selected_tab(session: str) -> tuple[dict[str, str], str]:
    """Return the login cookies of the session's tab and when the login expires ("" if unknown)."""
    try:
        data = json.loads(_run_ardia(["browse", "--session", session, "cookies", "get", "--json"]))
    except (AuthError, ValueError):
        return {}, ""
    found: list[Any] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("cookies"), list):
                found.extend(node["cookies"])
            else:
                for value in node.values():
                    walk(value)

    walk(data)
    cookies: dict[str, str] = {}
    expires = ""
    for item in found:
        if not isinstance(item, dict) or item.get("name") not in LOGIN_COOKIES:
            continue
        if not isinstance(item.get("value"), str) or not item["value"]:
            continue
        cookies[item["name"]] = item["value"]
        exp = item.get("expires")
        if item["name"] == SESSION_COOKIE and isinstance(exp, (int, float)) and exp > 0:
            expires = datetime.fromtimestamp(exp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not all(name in cookies for name in LOGIN_COOKIES):
        return {}, ""
    return cookies, expires


def _fetch_xsrf_http(
    state: AuthState, transport: httpx.BaseTransport | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Fetch a new signing key with the saved login cookies, without a browser.

    Returns the key fields and the cookies to keep (the server may reissue them).
    """
    try:
        with httpx.Client(transport=transport, timeout=20.0, follow_redirects=False) as http:
            resp = http.get(
                f"{state.origin}/auth/getoxsrf",
                params={"csesidx": state.csesidx},
                headers={
                    "User-Agent": HTTP_USER_AGENT,
                    "Cookie": "; ".join(f"{k}={v}" for k, v in state.cookies.items()),
                },
            )
    except httpx.HTTPError as exc:
        raise AuthError(f"Could not reach Gemini Enterprise to refresh auth: {exc}") from exc

    if resp.status_code >= 500:
        raise AuthError(f"Gemini Enterprise auth refresh failed (HTTP {resp.status_code}).")
    try:
        data = json.loads(re.sub(r"^\)\]\}'\n?", "", resp.text))
    except ValueError:
        data = None
    if resp.status_code != 200 or not isinstance(data, dict) or not all(data.get(k) for k in XSRF_FIELDS):
        raise LoginExpired(f"Saved Gemini Enterprise login was not accepted (HTTP {resp.status_code}).")

    cookies = dict(state.cookies)
    for name in LOGIN_COOKIES:
        value = resp.cookies.get(name)
        if value:
            cookies[name] = value
    return data, cookies


class AuthManager:
    """Loads, caches, and refreshes Gemini Enterprise auth."""

    def __init__(
        self, cache_path: Path = AUTH_CACHE_FILE, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.cache_path = cache_path
        self._transport = transport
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
        # Holds login cookies: private from the first byte, and a temp name of its own so
        # ge and ge-serve saving at the same time never mix.
        self.cache_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.cache_path.parent, prefix=".auth-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(state), fh, indent=2)
            os.replace(tmp, self.cache_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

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
        """Get a new signing key: over HTTP with the saved login, else from Ardia."""
        disk = self.load_cached()
        if (
            disk
            and self._state
            and disk.is_valid()
            and disk.issued_at > self._state.issued_at
        ):
            # Another process (e.g. `ge login`) already saved a newer key.
            self._state = disk
            return disk

        saved = disk or self._state
        if not (saved and saved.has_login):
            try:
                return self.login()
            except AuthError as exc:
                raise AuthError(f"{exc}\nThen run `ge login`.") from exc
        try:
            data, cookies = _fetch_xsrf_http(saved, self._transport)
        except LoginExpired:
            try:
                return self.login()
            except AuthError as exc:
                raise AuthError(
                    "Your Gemini Enterprise login has expired. Open Gemini Enterprise in Ardia, "
                    f"then run `ge login`.\nDetail: {exc}"
                ) from exc
        state = AuthState(
            **{
                **asdict(saved),
                "xsrf_token": data["xsrfToken"],
                "key_id": data["keyId"],
                "issued_at": data["issuedAt"],
                "expiration_time": data["expirationTime"],
                "cookies": cookies,
            }
        )
        self._state = state
        self.save_cached(state)
        return state

    def login_seconds_left(self) -> float | None:
        """Seconds until the saved login runs out; None when unknown. Reads only the cache file."""
        state = self.load_cached() or self._state
        if state is None or not state.has_login:
            return None
        try:
            return parse_iso_epoch(state.login_expires) - time.time()
        except ValueError:
            return None

    def logout(self) -> None:
        """Forget the saved login and signing key."""
        self._state = None
        self.cache_path.unlink(missing_ok=True)

    def login(self) -> AuthState:
        """Read the login cookies and a signing key from Ardia, and save them."""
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
        cookies: dict[str, str] = {}
        login_expires = ""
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
            if not result.get("error"):
                cookies, login_expires = _read_login_cookies_from_selected_tab(ARDIA_SESSION_NAME)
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
        if not all(data.get(k) for k in XSRF_FIELDS):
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
            cookies=cookies,
            login_expires=login_expires,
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

    def login(self) -> AuthState:
        with self._lock:
            return self._inner.login()

    def login_seconds_left(self) -> float | None:
        return self._inner.login_seconds_left()  # no lock: must not wait for a slow refresh

    def logout(self) -> None:
        with self._lock:
            self._inner.logout()
