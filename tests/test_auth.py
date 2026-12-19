import base64
import hashlib
import hmac
import json
import time

import httpx
import pytest

from aipass_cli.auth import AuthError, AuthState, parse_gemini_enterprise_url


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    padded = text.replace("-", "+").replace("_", "/")
    padded += "=" * (-len(padded) % 4)
    return base64.b64decode(padded)


def test_parse_gemini_enterprise_url():
    url = "https://vertexaisearch.cloud.google/us/home/cid/00000000-1111-2222-3333-444444444444/r/session/123?csesidx=123456789"
    origin, loc, cid, csesidx = parse_gemini_enterprise_url(url)
    assert origin == "https://vertexaisearch.cloud.google"
    assert loc == "us"
    assert cid == "00000000-1111-2222-3333-444444444444"
    assert csesidx == "123456789"


def test_mint_jwt_valid_signature():
    raw_key = b"0123456789abcdef0123456789abcdef"  # 32 bytes
    exp_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    state = AuthState(
        origin="https://vertexaisearch.cloud.google",
        location="us",
        config_id="00000000-1111-2222-3333-444444444444",
        csesidx="123456789",
        xsrf_token=_b64u_encode(raw_key),
        key_id="kid-test",
        issued_at="2026-01-01T00:00:00Z",
        expiration_time=exp_iso,
    )
    assert state.is_valid()
    token = state.mint_jwt()
    h_b64, p_b64, s_b64 = token.split(".")

    header = json.loads(_b64u_decode(h_b64))
    payload = json.loads(_b64u_decode(p_b64))
    assert header == {"alg": "HS256", "typ": "JWT", "kid": "kid-test"}
    assert payload["iss"] == "https://vertexaisearch.cloud.google"
    assert payload["aud"] == "https://content-us-discoveryengine.googleapis.com"
    assert payload["sub"] == "csesidx/123456789"
    assert payload["exp"] - payload["iat"] == 300

    expected_sig = hmac.new(raw_key, f"{h_b64}.{p_b64}".encode(), hashlib.sha256).digest()
    assert _b64u_decode(s_b64) == expected_sig


def test_mint_jwt_expired_raises():
    raw_key = b"0123456789abcdef0123456789abcdef"
    exp_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60))
    state = AuthState(
        origin="https://vertexaisearch.cloud.google",
        location="us",
        config_id="cfg",
        csesidx="123",
        xsrf_token=_b64u_encode(raw_key),
        key_id="kid",
        issued_at="2026-01-01T00:00:00Z",
        expiration_time=exp_iso,
    )
    assert not state.is_valid()
    with pytest.raises(AuthError):
        state.mint_jwt()


def test_refresh_reads_from_temp_copy_when_tab_asleep(monkeypatch, tmp_path):
    from aipass_cli import auth

    url = "https://vertexaisearch.cloud.google.com/u/0/home/cid/abc"
    calls: list[list[str]] = []

    def fake_run(args, timeout=25.0):
        calls.append(args)
        if args[3:4] == ["tab"]:
            raise auth.AuthError("Ardia command failed: ✗ tab is open in Ardia but its page isn't loaded (tab_asleep)")
        return ""

    fetches = iter([{"error": "unused"}, {"error": "signed out"}])
    monkeypatch.setattr(auth, "_run_ardia", fake_run)
    monkeypatch.setattr(auth, "_list_ardia_tabs", lambda: [{"id": "t1", "url": url}])
    monkeypatch.setattr(auth, "_fetch_xsrf_from_selected_tab", lambda session: next(fetches))
    import pytest

    with pytest.raises(auth.AuthError, match="unused"):
        auth.AuthManager(cache_path=tmp_path / "a.json").refresh()
    assert ["browse", "--session", auth.ARDIA_SESSION_NAME, "open", url] in calls
    assert calls[-1][3:] == ["close"]


ORIGIN = "https://vertexaisearch.cloud.google"
COOKIES = {"__Secure-C_SES": "ses-value", "__Host-C_OSES": "oses-value"}


def _iso(offset_seconds: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + offset_seconds))


def _state(**overrides):
    fields = dict(
        origin=ORIGIN,
        location="us",
        config_id="cfg",
        csesidx="123",
        xsrf_token=_b64u_encode(b"0123456789abcdef0123456789abcdef"),
        key_id="old-kid",
        issued_at=_iso(-7200),
        expiration_time=_iso(-3600),
        home_url=f"{ORIGIN}/us/home/cid/cfg?csesidx=123",
        cookies=dict(COOKIES),
        login_expires=_iso(80000),
    )
    fields.update(overrides)
    return AuthState(**fields)


def _no_ardia(monkeypatch):
    from aipass_cli import auth

    def boom(*_a, **_k):
        raise AssertionError("Ardia must not be used")

    monkeypatch.setattr(auth, "_run_ardia", boom)
    monkeypatch.setattr(auth, "_list_ardia_tabs", boom)


def _key_response(**extra_headers):
    body = ")]}'\n" + json.dumps(
        {"xsrfToken": "new-key", "keyId": "new-kid", "issuedAt": _iso(0), "expirationTime": _iso(3600)}
    )
    return httpx.Response(200, text=body, headers=extra_headers)


def test_refresh_uses_saved_login_without_ardia(monkeypatch, tmp_path):
    from aipass_cli import auth

    _no_ardia(monkeypatch)
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return _key_response()

    manager = auth.AuthManager(cache_path=tmp_path / "a.json", transport=httpx.MockTransport(handler))
    manager.save_cached(_state())

    state = manager.refresh()

    assert (state.xsrf_token, state.key_id) == ("new-key", "new-kid")
    assert state.is_valid() and state.cookies == COOKIES and state.csesidx == "123"
    assert str(seen[0].url) == f"{ORIGIN}/auth/getoxsrf?csesidx=123"
    assert seen[0].headers["cookie"] == "__Secure-C_SES=ses-value; __Host-C_OSES=oses-value"
    assert manager.load_cached() == state
    assert (tmp_path / "a.json").stat().st_mode & 0o777 == 0o600


def test_refresh_keeps_reissued_cookies(monkeypatch, tmp_path):
    from aipass_cli import auth

    _no_ardia(monkeypatch)
    transport = httpx.MockTransport(
        lambda request: _key_response(**{"set-cookie": "__Host-C_OSES=rotated; Path=/; Secure; HttpOnly"})
    )
    manager = auth.AuthManager(cache_path=tmp_path / "a.json", transport=transport)
    manager.save_cached(_state())

    assert manager.refresh().cookies == {"__Secure-C_SES": "ses-value", "__Host-C_OSES": "rotated"}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401, text=")]}'\n" + '{"message":"Invalid csesidx.","status":"INVALID_CSESIDX"}'),
        httpx.Response(302, headers={"location": "https://auth.cloud.google/refreshcookies"}),
        httpx.Response(200, text="<html>sign in</html>"),
    ],
)
def test_refresh_falls_back_to_ardia_when_login_expired(monkeypatch, tmp_path, response):
    from aipass_cli import auth

    manager = auth.AuthManager(
        cache_path=tmp_path / "a.json", transport=httpx.MockTransport(lambda request: response)
    )
    manager.save_cached(_state())
    fresh = _state(csesidx="456", key_id="from-ardia", expiration_time=_iso(3600))
    monkeypatch.setattr(manager, "login", lambda: fresh)
    assert manager.refresh() is fresh

    def closed():
        raise auth.AuthError("Ardia browser is not running or not reachable.")

    monkeypatch.setattr(manager, "login", closed)
    with pytest.raises(auth.AuthError, match="ge login"):
        manager.refresh()


def test_refresh_network_error_is_not_a_logout(monkeypatch, tmp_path):
    from aipass_cli import auth

    _no_ardia(monkeypatch)

    def handler(request):
        raise httpx.ConnectError("offline")

    manager = auth.AuthManager(cache_path=tmp_path / "a.json", transport=httpx.MockTransport(handler))
    manager.save_cached(_state())
    with pytest.raises(auth.AuthError, match="Could not reach"):
        manager.refresh()
    assert manager.load_cached().cookies == COOKIES


def test_refresh_adopts_newer_key_saved_by_another_process(monkeypatch, tmp_path):
    from aipass_cli import auth

    _no_ardia(monkeypatch)

    def handler(request):
        raise AssertionError("no network call expected")

    manager = auth.AuthManager(cache_path=tmp_path / "a.json", transport=httpx.MockTransport(handler))
    manager._state = _state()
    newer = _state(csesidx="456", key_id="other-process", issued_at=_iso(-10), expiration_time=_iso(3590))
    manager.save_cached(newer)

    assert manager.refresh() == newer


def test_login_saves_cookies_from_ardia(monkeypatch, tmp_path):
    from aipass_cli import auth

    url = f"{ORIGIN}/us/home/cid/abc-123?csesidx=789"
    expires = int(time.time()) + 86400
    cookie_dump = json.dumps(
        {
            "success": True,
            "data": {
                "cookies": [
                    {"name": "__Secure-C_SES", "value": "ses", "expires": expires},
                    {"name": "__Host-C_OSES", "value": "oses", "expires": -1},
                    {"name": "NID", "value": "tracking", "expires": expires},
                ]
            },
        }
    )
    calls: list[list[str]] = []

    def fake_run(args, timeout=25.0):
        calls.append(args)
        return cookie_dump if args[3:5] == ["cookies", "get"] else ""

    key = {"xsrfToken": "k", "keyId": "kid", "issuedAt": _iso(0), "expirationTime": _iso(3600)}
    monkeypatch.setattr(auth, "_run_ardia", fake_run)
    monkeypatch.setattr(auth, "_list_ardia_tabs", lambda: [{"id": "t1", "url": url}])
    monkeypatch.setattr(
        auth,
        "_fetch_xsrf_from_selected_tab",
        lambda session: {"origin": ORIGIN, "location": "us", "configId": "abc-123", "csesidx": "789",
                         "homeUrl": url, "data": key},
    )
    manager = auth.AuthManager(cache_path=tmp_path / "a.json")

    state = manager.login()

    assert state.cookies == {"__Secure-C_SES": "ses", "__Host-C_OSES": "oses"}
    assert state.has_login and auth.parse_iso_epoch(state.login_expires) == expires
    assert manager.load_cached() == state
    assert not any(args[3:4] == ["close"] for args in calls)  # the user's own tab stays open


def test_login_without_readable_cookies_still_returns_key(monkeypatch, tmp_path):
    from aipass_cli import auth

    key = {"xsrfToken": "k", "keyId": "kid", "issuedAt": _iso(0), "expirationTime": _iso(3600)}
    monkeypatch.setattr(auth, "_run_ardia", lambda args, timeout=25.0: "")
    monkeypatch.setattr(auth, "_list_ardia_tabs", lambda: [{"id": "t1", "url": f"{ORIGIN}/us/home/cid/abc"}])
    monkeypatch.setattr(
        auth,
        "_fetch_xsrf_from_selected_tab",
        lambda session: {"origin": ORIGIN, "configId": "abc", "csesidx": "1", "data": key},
    )
    state = auth.AuthManager(cache_path=tmp_path / "a.json").login()
    assert state.is_valid() and not state.has_login


def test_old_cache_without_cookies_still_loads(tmp_path):
    from aipass_cli import auth

    fields = {k: v for k, v in _state().__dict__.items() if k not in ("cookies", "login_expires")}
    (tmp_path / "a.json").write_text(json.dumps(fields))
    cached = auth.AuthManager(cache_path=tmp_path / "a.json").load_cached()
    assert cached is not None and not cached.has_login


def test_logout_forgets_saved_login(tmp_path):
    from aipass_cli import auth

    manager = auth.AuthManager(cache_path=tmp_path / "a.json")
    manager.save_cached(_state())
    manager.logout()
    manager.logout()  # already gone: still fine
    assert manager.load_cached() is None
