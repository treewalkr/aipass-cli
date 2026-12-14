import base64
import hashlib
import hmac
import json
import time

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
