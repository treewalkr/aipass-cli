"""Direct streaming HTTP client for Gemini Enterprise (Discovery Engine Widget API)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx

from .auth import AuthError, AuthManager, AuthState
from .models import (
    DEFAULT_MODELS,
    EffortOption,
    ModelOption,
    build_thinking_config,
    parse_models_from_widget_config,
)
from .stream_parser import JsonArrayStreamParser, StreamEvent, extract_events, is_keepalive
from .usage import UsageStore, is_quota_exhausted

API_CLIENT_HEADER = "gemini-enterprise-classic/1.0.0"
# A reply with nothing new for this long is stalled: healthy ones paused for up to 144s, stuck
# ones for 15 minutes until the server gave up.
DEFAULT_STALL_TIMEOUT = 180.0


class ApiError(RuntimeError):
    """Raised when a Gemini Enterprise API call fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SessionSummary:
    name: str
    session_id: str
    display_name: str
    update_time: str = ""
    state: str = ""


@dataclass(frozen=True)
class Turn:
    user_text: str
    assistant_text: str
    thought_text: str = ""


@dataclass(frozen=True)
class SessionDetail:
    name: str
    session_id: str
    display_name: str
    turns: list[Turn] = field(default_factory=list)


def _local_timezone_name() -> str:
    tz = time.tzname[0] if time.tzname else "UTC"
    # Prefer IANA timezone if TZ env var is set
    import os

    return os.environ.get("TZ") or tz or "UTC"


def _extract_session_id(name_or_id: str) -> str:
    return name_or_id.rstrip("/").rsplit("/", 1)[-1]


class GeminiEnterpriseClient:
    """HTTP client talking directly to Gemini Enterprise using self-minted JWT auth."""

    def __init__(
        self,
        auth_manager: AuthManager | None = None,
        timeout: float = 300.0,
        usage: UsageStore | None = None,
        stall_timeout: float = DEFAULT_STALL_TIMEOUT,
    ) -> None:
        self.auth = auth_manager or AuthManager()
        # Counts every widgetStreamAssist request per model (None: don't count).
        self.usage = usage
        self._http = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=stall_timeout, write=timeout, pool=15.0),
            follow_redirects=True,
        )
        # The read timeout sees only silence on the wire. A stuck server keeps sending
        # keepalives, so _stream_message also times how long nothing else has arrived.
        self._stall_timeout = stall_timeout

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> GeminiEnterpriseClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _headers(self, state: AuthState) -> dict[str, str]:
        jwt = state.mint_jwt(audience=state.api_origin)
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {jwt}",
            "X-Goog-Api-Client": API_CLIENT_HEADER,
            "Origin": state.origin,
            "Referer": f"{state.origin}/",
        }

    def _post_json(
        self,
        method: str,
        body: dict[str, Any],
        *,
        retry_on_401: bool = True,
    ) -> dict[str, Any]:
        state = self.auth.get_state()
        try:
            url = f"{state.api_base}/{method}"
            resp = self._http.post(url, headers=self._headers(state), json=body)

            if resp.status_code == 401 and retry_on_401:
                state = self.auth.refresh()
                url = f"{state.api_base}/{method}"
                resp = self._http.post(url, headers=self._headers(state), json=body)
        except httpx.TransportError as exc:
            raise _network_error(method, exc) from exc

        if resp.status_code >= 400:
            raise ApiError(_format_http_error(method, resp), status_code=resp.status_code)

        try:
            data = resp.json()
        except ValueError as exc:
            raise ApiError(f"{method}: the server sent a reply that is not JSON") from exc
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            err = data["error"]
            raise ApiError(
                f"{method}: {err.get('message') or err}",
                status_code=err.get("code"),
            )
        return data

    def list_models(self) -> list[ModelOption]:
        """Fetch the available models configured for this Gemini Enterprise workspace."""
        state = self.auth.get_state()
        try:
            data = self._post_json(
                "lookupWidgetConfig",
                {"widgetConfigId": state.config_id},
            )
            return parse_models_from_widget_config(data)
        except (ApiError, AuthError):
            return list(DEFAULT_MODELS)

    def create_session(self) -> str:
        """Create a new server-side Gemini Enterprise conversation session."""
        state = self.auth.get_state()
        data = self._post_json(
            "widgetCreateSession",
            {
                "configId": state.config_id,
                "additionalParams": {"token": "-"},
                "createSessionRequest": {"session": {}},
            },
        )
        session = data.get("session") or {}
        name = session.get("name")
        if not name:
            raise ApiError("widgetCreateSession did not return a session name.")
        return name

    def list_sessions(self, page_size: int = 20) -> list[SessionSummary]:
        """List recent Gemini Enterprise sessions."""
        state = self.auth.get_state()
        data = self._post_json(
            "widgetListSessions",
            {
                "configId": state.config_id,
                "additionalParams": {"token": "-"},
                "listSessionsRequest": {
                    "pageSize": page_size,
                    "orderBy": "update_time desc",
                },
            },
        )
        raw_sessions = (data.get("listSessionsResponse") or {}).get("sessions") or []
        results: list[SessionSummary] = []
        for s in raw_sessions:
            name = s.get("name") or ""
            if not name:
                continue
            results.append(
                SessionSummary(
                    name=name,
                    session_id=_extract_session_id(name),
                    display_name=s.get("displayName") or "(untitled)",
                    update_time=s.get("updateTime") or "",
                    state=s.get("state") or "",
                )
            )
        return results

    def get_session(self, session_name_or_id: str) -> SessionDetail:
        """Fetch full conversation turns for an existing session."""
        state = self.auth.get_state()
        session_id = _extract_session_id(session_name_or_id)
        data = self._post_json(
            "widgetGetSession",
            {
                "configId": state.config_id,
                "additionalParams": {"token": "-"},
                "getSessionRequest": {
                    "name": session_id,
                    "includeAnswerDetails": True,
                },
            },
        )
        sess = data.get("session") or {}
        turns: list[Turn] = []
        for raw_turn in sess.get("turns") or []:
            user_text = (raw_turn.get("query") or {}).get("text") or ""
            detailed = raw_turn.get("detailedAssistAnswer") or {}
            replies = detailed.get("replies") or []
            thought_parts: list[str] = []
            answer_parts: list[str] = []
            for rep in replies:
                content = (rep.get("groundedContent") or {}).get("content") or {}
                txt = content.get("text")
                if not isinstance(txt, str) or not txt:
                    continue
                if content.get("thought"):
                    thought_parts.append(txt)
                else:
                    answer_parts.append(txt)
            turns.append(
                Turn(
                    user_text=user_text,
                    assistant_text="".join(answer_parts).strip(),
                    thought_text="".join(thought_parts).strip(),
                )
            )
        name = sess.get("name") or session_name_or_id
        return SessionDetail(
            name=name,
            session_id=_extract_session_id(name),
            display_name=sess.get("displayName") or "(untitled)",
            turns=turns,
        )

    def delete_session(self, session_name: str) -> None:
        """Delete a Gemini Enterprise session on the server."""
        state = self.auth.get_state()
        self._post_json(
            "widgetDeleteSession",
            {
                "configId": state.config_id,
                "additionalParams": {"token": "-"},
                "deleteSessionRequest": {"name": session_name},
            },
        )

    def build_stream_payload(
        self,
        *,
        config_id: str,
        prompt: str,
        session_name: str,
        model_id: str = "",
        web_search: bool = True,
        effort: str | EffortOption | None = None,
    ) -> dict[str, Any]:
        tools_spec: dict[str, Any] = {"toolRegistry": "default_tool_registry"}
        if web_search:
            tools_spec["webGroundingSpec"] = {}

        stream_req: dict[str, Any] = {
            "session": session_name,
            # Half of a split emoji (a lone surrogate) cannot be sent as UTF-8.
            "query": {"parts": [{"text": prompt.encode("utf-8", "replace").decode("utf-8")}]},
            "filter": "",
            "fileIds": [],
            "answerGenerationMode": "NORMAL",
            "assistSkippingMode": "REQUEST_ASSIST",
            "toolsSpec": tools_spec,
            "languageCode": "en-US",
            "userMetadata": {"timeZone": _local_timezone_name()},
        }
        if model_id:
            stream_req["assistGenerationConfig"] = {"modelId": model_id}

        thinking_config = build_thinking_config(effort)
        if thinking_config is not None:
            stream_req["generationSpec"] = {"thinkingConfig": thinking_config}

        return {
            "configId": config_id,
            "additionalParams": {"token": "-"},
            "streamAssistRequest": stream_req,
        }

    def stream_message(
        self,
        prompt: str,
        *,
        session_name: str,
        model_id: str = "",
        web_search: bool = True,
        effort: str | EffortOption | None = None,
        retry_on_401: bool = True,
    ) -> Iterator[StreamEvent]:
        """Send a prompt and yield ``StreamEvent`` objects incrementally as they arrive."""
        try:
            yield from self._stream_message(
                prompt, session_name=session_name, model_id=model_id,
                web_search=web_search, effort=effort, retry_on_401=retry_on_401,
            )
        except httpx.TransportError as exc:
            raise _network_error("widgetStreamAssist", exc) from exc

    def _stream_message(
        self,
        prompt: str,
        *,
        session_name: str,
        model_id: str,
        web_search: bool,
        effort: str | EffortOption | None,
        retry_on_401: bool,
    ) -> Iterator[StreamEvent]:
        state = self.auth.get_state()
        payload = self.build_stream_payload(
            config_id=state.config_id,
            prompt=prompt,
            session_name=session_name,
            model_id=model_id,
            web_search=web_search,
            effort=effort,
        )
        url = f"{state.api_base}/widgetStreamAssist"

        with self._http.stream(
            "POST",
            url,
            headers=self._headers(state),
            json=payload,
        ) as resp:
            if resp.status_code == 401 and retry_on_401:
                resp.read()
                self.auth.refresh()
                yield from self.stream_message(
                    prompt,
                    session_name=session_name,
                    model_id=model_id,
                    web_search=web_search,
                    effort=effort,
                    retry_on_401=False,
                )
                return

            if resp.status_code >= 400:
                resp.read()
                err = ApiError(
                    _format_http_error("widgetStreamAssist", resp),
                    status_code=resp.status_code,
                )
                if self.usage is not None and resp.status_code != 401:
                    self.usage.record(model_id, "quota" if is_quota_exhausted(err) else "error")
                raise err
            if self.usage is not None:
                self.usage.record(model_id, "ok")

            parser = JsonArrayStreamParser()
            last_progress = time.monotonic()
            for text_chunk in resp.iter_text():
                for obj in parser.feed(text_chunk):
                    if is_keepalive(obj):
                        quiet = time.monotonic() - last_progress
                        if quiet >= self._stall_timeout:
                            raise ApiError(f"widgetStreamAssist: reply stalled, nothing new for {quiet:.0f}s")
                        continue
                    last_progress = time.monotonic()
                    for ev in extract_events(obj):
                        yield ev


def _network_error(method: str, exc: httpx.TransportError) -> ApiError:
    """A connection failure as an ApiError (no status), so every caller reports or retries it."""
    return ApiError(f"{method}: network error: {str(exc) or type(exc).__name__}")


def _format_http_error(method: str, resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            msg = body["error"].get("message") or json.dumps(body["error"])
            return f"{method} failed (HTTP {resp.status_code}): {msg}"
    except Exception:
        pass
    snippet = (resp.text or "")[:300].strip()
    return f"{method} failed (HTTP {resp.status_code}): {snippet}"
