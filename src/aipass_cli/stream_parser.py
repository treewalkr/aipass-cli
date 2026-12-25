"""Incremental parser for Google Discovery Engine streamed JSON array responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass(frozen=True)
class StreamEvent:
    kind: str  # "thought" | "text" | "session" | "citation" | "state" | "error"
    text: str = ""
    session_name: str = ""
    title: str = ""
    url: str = ""
    state: str = ""


class JsonArrayStreamParser:
    """Incrementally parses top-level JSON objects from a streamed JSON array ``[{...}, {...}]``."""

    def __init__(self) -> None:
        self._buf = ""
        self._decoder = json.JSONDecoder()
        self._started = False

    def feed(self, chunk: str) -> Iterator[dict[str, Any]]:
        if not chunk:
            return
        self._buf += chunk
        while True:
            self._buf = self._buf.lstrip()
            if not self._buf:
                return

            if not self._started:
                if self._buf.startswith(")]}'"):
                    nl = self._buf.find("\n")
                    if nl == -1:
                        return
                    self._buf = self._buf[nl + 1 :]
                    continue
                if self._buf[0] == "[":
                    self._buf = self._buf[1:]
                    self._started = True
                    continue
                if self._buf[0] == "{":
                    # Single non-array JSON object (e.g., error payload)
                    self._started = True
                else:
                    return

            if self._buf[0] in (",", "]"):
                ch = self._buf[0]
                self._buf = self._buf[1:]
                if ch == "]":
                    return
                continue

            try:
                obj, idx = self._decoder.raw_decode(self._buf)
            except json.JSONDecodeError:
                # Incomplete JSON object — wait for more bytes from the stream.
                return

            self._buf = self._buf[idx:]
            if isinstance(obj, dict):
                yield obj


def is_keepalive(chunk: dict[str, Any]) -> bool:
    """An empty message the server sends while it has nothing to say, or is stuck."""
    resp = chunk.get("streamAssistResponse")
    return isinstance(resp, dict) and "keepalive" in resp and "answer" not in resp


def extract_events(chunk: dict[str, Any]) -> list[StreamEvent]:
    """Extract normalized display events from a single ``widgetStreamAssist`` chunk."""
    events: list[StreamEvent] = []

    if "error" in chunk and isinstance(chunk["error"], dict):
        err = chunk["error"]
        msg = err.get("message") or str(err)
        events.append(StreamEvent(kind="error", text=msg))
        return events

    resp = chunk.get("streamAssistResponse")
    if not isinstance(resp, dict):
        return events

    session_info = resp.get("sessionInfo")
    if isinstance(session_info, dict) and session_info.get("session"):
        events.append(StreamEvent(kind="session", session_name=session_info["session"]))

    answer = resp.get("answer")
    if not isinstance(answer, dict):
        return events

    seen_urls: set[str] = set()
    for reply in answer.get("replies") or []:
        if not isinstance(reply, dict):
            continue
        gc = reply.get("groundedContent")
        if not isinstance(gc, dict):
            continue

        # Text / thought content
        content = gc.get("content")
        if isinstance(content, dict):
            text = content.get("text")
            if isinstance(text, str) and text:
                if content.get("thought"):
                    events.append(StreamEvent(kind="thought", text=text))
                else:
                    events.append(StreamEvent(kind="text", text=text))

        # Grounding citations (when web/enterprise search is used)
        tgm = gc.get("textGroundingMetadata")
        if isinstance(tgm, dict):
            for ref in tgm.get("references") or []:
                if not isinstance(ref, dict):
                    continue
                doc = ref.get("documentMetadata") or {}
                url = doc.get("uri") or doc.get("url") or ref.get("uri") or ""
                title = doc.get("title") or ref.get("title") or url
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    events.append(StreamEvent(kind="citation", title=title, url=url))

    skipped_reasons = answer.get("assistSkippedReasons")
    if isinstance(skipped_reasons, list) and skipped_reasons:
        reasons_str = ", ".join(str(r) for r in skipped_reasons)
        events.append(StreamEvent(kind="error", text=f"Response skipped by server ({reasons_str})"))

    state = answer.get("state")
    if isinstance(state, str) and state:
        events.append(StreamEvent(kind="state", state=state))

    return events
