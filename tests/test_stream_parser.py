from aipass_cli.models import DEFAULT_MODELS, parse_models_from_widget_config, resolve_model
from aipass_cli.stream_parser import JsonArrayStreamParser, extract_events


def test_json_array_stream_parser_chunked():
    parser = JsonArrayStreamParser()
    wire = '[\n{"a": 1, "text": "hello, [world]"},\n{"b": 2}\n]'
    got = []
    # Feed 3 characters at a time to exercise partial buffering
    for i in range(0, len(wire), 3):
        got.extend(parser.feed(wire[i : i + 3]))
    assert got == [{"a": 1, "text": "hello, [world]"}, {"b": 2}]


def test_extract_events_thought_text_citation():
    chunk = {
        "streamAssistResponse": {
            "sessionInfo": {"session": "collections/default/sessions/99"},
            "answer": {
                "state": "IN_PROGRESS",
                "replies": [
                    {
                        "groundedContent": {
                            "content": {"role": "model", "text": "**Thinking**", "thought": True}
                        }
                    },
                    {
                        "groundedContent": {
                            "content": {"role": "model", "text": "Hello!"},
                            "textGroundingMetadata": {
                                "references": [
                                    {
                                        "documentMetadata": {
                                            "title": "Docs",
                                            "uri": "https://example.com/docs",
                                        }
                                    }
                                ]
                            },
                        }
                    },
                ],
            },
        }
    }
    events = extract_events(chunk)
    kinds = [e.kind for e in events]
    assert kinds == ["session", "thought", "text", "citation", "state"]
    assert events[0].session_name == "collections/default/sessions/99"
    assert events[1].text == "**Thinking**"
    assert events[2].text == "Hello!"
    assert events[3].url == "https://example.com/docs"
    assert events[4].state == "IN_PROGRESS"


def test_extract_events_skipped_reason():
    chunk = {
        "streamAssistResponse": {
            "answer": {
                "state": "SKIPPED",
                "assistSkippedReasons": ["NON_ASSIST_SEEKING_QUERY_IGNORED"],
            }
        }
    }
    events = extract_events(chunk)
    assert any(e.kind == "error" and "NON_ASSIST_SEEKING_QUERY_IGNORED" in e.text for e in events)


def test_build_stream_payload_requests_assist():
    from aipass_cli.client import GeminiEnterpriseClient

    client = GeminiEnterpriseClient()
    try:
        payload = client.build_stream_payload(
            config_id="cfg-1",
            prompt="Ping",
            session_name="collections/default/sessions/1",
        )
        req = payload["streamAssistRequest"]
        assert req["assistSkippingMode"] == "REQUEST_ASSIST"
        assert req["query"] == {"parts": [{"text": "Ping"}]}
    finally:
        client.close()


def test_parse_and_resolve_models():
    payload = {
        "anonymousWidgetConfig": {
            "modelConfigInfo": {
                "resolvedModels": [
                    {"displayName": "Auto", "description": "Auto"},
                    {"modelId": "gemini-4-neon", "displayName": "Gemini 4 Neon", "label": "4 Neon"},
                ]
            }
        }
    }
    models = parse_models_from_widget_config(payload)
    assert len(models) == 2
    assert resolve_model("auto", models) == models[0]
    assert resolve_model("neon", models) == models[1]
    assert resolve_model("2", models) == models[1]
    assert resolve_model("3.5-flash", DEFAULT_MODELS).model_id == "gemini-3.5-flash"
