"""Design C's question, parsing and Gemini request (D23), with no model."""

import io
import json
import subprocess
import sys
import urllib.error

import numpy as np
import pytest

from gaugelens import vlm


def test_importing_design_c_loads_no_model_library() -> None:
    code = "import sys, gaugelens.vlm; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


def test_the_question_gives_the_range_only_in_known_range_mode() -> None:
    assert "from 0 to 10 bar" in vlm.question(0.0, 10.0, "bar", True)
    assert "from 0 to 10" not in vlm.question(0.0, 10.0, "bar", False)
    assert '"min"' in vlm.question(0.0, 10.0, "bar", False)


@pytest.mark.parametrize(
    ("answer", "status", "value"),
    [
        ('{"status": "ok", "value": 4.2}', "ok", 4.2),
        ('```json\n{"status": "ok", "value": 7}\n```', "ok", 7.0),
        ('{"status": "ok", "value": 10.05}', "ok", 10.0),  # within 1% FS: clamped
        ('{"status": "ok", "value": 10.5}', "above_range", None),
        ('{"status": "ok", "value": -0.5}', "below_range", None),
        ('{"status": "below_range", "value": null}', "below_range", None),
        ('{"status": "ok", "value": null}', "unreadable", None),
        ('{"status": "ok", "value": true}', "unreadable", None),
        ('{"status": "maybe", "value": 3}', "unreadable", None),
        ("The needle points at about 4 bar.", "unreadable", None),
        ('{"status": "ok", "value": 4,}', "unreadable", None),
    ],
)
def test_parse(answer, status, value) -> None:
    reading = vlm.parse(answer, 0.0, 10.0)
    assert reading.status == status
    assert reading.value == (pytest.approx(value) if value is not None else None)
    assert reading.answer == answer


class FakeVLM:
    def __init__(self, answer: str):
        self.answer, self.asked = answer, []

    def ask(self, image, text):
        self.asked.append(text)
        return self.answer


def test_without_the_range_the_models_own_ends_place_its_value() -> None:
    model = FakeVLM('{"min": 0, "max": 6, "unit": "bar", "status": "ok", "value": 7}')
    image = np.zeros((10, 10, 3), np.uint8)
    reading = vlm.read_with(model, image, 0.0, 10.0, "bar", known_range=False)
    assert reading.status == "above_range"  # 7 is past the model's own max of 6
    model = FakeVLM('{"status": "ok", "value": 7}')
    assert vlm.read_with(model, image, 0.0, 10.0, "bar", known_range=False).status == (
        "unreadable"
    )


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_gemini_sends_the_key_in_a_header_and_retries_when_refused(monkeypatch) -> None:
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many", {}, None)
        if len(calls) == 2:
            raise TimeoutError("The read operation timed out")
        if len(calls) == 3:
            raise vlm.http.client.RemoteDisconnected("closed without response")
        body = {
            "modelVersion": "gemini-x",
            "candidates": [
                {"content": {"parts": [{"text": '{"status": "ok", "value": 1}'}]}}
            ],
        }
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(vlm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vlm.time, "sleep", lambda s: None)
    model = vlm.GeminiVLM("gemini-test", key="s3cret")
    text = model.ask(np.zeros((20, 30, 3), np.uint8), "read it")
    assert text == '{"status": "ok", "value": 1}'
    assert model.last_version == "gemini-x"
    assert len(calls) == 4
    assert "s3cret" not in calls[0].full_url
    assert calls[0].get_header("X-goog-api-key") == "s3cret"
    assert "temperature" not in json.loads(calls[0].data)["generationConfig"]


def test_gemini_shows_googles_message_when_a_request_is_wrong(monkeypatch) -> None:
    def urlopen(request, timeout):
        body = io.BytesIO(b'{"error": {"code": 400, "message": "Unknown field"}}')
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, body)

    monkeypatch.setattr(vlm.urllib.request, "urlopen", urlopen)
    model = vlm.GeminiVLM("gemini-test", key="s3cret")
    with pytest.raises(RuntimeError, match="HTTP 400: Unknown field"):
        model.ask(np.zeros((20, 30, 3), np.uint8), "read it")


def test_gemini_without_a_key_stops_with_a_hint(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(vlm, "__file__", str(tmp_path / "a" / "b" / "vlm.py"))
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        vlm.GeminiVLM("gemini-test")


def test_gemini_stops_at_once_when_the_daily_quota_is_used_up(monkeypatch) -> None:
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        body = json.dumps(
            {
                "error": {
                    "code": 429,
                    "message": "You exceeded your current quota",
                    "details": [
                        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}
                    ],
                }
            }
        )
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many", {}, io.BytesIO(body.encode())
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", urlopen)
    model = vlm.GeminiVLM("gemini-test", key="s3cret")
    with pytest.raises(RuntimeError, match="daily free quota"):
        model.ask(np.zeros((20, 30, 3), np.uint8), "read it")
    assert len(calls) == 1
