"""Design C: ask a vision-language model (VLM) to read the gauge (D23).

The model gets the photo and a question, and answers in JSON. With the range
in the question (``known_range=True``, the v0.1 mode of D1) it returns a
status and a value; without it, it must also read the scale's ends, which is
measured only to inform a later auto-range mode.

Two backends:

- ``QwenVLM``: an open-weight Qwen model through Hugging Face ``transformers``
  on a GPU (Qwen3.5-9B is Apache-2.0).
- ``GeminiVLM``: Google's Gemini API, free tier, as a reference only. Its free
  tier may use what it is sent to improve Google's products, so it is given
  only public photos (D23). The key comes from ``GEMINI_API_KEY``.

Whatever the backend, the answer goes through the same parsing and the same
edge margin as the other designs (D21). ``import gaugelens.vlm`` loads no
model library.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from gaugelens.geometry import DEFAULT_EDGE_MARGIN
from gaugelens.status import Status

QWEN_MODEL = "Qwen/Qwen3.5-9B"
MAX_SIDE = 1024  # longer image side sent to a model; enough to see the ticks
STATUSES = ("ok", "below_range", "above_range", "unreadable")


def question(min_value: float, max_value: float, unit: str, known_range: bool) -> str:
    if known_range:
        return (
            "The photo shows an analog gauge. Its scale runs from "
            f"{min_value:g} to {max_value:g} {unit}. Read the value the needle "
            "points to. If the needle is past the start of the scale, the status "
            "is below_range; past the end, above_range; if you cannot read it, "
            "unreadable. Reply with JSON only, no other text: "
            '{"status": "ok" | "below_range" | "above_range" | "unreadable", '
            '"value": number or null}'
        )
    return (
        "The photo shows an analog gauge. Read the numbers at the start and the "
        "end of its scale, its unit, and the value the needle points to. Reply "
        "with JSON only, no other text: "
        '{"min": number, "max": number, "unit": string, '
        '"status": "ok" | "below_range" | "above_range" | "unreadable", '
        '"value": number or null}'
    )


@dataclass(frozen=True)
class VLMReading:
    status: Status
    value: float | None
    notes: tuple[str, ...]
    answer: str
    """The model's raw text, kept for inspection."""


def parse(
    answer: str,
    min_value: float,
    max_value: float,
    edge_margin: float = DEFAULT_EDGE_MARGIN,
) -> VLMReading:
    """Turn the model's text into a status and value.

    An answer that is not the asked-for JSON is ``unreadable``: guessing at a
    number in free text would make a confident reading out of noise. A value
    past an end mark is clamped within ``edge_margin`` and is off the scale
    beyond it, as for every other design (D4, D21).
    """
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if match is None:
        return VLMReading("unreadable", None, ("no JSON in the answer",), answer)
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return VLMReading("unreadable", None, ("answer is not valid JSON",), answer)
    status = data.get("status")
    if status not in STATUSES:
        return VLMReading("unreadable", None, (f"unknown status {status!r}",), answer)
    if status != "ok":
        return VLMReading(status, None, ("as the model said",), answer)
    value = data.get("value")
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
    ):
        return VLMReading("unreadable", None, ("status ok without a number",), answer)
    span = max_value - min_value
    fraction = (value - min_value) / span
    if fraction < -edge_margin:
        return VLMReading("below_range", None, ("value below the scale",), answer)
    if fraction > 1 + edge_margin:
        return VLMReading("above_range", None, ("value above the scale",), answer)
    clamped = min(max(float(value), min_value), max_value)
    return VLMReading("ok", clamped, (), answer)


def _shrink(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s == 1.0:
        return image
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


class QwenVLM:
    """A Qwen vision-language model on the GPU, answering without thinking
    aloud: a short, greedy answer keeps runs fast and repeatable."""

    def __init__(self, model: str = QWEN_MODEL, dtype: str = "float16"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, dtype=getattr(torch, dtype), device_map="auto"
        ).eval()

    def ask(self, image: np.ndarray, text: str) -> str:
        from PIL import Image

        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }
        ]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.processor(
            text=[prompt], images=[Image.fromarray(_shrink(image))], return_tensors="pt"
        ).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        new = out[0][inputs["input_ids"].shape[1] :]
        return self.processor.decode(new, skip_special_tokens=True)


class GeminiVLM:
    """Google's Gemini API, free tier, as a reference (D23).

    The key is sent in a header to generativelanguage.googleapis.com only and
    never printed. The free tier allows a few requests a minute, so a refused
    request waits and tries again.
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, key: str | None = None, retries: int = 6):
        self.model = model
        self.key = key or _env_key()
        self.retries = retries
        self.last_version: str | None = None
        """The model version that answered last, as the API reports it."""

    def ask(self, image: np.ndarray, text: str) -> str:
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(_shrink(image), cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("cannot encode the image")
        body = {
            "contents": [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(jpeg.tobytes()).decode(),
                            }
                        },
                        {"text": text},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        request = urllib.request.Request(
            self.URL.format(model=self.model),
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key},
        )
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.HTTPError as error:
                if error.code in (429, 500, 503) and attempt + 1 < self.retries:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API: HTTP {error.code}") from None
        self.last_version = data.get("modelVersion")
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)


def _env_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        from pathlib import Path

        env = Path(__file__).resolve().parents[2] / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                name, sep, value = line.partition("=")
                if sep and name.strip() == "GEMINI_API_KEY":
                    key = value.strip().strip("'\"")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY (see .env.example).")
    return key


def read_with(
    vlm: Any,
    image: np.ndarray,
    min_value: float,
    max_value: float,
    unit: str,
    known_range: bool = True,
) -> VLMReading:
    """Ask ``vlm`` (anything with ``ask(image, text) -> str``) to read a gauge.

    Without the range, the model's own min and max are used to place its
    value, and the reading is still scored against the true range.
    """
    answer = vlm.ask(image, question(min_value, max_value, unit, known_range))
    if known_range:
        return parse(answer, min_value, max_value)
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
        lo, hi = float(data["min"]), float(data["max"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return VLMReading("unreadable", None, ("no scale ends in the answer",), answer)
    if not lo < hi:
        return VLMReading("unreadable", None, ("scale ends out of order",), answer)
    return parse(answer, lo, hi)
