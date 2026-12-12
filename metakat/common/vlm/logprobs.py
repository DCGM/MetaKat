"""Deriving per-field confidence scores from VLM token log-probabilities.

OpenAI-compatible Chat Completions (including local vLLM) and Responses APIs
return a flat sequence of generated output tokens with their log-probabilities.
This module maps those token log-probabilities onto every scalar value in the
parsed JSON reply, keyed by the same ``tuple[str | int, ...]`` JSON path format
used by ALTO text-geometry alignment (e.g. ``("items", 0, "titleInfo", 0, "title")``).

Working in UTF-8 byte offsets ensures multi-byte characters split across
byte-level BPE tokens (such as Czech diacritics) are attributed accurately to
the JSON values that contain them.
"""
from __future__ import annotations

import bisect
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

JsonPath = tuple[str | int, ...]

_WHITESPACE = re.compile(r"[ \t\r\n]*")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class TokenLogprob:
    """One generated output token and its log-probability."""

    token: str
    logprob: float
    bytes: Optional[tuple[int, ...]] = None


def extract_token_logprobs(response: Any, api: str) -> Optional[list[TokenLogprob]]:
    """Extract output token logprobs from a Chat Completions or Responses API object.

    Returns ``None`` when the endpoint did not return token logprobs.
    """
    if api == "completions":
        choices = getattr(response, "choices", None) or ()
        if not choices:
            return None
        lp = getattr(choices[0], "logprobs", None)
        content = getattr(lp, "content", None)
        return _parse_token_items(content)

    # Responses API: response.output[*].content[*].logprobs on output_text parts
    output = getattr(response, "output", None) or ()
    tokens: list[TokenLogprob] = []
    found = False
    for item in output:
        for part in getattr(item, "content", None) or ():
            if getattr(part, "type", None) != "output_text":
                continue
            parsed = _parse_token_items(getattr(part, "logprobs", None))
            if parsed is not None:
                found = True
                tokens.extend(parsed)
    return tokens if found else None


def _parse_token_items(items: Any) -> Optional[list[TokenLogprob]]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not items:
        return None
    result: list[TokenLogprob] = []
    for item in items:
        token = _field(item, "token")
        logprob = _field(item, "logprob")
        if not isinstance(token, str) or not isinstance(logprob, (int, float)) or isinstance(logprob, bool):
            return None
        if not math.isfinite(logprob):
            return None
        raw_bytes = _field(item, "bytes")
        byte_tuple: Optional[tuple[int, ...]] = None
        if isinstance(raw_bytes, Sequence) and not isinstance(raw_bytes, (str, bytes)):
            if all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in raw_bytes):
                byte_tuple = tuple(raw_bytes)
        result.append(TokenLogprob(token=token, logprob=float(logprob), bytes=byte_tuple))
    return result


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def json_field_confidences(
    raw_text: str,
    stripped_json: str,
    tokens: Sequence[TokenLogprob],
) -> dict[JsonPath, float]:
    """Compute per-field confidence in ``[0.0, 1.0]`` for every scalar JSON value.

    Each value's confidence is the geometric mean of token probabilities
    ``exp(mean(logprob))`` over all tokens whose UTF-8 byte span overlaps the
    value's byte span (excluding surrounding quotes for strings).

    Returns an empty dict if token bytes cannot be aligned cleanly to ``raw_text``.
    """
    if not tokens or not stripped_json:
        return {}

    raw_bytes = raw_text.encode("utf-8")
    stripped_bytes = stripped_json.encode("utf-8")
    token_starts, token_ends, token_lps, reconstructed = _token_byte_spans(tokens)
    # vLLM and some other servers include trailing stop/EOS tokens (e.g. <|im_end|>)
    # in logprobs.content even though they are stripped from message.content.
    raw_byte_offset = reconstructed.find(raw_bytes)
    if raw_byte_offset < 0:
        logger.warning(
            "VLM token logprobs bytes (%d B) do not contain reply text (%d B); skipping logprob confidences",
            len(reconstructed),
            len(raw_bytes),
        )
        return {}

    json_in_raw = raw_bytes.find(stripped_bytes)
    if json_in_raw < 0:
        return {}
    json_byte_offset = raw_byte_offset + json_in_raw

    try:
        char_spans = _scan_json_value_spans(stripped_json)
    except ValueError as error:
        logger.warning("Failed to scan JSON value spans for logprob confidences: %s", error)
        return {}

    char_to_byte = _char_to_byte_offsets(stripped_json)
    confidences: dict[JsonPath, float] = {}
    for path, (char_start, char_end) in char_spans.items():
        byte_start = json_byte_offset + char_to_byte[char_start]
        byte_end = json_byte_offset + char_to_byte[char_end]
        if byte_end <= byte_start:
            continue
        overlapping = _overlapping_logprobs(token_starts, token_ends, token_lps, byte_start, byte_end)
        if overlapping:
            mean_lp = sum(overlapping) / len(overlapping)
            confidences[path] = min(1.0, max(0.0, math.exp(mean_lp)))
    return confidences


def mean_confidence(
    confidences: Mapping[JsonPath, float],
    paths: Sequence[JsonPath],
    default: float,
) -> float:
    """Geometric mean of confidences present for ``paths``, or ``default`` if none."""
    values = [confidences[path] for path in paths if path in confidences]
    if not values:
        return default
    if all(value > 0.0 for value in values):
        return min(1.0, max(0.0, math.exp(sum(math.log(value) for value in values) / len(values))))
    return sum(values) / len(values)


def _token_byte_spans(
    tokens: Sequence[TokenLogprob],
) -> tuple[list[int], list[int], list[float], bytes]:
    starts: list[int] = []
    ends: list[int] = []
    lps: list[float] = []
    chunks: list[bytes] = []
    offset = 0
    for tok in tokens:
        chunk = bytes(tok.bytes) if tok.bytes is not None else tok.token.encode("utf-8")
        end = offset + len(chunk)
        starts.append(offset)
        ends.append(end)
        lps.append(tok.logprob)
        chunks.append(chunk)
        offset = end
    return starts, ends, lps, b"".join(chunks)


def _char_to_byte_offsets(text: str) -> list[int]:
    offsets = [0] * (len(text) + 1)
    total = 0
    for index, ch in enumerate(text):
        total += len(ch.encode("utf-8"))
        offsets[index + 1] = total
    return offsets


def _overlapping_logprobs(
    starts: Sequence[int],
    ends: Sequence[int],
    lps: Sequence[float],
    byte_start: int,
    byte_end: int,
) -> list[float]:
    # First token with end > byte_start (since ends is non-decreasing).
    idx = bisect.bisect_right(ends, byte_start)
    result: list[float] = []
    n = len(starts)
    while idx < n and starts[idx] < byte_end:
        if ends[idx] > byte_start:
            result.append(lps[idx])
        idx += 1
    return result


def _scan_json_value_spans(text: str) -> dict[JsonPath, tuple[int, int]]:
    """Scan valid RFC 8259 JSON and return ``path -> (char_start, char_end)`` for every scalar.

    For JSON strings, ``(char_start, char_end)`` covers the inner content
    between the opening and closing quotes (so quote/punctuation tokens are
    excluded from the confidence calculation).
    """
    spans: dict[JsonPath, tuple[int, int]] = {}
    length = len(text)

    def skip_ws(pos: int) -> int:
        match = _WHITESPACE.match(text, pos)
        return match.end() if match is not None else pos

    def scan_value(pos: int, path: JsonPath) -> int:
        pos = skip_ws(pos)
        if pos >= length:
            raise ValueError(f"unexpected end of JSON at {pos}")
        ch = text[pos]
        if ch == "{":
            pos = skip_ws(pos + 1)
            if pos < length and text[pos] == "}":
                return pos + 1
            while True:
                if pos >= length or text[pos] != '"':
                    raise ValueError(f"expected object key at {pos}")
                key, pos = json.decoder.scanstring(text, pos + 1)
                pos = skip_ws(pos)
                if pos >= length or text[pos] != ":":
                    raise ValueError(f"expected ':' after key at {pos}")
                pos = scan_value(pos + 1, (*path, key))
                pos = skip_ws(pos)
                if pos >= length:
                    raise ValueError(f"unterminated object at {pos}")
                if text[pos] == ",":
                    pos = skip_ws(pos + 1)
                    continue
                if text[pos] == "}":
                    return pos + 1
                raise ValueError(f"expected ',' or '}}' at {pos}")
        if ch == "[":
            pos = skip_ws(pos + 1)
            if pos < length and text[pos] == "]":
                return pos + 1
            index = 0
            while True:
                pos = scan_value(pos, (*path, index))
                index += 1
                pos = skip_ws(pos)
                if pos >= length:
                    raise ValueError(f"unterminated array at {pos}")
                if text[pos] == ",":
                    pos = skip_ws(pos + 1)
                    continue
                if text[pos] == "]":
                    return pos + 1
                raise ValueError(f"expected ',' or ']' at {pos}")
        if ch == '"':
            _, end = json.decoder.scanstring(text, pos + 1)
            # Exclude opening and closing quotes so punctuation tokens don't dilute content logprobs.
            spans[path] = (pos + 1, end - 1)
            return end
        if text.startswith("true", pos):
            spans[path] = (pos, pos + 4)
            return pos + 4
        if text.startswith("false", pos):
            spans[path] = (pos, pos + 5)
            return pos + 5
        if text.startswith("null", pos):
            spans[path] = (pos, pos + 4)
            return pos + 4
        match = _NUMBER.match(text, pos)
        if match is not None:
            spans[path] = (pos, match.end())
            return match.end()
        raise ValueError(f"unexpected token {ch!r} at {pos}")

    scan_value(0, ())
    return spans
