from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from metakat.common.vlm.logprobs import (
    TokenLogprob,
    extract_token_logprobs,
    json_field_confidences,
)


def _tokens_from_parts(parts: list[tuple[str, float]]) -> list[TokenLogprob]:
    return [TokenLogprob(token=text, logprob=lp, bytes=tuple(text.encode("utf-8"))) for text, lp in parts]


def test_json_field_confidences_nested_strings_numbers_and_booleans():
    parts = [
        ('{"items": [{"title": "', -0.01),
        ("World", math.log(0.8)),
        (" Unity", math.log(0.5)),
        ('", "page": ', -0.01),
        ("42", math.log(0.9)),
        (', "translated": ', -0.01),
        ("true", math.log(0.75)),
        ("}]}", -0.01),
    ]
    raw = "".join(text for text, _ in parts)
    confidences = json_field_confidences(raw, raw, _tokens_from_parts(parts))

    assert confidences[("items", 0, "title")] == pytest.approx(math.sqrt(0.8 * 0.5))
    assert confidences[("items", 0, "page")] == pytest.approx(0.9)
    assert confidences[("items", 0, "translated")] == pytest.approx(0.75)


def test_json_field_confidences_excludes_pure_quote_and_punctuation_tokens():
    parts = [
        ("{", -5.0),
        ('"name"', -5.0),
        (":", -5.0),
        ('"', -5.0),
        ("Anna", math.log(0.92)),
        ('"', -5.0),
        ("}", -5.0),
    ]
    raw = "".join(text for text, _ in parts)
    confidences = json_field_confidences(raw, raw, _tokens_from_parts(parts))

    assert confidences == {("name",): pytest.approx(0.92)}


def test_json_field_confidences_handles_split_utf8_czech_diacritics():
    # "řeč" encoded as UTF-8: ř = c5 99, e = 65, č = c4 8d
    # Split the 2-byte 'ř' across two separate byte-level BPE tokens.
    prefix = '{"title": "'
    suffix = '"}'
    tokens = [
        TokenLogprob(token=prefix, logprob=-0.01, bytes=tuple(prefix.encode("utf-8"))),
        TokenLogprob(token="\ufffd", logprob=math.log(0.6), bytes=(0xC5,)),
        TokenLogprob(token="\ufffd", logprob=math.log(0.8), bytes=(0x99,)),
        TokenLogprob(token="eč", logprob=math.log(0.9), bytes=tuple("eč".encode("utf-8"))),
        TokenLogprob(token=suffix, logprob=-0.01, bytes=tuple(suffix.encode("utf-8"))),
    ]
    raw = '{"title": "řeč"}'
    confidences = json_field_confidences(raw, raw, tokens)

    expected = math.exp((math.log(0.6) + math.log(0.8) + math.log(0.9)) / 3)
    assert confidences[("title",)] == pytest.approx(expected)


def test_json_field_confidences_with_markdown_code_fence():
    parts = [
        ("```json\n", -0.5),
        ('{"title": "', -0.1),
        ("Hello", math.log(0.85)),
        ('"}\n', -0.1),
        ("```", -0.5),
    ]
    raw = "".join(text for text, _ in parts)
    stripped = '{"title": "Hello"}'
    confidences = json_field_confidences(raw, stripped, _tokens_from_parts(parts))

    assert confidences == {("title",): pytest.approx(0.85)}


def test_json_field_confidences_with_escaped_quotes_and_unicode_escapes():
    parts = [
        ('{"title": "', -0.01),
        (r'A \"B\" \u0159', math.log(0.77)),
        ('"}', -0.01),
    ]
    raw = "".join(text for text, _ in parts)
    confidences = json_field_confidences(raw, raw, _tokens_from_parts(parts))

    assert confidences == {("title",): pytest.approx(0.77)}


def test_json_field_confidences_ignores_trailing_eos_token():
    # vLLM appends stop/EOS tokens (e.g. <|im_end|>) to logprobs.content after stripping them from message.content.
    parts = [
        ('{"title": "', -0.01),
        ("Hello", math.log(0.86)),
        ('"}', -0.01),
        ("<|im_end|>", -0.001),
    ]
    raw = '{"title": "Hello"}'
    confidences = json_field_confidences(raw, raw, _tokens_from_parts(parts))

    assert confidences == {("title",): pytest.approx(0.86)}


def test_json_field_confidences_returns_empty_on_byte_mismatch():
    raw = '{"title": "Hello"}'
    tokens = _tokens_from_parts([('{"title": "DIFFERENT"}', math.log(0.9))])
    assert json_field_confidences(raw, raw, tokens) == {}


def test_extract_token_logprobs_completions_and_responses():
    comp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(token="{", logprob=-0.1, bytes=[123]),
                        SimpleNamespace(token="}", logprob=-0.2, bytes=[125]),
                    ]
                )
            )
        ]
    )
    assert extract_token_logprobs(comp, "completions") == [
        TokenLogprob(token="{", logprob=-0.1, bytes=(123,)),
        TokenLogprob(token="}", logprob=-0.2, bytes=(125,)),
    ]

    resp = SimpleNamespace(
        output=[
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="output_text",
                        logprobs=[SimpleNamespace(token="ok", logprob=-0.05, bytes=[111, 107])],
                    )
                ]
            )
        ]
    )
    assert extract_token_logprobs(resp, "responses") == [
        TokenLogprob(token="ok", logprob=-0.05, bytes=(111, 107)),
    ]

    assert extract_token_logprobs(SimpleNamespace(choices=[SimpleNamespace(logprobs=None)]), "completions") is None
