import base64
import io
import json
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from PIL import Image

from metakat.common.vlm import (
    ImagePreprocessing,
    VLMClient,
    VLMConfig,
    VLMImage,
    VLMPrompt,
    VLMResponseError,
    prompt_sources,
    render_prompts,
)
from metakat.common.vlm.client import SHARED_PROMPTS, parse_reply

SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": ["string", "null"]}},
    "required": ["title"],
    "additionalProperties": False,
}
PROMPTS = [VLMPrompt("developer", "Read the page."), VLMPrompt("user", "")]
IMAGE = VLMImage("data:image/jpeg;base64,AAAA")


def _config(**overrides):
    return VLMConfig(**{"api_url": "https://example.org/v1", "model": "some/model", "api_key": "secret",
                        **overrides})


class _Endpoint:
    """Replies with the given texts in turn and records the requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def completions(self, **request):
        self.requests.append(request)
        message = SimpleNamespace(content=self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def responses(self, **request):
        self.requests.append(request)
        return SimpleNamespace(output_text=self.replies.pop(0))

    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.completions)),
                               responses=SimpleNamespace(create=self.responses))


def test_the_key_is_given_directly_or_by_environment_variable(monkeypatch):
    assert _config().resolve_api_key() == "secret"
    monkeypatch.setenv("VLM_TEST_KEY", "from-env")
    assert _config(api_key=None, api_key_env="VLM_TEST_KEY").resolve_api_key() == "from-env"
    with pytest.raises(ValueError, match="api_key or api_key_env"):
        _config(api_key=None)
    with pytest.raises(ValueError, match="not set"):
        _config(api_key=None, api_key_env="VLM_TEST_MISSING").resolve_api_key()


def test_the_key_never_appears_in_the_repr():
    assert "secret" not in repr(_config())


@pytest.mark.parametrize("overrides, message", [
    ({"api": "chat"}, "api must be one of"),
    ({"response_format": "xml"}, "response_format must be one of"),
    ({"max_attempts": 0}, "max_attempts"),
    ({"model": " "}, "model must be"),
])
def test_invalid_settings_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_an_unknown_config_key_is_rejected():
    with pytest.raises(ValueError, match="unsupported settings: modle"):
        VLMConfig.from_config({"api_url": "u", "modle": "m", "api_key": "k"})


@pytest.mark.parametrize("reply", [
    '{"title": "Kytice"}',
    '```json\n{"title": "Kytice"}\n```',
    '```\n{"title": "Kytice"}\n```',
])
def test_a_reply_is_parsed_with_or_without_a_fence(reply):
    assert parse_reply(reply, SCHEMA) == {"title": "Kytice"}


@pytest.mark.parametrize("reply, message", [
    ("", "empty"),
    ("{title: Kytice}", "not valid JSON"),
    ('{"title": 7}', "does not match the schema"),
    ('{"title": "\\ud800"}', "surrogate"),
])
def test_an_invalid_reply_is_rejected(reply, message):
    with pytest.raises(ValueError, match=message):
        parse_reply(reply, SCHEMA)


def test_an_invalid_reply_is_asked_for_again():
    endpoint = _Endpoint("not json", '{"title": 7}', '{"title": "Kytice"}')
    client = VLMClient(_config(max_attempts=3), endpoint.client())

    assert client.request_json(PROMPTS, [IMAGE], SCHEMA) == {"title": "Kytice"}
    assert len(endpoint.requests) == 3


def test_sdk_retries_do_not_add_attempts(monkeypatch):
    import openai

    options = {}
    endpoint = _Endpoint("not json")

    def create_client(**kwargs):
        options.update(kwargs)
        return endpoint.client()

    monkeypatch.setattr(openai, "OpenAI", create_client)
    client = VLMClient(_config(max_attempts=1))
    with pytest.raises(VLMResponseError, match="1 attempt"):
        client.request_json(PROMPTS, [IMAGE], SCHEMA)

    assert options["max_retries"] == 0
    assert len(endpoint.requests) == 1


def test_no_valid_reply_within_the_attempts_raises():
    endpoint = _Endpoint("no", "still no")
    client = VLMClient(_config(max_attempts=2), endpoint.client())

    with pytest.raises(VLMResponseError, match="2 attempt"):
        client.request_json(PROMPTS, [IMAGE], SCHEMA)


def test_a_reply_without_choices_counts_as_invalid():
    # Some providers report an error as a reply without choices.
    replies = [SimpleNamespace(choices=None), SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content='{"title": "Kytice"}'))])]
    client = VLMClient(_config(max_attempts=2), SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **request: replies.pop(0)))))

    assert client.request_json(PROMPTS, [IMAGE], SCHEMA) == {"title": "Kytice"}


def test_an_endpoint_error_is_raised_at_once():
    def create(**request):
        raise PermissionError("bad key")

    client = VLMClient(_config(max_attempts=3), SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with pytest.raises(PermissionError):
        client.request_json(PROMPTS, [IMAGE], SCHEMA)


@pytest.mark.parametrize("response_format, expected", [
    ("schema", {"type": "json_schema",
                "json_schema": {"name": "response_schema", "strict": True, "schema": SCHEMA}}),
    ("json", {"type": "json_object"}),
    ("raw", None),
])
def test_completions_ask_for_json_as_the_model_supports(response_format, expected):
    endpoint = _Endpoint('{"title": null}')
    VLMClient(_config(response_format=response_format), endpoint.client()).request_json(PROMPTS, [IMAGE], SCHEMA)

    assert endpoint.requests[0].get("response_format") == expected


def test_completions_carry_the_prompts_the_image_and_the_options():
    endpoint = _Endpoint('{"title": null}')
    config = _config(reasoning_effort="low", temperature=0.0, max_tokens=500, image_detail="high")
    VLMClient(config, endpoint.client()).request_json(PROMPTS, [IMAGE], SCHEMA)

    request = endpoint.requests[0]
    # The developer prompt goes as system; the image is attached to the last message.
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert request["messages"][0]["content"] == [{"type": "text", "text": "Read the page."}]
    assert request["messages"][1]["content"] == [
        {"type": "image_url", "image_url": {"url": IMAGE.data_url, "detail": "high"}},
    ]
    assert request["reasoning_effort"] == "low"
    assert request["extra_body"] == {"reasoning": {"effort": "low"}}
    assert (request["temperature"], request["max_completion_tokens"]) == (0.0, 500)


def test_the_responses_api_is_supported():
    endpoint = _Endpoint('{"title": "Kytice"}')
    client = VLMClient(_config(api="responses", reasoning_effort="low"), endpoint.client())

    assert client.request_json(PROMPTS, [IMAGE], SCHEMA) == {"title": "Kytice"}
    request = endpoint.requests[0]
    assert [item["role"] for item in request["input"]] == ["developer", "user"]
    assert request["input"][1]["content"] == [{"type": "input_image", "image_url": IMAGE.data_url}]
    assert request["text"]["format"]["type"] == "json_schema"
    assert request["reasoning"] == {"effort": "low"}


def test_prompts_are_filled_and_an_unknown_variable_is_an_error():
    [prompt] = render_prompts([VLMPrompt("developer", "OCR: {{ ocr }}")], {"ocr": "Kytice"})
    assert prompt.text == "OCR: Kytice"
    with pytest.raises(Exception, match="ocr"):
        render_prompts([VLMPrompt("developer", "OCR: {{ ocr }}")], {})


def test_a_prompt_inserts_the_shared_ocr_rules_and_reports_their_file(tmp_path):
    (tmp_path / "system.txt").write_text("Rules.\n\n{{ ocr_rules }}\n\nMore rules.")
    (tmp_path / "user.txt").write_text("OCR: {{ ocr }}")
    files = [{"role": "developer", "path": str(tmp_path / "system.txt")},
             {"role": "user", "path": str(tmp_path / "user.txt")}]

    system, user = render_prompts([VLMPrompt("developer", "Rules.\n\n{{ ocr_rules }}\n\nMore rules."),
                                   VLMPrompt("user", "OCR: {{ ocr }}")], {"ocr": "Kytice"})

    rules = SHARED_PROMPTS["ocr_rules"].read_text(encoding="utf-8").rstrip("\n")
    assert system.text == f"Rules.\n\n{rules}\n\nMore rules." and "THE OCR" in rules
    assert user.text == "OCR: Kytice"
    # The shared file follows the prompt that inserts it, under its role.
    assert prompt_sources(files) == [("developer", str(tmp_path / "system.txt")),
                                     ("developer", str(SHARED_PROMPTS["ocr_rules"])),
                                     ("user", str(tmp_path / "user.txt"))]


def _decoded(image: VLMImage) -> Image.Image:
    header, data = image.data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(data))), header


def test_a_jpeg_is_sent_as_it_is_and_other_formats_as_jpeg(tmp_path):
    Image.new("RGB", (40, 20), "white").save(tmp_path / "page.jpg")
    Image.new("RGB", (40, 20), "white").save(tmp_path / "page.tif")

    jpeg = VLMImage.from_file(tmp_path / "page.jpg")
    assert jpeg.data_url == "data:image/jpeg;base64," + base64.b64encode(
        (tmp_path / "page.jpg").read_bytes()).decode()
    image, header = _decoded(VLMImage.from_file(tmp_path / "page.tif"))
    assert header == "data:image/jpeg;base64" and image.format == "JPEG"


def test_a_large_image_is_scaled_down(tmp_path):
    Image.new("RGB", (4000, 2000), "white").save(tmp_path / "page.jpg")

    image, _ = _decoded(VLMImage.from_file(tmp_path / "page.jpg", ImagePreprocessing(max_w=1000)))
    assert image.size == (1000, 500)


def test_an_image_is_scaled_to_its_smallest_text(tmp_path):
    Image.new("RGB", (4000, 2000), "white").save(tmp_path / "page.jpg")
    (tmp_path / "page.xml").write_text(
        '<alto><Layout><Page WIDTH="2000" HEIGHT="1000"><PrintSpace>'
        '<TextLine HEIGHT="20"><String CONTENT="Praha" HEIGHT="20" WC="0.9"/></TextLine>'
        '</PrintSpace></Page></Layout></alto>')

    image, _ = _decoded(VLMImage.from_file(
        tmp_path / "page.jpg", ImagePreprocessing(text_height=20), tmp_path / "page.xml"))
    assert image.size == (2000, 1000)


def test_the_smallest_text_is_measured_without_a_text_height_mode(tmp_path):
    Image.new("RGB", (4000, 2000), "white").save(tmp_path / "page.jpg")
    (tmp_path / "page.xml").write_text(
        '<alto><Layout><Page WIDTH="2000" HEIGHT="1000"><PrintSpace>'
        '<TextLine HEIGHT="20"><String CONTENT="Praha" HEIGHT="20" WC="0.9"/></TextLine>'
        '</PrintSpace></Page></Layout></alto>')
    (tmp_path / "broken.xml").write_text("<alto>")

    image = VLMImage.from_file(tmp_path / "page.jpg", ImagePreprocessing(max_w=1000), tmp_path / "page.xml")
    assert image.size.sent == (1000, 500) and image.size.smallest_text_px == 40
    image = VLMImage.from_file(tmp_path / "page.jpg", ImagePreprocessing(max_w=1000), tmp_path / "broken.xml")
    assert image.size.sent == (1000, 500) and image.size.smallest_text_px is None
    with pytest.raises(ElementTree.ParseError):
        VLMImage.from_file(tmp_path / "page.jpg", ImagePreprocessing(text_height=20), tmp_path / "broken.xml")


def test_the_image_preprocessing_config_is_read_and_its_max_pixels_cannot_be_null():
    config = VLMConfig.from_config({"api_url": "u", "model": "m", "api_key": "k",
                                    "image_preprocessing": {"text_height": 20}})
    assert config.image_preprocessing == ImagePreprocessing(text_height=20)
    assert VLMConfig.from_config({"api_url": "u", "model": "m", "api_key": "k"}).image_preprocessing.max_pixels
    with pytest.raises(ValueError, match="max_pixels cannot be null"):
        VLMConfig.from_config({"api_url": "u", "model": "m", "api_key": "k",
                               "image_preprocessing": {"max_pixels": None}})
    with pytest.raises(ValueError, match="unsupported settings"):
        VLMConfig.from_config({"api_url": "u", "model": "m", "api_key": "k",
                               "image_preprocessing": {"max_side": 5000}})


def test_schema_and_reply_round_trip_as_json():
    # The schema is sent inside the request unchanged.
    endpoint = _Endpoint('{"title": null}')
    VLMClient(_config(), endpoint.client()).request_json(PROMPTS, [], SCHEMA)
    assert json.loads(json.dumps(endpoint.requests[0]["response_format"]["json_schema"]["schema"])) == SCHEMA


@pytest.mark.parametrize("api, expected", [
    ("completions", {"reasoning": {"effort": "medium"}, "provider": {"zdr": True}}),
    ("responses", {"provider": {"zdr": True}}),
])
def test_zero_data_retention_routes_openrouter_only_to_zdr_endpoints(api, expected):
    endpoint = _Endpoint('{"title": null}')
    VLMClient(_config(api=api, zdr=True, reasoning_effort="medium"), endpoint.client()).request_json(
        PROMPTS, [IMAGE], SCHEMA)

    assert endpoint.requests[0]["extra_body"] == expected


@pytest.mark.parametrize("zdr", [True, False])
def test_the_report_records_whether_the_call_was_zero_data_retention(zdr):
    endpoint = _Endpoint('{"title": null}')
    reply = VLMClient(_config(zdr=zdr), endpoint.client()).request(PROMPTS, [], SCHEMA)

    assert reply.report.zdr is zdr
    assert reply.report.for_engine("engine", [], []).to_metakat([], stage="biblio", engine=None).zdr is zdr


def test_explicit_prompt_caching_caches_only_the_leading_prompts_under_a_stable_key():
    endpoint = _Endpoint('{"title": null}', '{"title": null}', '{"title": null}')
    client = VLMClient(_config(prompt_cache="explicit", zdr=True), endpoint.client())
    pages = [VLMPrompt("user", "OCR of page 1"), VLMPrompt("user", "OCR of page 2")]
    for user in pages:
        client.request_json([VLMPrompt("developer", "Read the page."), user], [IMAGE], SCHEMA)
    client.request_json([VLMPrompt("developer", "Read the cover."), pages[0]], [IMAGE], SCHEMA)

    first, second, other = endpoint.requests
    system, user = first["messages"]
    assert system["content"] == [{"type": "text", "text": "Read the page.",
                                  "prompt_cache_breakpoint": {"mode": "explicit"}}]
    assert all("prompt_cache_breakpoint" not in part for part in user["content"])
    assert first["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
    assert first["extra_body"]["provider"] == {"zdr": True}
    # The key follows the cached part only: the same for other page data.
    assert first["extra_body"]["prompt_cache_key"] == second["extra_body"]["prompt_cache_key"]
    assert other["extra_body"]["prompt_cache_key"] != first["extra_body"]["prompt_cache_key"]


def test_prompt_caching_is_set_on_the_responses_api_too():
    endpoint = _Endpoint('{"title": null}')
    VLMClient(_config(api="responses", prompt_cache="explicit"), endpoint.client()).request_json(
        PROMPTS, [IMAGE], SCHEMA)

    developer, user = endpoint.requests[0]["input"]
    assert developer["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert endpoint.requests[0]["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}


def test_prompt_caching_off_marks_nothing_and_unset_sends_nothing():
    endpoint = _Endpoint('{"title": null}', '{"title": null}')
    VLMClient(_config(prompt_cache="off"), endpoint.client()).request_json(PROMPTS, [IMAGE], SCHEMA)
    VLMClient(_config(), endpoint.client()).request_json(PROMPTS, [IMAGE], SCHEMA)

    off, unset = endpoint.requests
    assert off["extra_body"] == {"prompt_cache_options": {"mode": "explicit"}}
    assert "prompt_cache_breakpoint" not in json.dumps(off["messages"])
    assert "extra_body" not in unset
    with pytest.raises(ValueError, match="prompt_cache must be one of"):
        _config(prompt_cache="implicit")


def test_require_complete_exposes_reason_on_truncated_reply():
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"title": "Kyt'), finish_reason="length")],
    )
    client = VLMClient(
        _config(max_attempts=1),
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **request: reply))),
        require_complete=True,
    )
    with pytest.raises(VLMResponseError, match="length") as raised:
        client.request(PROMPTS, [IMAGE], SCHEMA, request_id="p1")

    assert raised.value.terminal is True
    assert raised.value.reason == "length"
    assert raised.value.report is not None
    assert raised.value.report.status == "failed"


def test_vllm_server_and_extra_body_in_vlm_config():
    config = VLMConfig.from_config({
        "vllm_server": {"model_dir": "/models/qwen-toc", "vllm_args": ["--max-model-len", "7168"]},
        "response_format": "json",
        "extra_body": {"repetition_penalty": 1.05, "top_k": 20},
    })
    assert config.vllm_server is not None
    assert config.vllm_server.model_dir == "/models/qwen-toc"
    assert config.model == "qwen-toc"
    assert config.extra_body == {"repetition_penalty": 1.05, "top_k": 20}

    endpoint = _Endpoint('{"title": "Kytice"}')
    VLMClient(config, endpoint.client()).request_json(PROMPTS, [IMAGE], SCHEMA)
    assert endpoint.requests[0]["extra_body"] == {"repetition_penalty": 1.05, "top_k": 20}

    with pytest.raises(ValueError, match="must not set api_url"):
        VLMConfig.from_config({"vllm_server": {"model_dir": "m"}, "api_url": "https://example.org/v1"})
    with pytest.raises(ValueError, match="extra_body must be an object"):
        VLMConfig.from_config({"vllm_server": {"model_dir": "m"}, "extra_body": ["bad"]})


def test_logprobs_requested_for_local_client_and_parsed_into_reply():
    import math
    from types import SimpleNamespace

    parts = [
        ('{"title": "', -0.01),
        ("Kytice", math.log(0.84)),
        ('"}', -0.01),
    ]
    raw = "".join(text for text, _ in parts)
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=raw),
                finish_reason="stop",
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(token=text, logprob=lp, bytes=list(text.encode("utf-8")))
                        for text, lp in parts
                    ]
                ),
            )
        ],
        usage=None,
    )
    requests = []
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: (requests.append(kw), response)[1]))
    )

    # Local client requests logprobs by default when config.logprobs is None.
    config = VLMConfig(api_url="http://127.0.0.1:18100/v1", model="local-qwen", api_key="local")
    reply = VLMClient(config, fake_client, local=True).request(PROMPTS, [IMAGE], SCHEMA)
    assert requests[-1]["logprobs"] is True
    assert reply.data == {"title": "Kytice"}
    assert reply.confidence(("title",), 0.95) == pytest.approx(0.84)
    assert reply.confidence(("missing",), 0.95) == pytest.approx(0.95)

    # Remote client does not request logprobs unless opted in.
    VLMClient(config, fake_client, local=False).request(PROMPTS, [IMAGE], SCHEMA)
    assert "logprobs" not in requests[-1]

    # Explicit opt-in on remote and opt-out on local both take precedence.
    VLMClient(VLMConfig(api_url="https://api.example/v1", model="gpt-4o", api_key="k", logprobs=True), fake_client, local=False).request(
        PROMPTS, [IMAGE], SCHEMA
    )
    assert requests[-1]["logprobs"] is True
    VLMClient(VLMConfig(api_url="http://127.0.0.1:18100/v1", model="local-qwen", api_key="local", logprobs=False), fake_client, local=True).request(
        PROMPTS, [IMAGE], SCHEMA
    )
    assert "logprobs" not in requests[-1]
