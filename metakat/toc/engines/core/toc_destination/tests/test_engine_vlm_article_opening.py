import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from metakat.common.models import PageDimensions
from metakat.toc.engines.core.models import TocPageInput
from metakat.toc.engines.core.toc_destination import engine_vlm_article_opening as module
from metakat.toc.engines.core.toc_destination.engine_vlm_article_opening import (
    TocDestinationEngineVLMArticleOpening,
)

_ALTO = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" HEIGHT="30">
        <String ID="W1" CONTENT="Pramen" HPOS="100" VPOS="100" WIDTH="120" HEIGHT="30"/>
        <String ID="W2" CONTENT="u" HPOS="230" VPOS="100" WIDTH="20" HEIGHT="30"/>
        <String ID="W3" CONTENT="cesty" HPOS="260" VPOS="100" WIDTH="80" HEIGHT="30"/>
      </TextLine>
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>
"""


class _Endpoint:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, tuple):
            content, finish_reason = reply
        else:
            content, finish_reason = reply, "stop"
        if not isinstance(content, str):
            content = json.dumps(content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)]
        )

    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))


@contextlib.contextmanager
def _fake_serve(local_config):
    yield "http://127.0.0.1:18124/v1"


def _config(**overrides):
    vlm = {"vllm_server": {"model_dir": "toc/qwen-article-opening"}, **overrides.pop("vlm", {})}
    return {
        "name": "toc_destination_engine_vlm_article_opening",
        "vlm": vlm,
        **overrides,
    }


def _page(tmp_path, key="0010"):
    image_path = tmp_path / f"{key}.jpg"
    alto_path = tmp_path / f"{key}.xml"
    Image.new("RGB", (1000, 1500), "white").save(image_path)
    alto_path.write_text(_ALTO, encoding="utf-8")
    return TocPageInput(
        page_key=key,
        position=9,
        image_path=image_path,
        alto_path=alto_path,
        image_dimensions=PageDimensions(1000, 1500),
        alto_dimensions=PageDimensions(1000, 1500),
    )


def test_defaults_use_json_mode_and_omit_max_tokens(tmp_path):
    endpoint = _Endpoint(
        {"items": [{"titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}]}]},
    )
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert len(endpoint.requests) == 1
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in endpoint.requests[0]
    assert endpoint.requests[0]["temperature"] == 0
    assert len(result.entries) == 1
    assert result.entries[0].title.text == "Pramen u cesty"
    assert len(result.reports) == 1
    assert result.reports[0].status == "ok"


def test_truncated_reply_is_skipped_and_reported(tmp_path):
    endpoint = _Endpoint(
        ('{"items": [{"titleInfo": [{"title": "Pram', "length"),
    )
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert result.entries == ()
    assert len(result.reports) == 1
    assert result.reports[0].status == "failed"


def test_config_validation_and_vlm_overrides():
    engine = TocDestinationEngineVLMArticleOpening(_config(vlm={"response_format": "raw", "max_tokens": 1024}))
    assert engine.vlm_config.response_format == "raw"
    assert engine.vlm_config.max_tokens == 1024

    with pytest.raises(ValueError, match="requires vlm.vllm_server"):
        TocDestinationEngineVLMArticleOpening({"name": "toc_destination_engine_vlm_article_opening"})
    with pytest.raises(ValueError, match="unsupported settings"):
        TocDestinationEngineVLMArticleOpening(_config(extra_key=1))
    with pytest.raises(ValueError, match="must not set api_url"):
        TocDestinationEngineVLMArticleOpening(_config(vlm={"api_url": "http://example.org"}))


def test_forced_process_uses_schema_and_reuses_session(tmp_path):
    endpoint = _Endpoint(
        {"items": []},
        {
            "items": [
                {
                    "titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}],
                    "keywords": [{"values": ["voda"], "lang": "cze"}],
                }
            ]
        },
    )
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    page = _page(tmp_path)
    serve_calls = 0

    @contextlib.contextmanager
    def counting_serve(local_config):
        nonlocal serve_calls
        serve_calls += 1
        yield "http://127.0.0.1:18124/v1"

    with mock.patch.object(module, "serve", side_effect=counting_serve):
        with engine.session():
            pass1 = engine.process([page])
            pass2 = engine.process([page], min_items_by_page={"0010": 1})

    assert serve_calls == 1
    assert pass1.entries == ()
    assert len(pass2.entries) == 1
    assert pass2.entries[0].title.text == "Pramen u cesty"
    assert [kw.text for kw in pass2.entries[0].keywords] == ["voda"]
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    rf = endpoint.requests[1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"]["properties"]["items"]["minItems"] == 1


def test_forced_process_rejects_empty_items_and_empty_objects(tmp_path):
    endpoint = _Endpoint({"items": []}, {"items": [{}]})
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    page1 = _page(tmp_path, key="0010")
    page2 = _page(tmp_path, key="0011")

    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([page1, page2], min_items_by_page={"0010": 1, "0011": 1})

    assert result.entries == ()
    assert len(result.reports) == 2
    assert all(report.status == "failed" for report in result.reports)

