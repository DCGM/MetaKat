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


def test_process_enforces_only_specified_pages_and_leaves_others_normal(tmp_path):
    endpoint = _Endpoint(
        {"items": []},
        {"items": [{"titleInfo": [{"title": "Pramen u cesty"}]}]},
    )
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    page1 = _page(tmp_path, key="0010")
    page2 = _page(tmp_path, key="0011")

    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([page1, page2], min_items_by_page={"0011": 1})

    assert len(result.entries) == 1
    assert result.entries[0].resolved_page_key() == "0011"
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    rf = endpoint.requests[1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"]["properties"]["items"]["minItems"] == 1


def test_aligns_all_article_fields_and_copies_shared_affiliation(tmp_path):
    rich_alto = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" HEIGHT="30">
        <String ID="W1" CONTENT="Pramen" HPOS="100" VPOS="100" WIDTH="120" HEIGHT="30"/>
        <String ID="W2" CONTENT="u" HPOS="230" VPOS="100" WIDTH="20" HEIGHT="30"/>
        <String ID="W3" CONTENT="cesty" HPOS="260" VPOS="100" WIDTH="80" HEIGHT="30"/>
      </TextLine>
      <TextLine ID="L2" HEIGHT="24">
        <String ID="W4" CONTENT="Studie" HPOS="100" VPOS="150" WIDTH="90" HEIGHT="24"/>
        <String ID="W5" CONTENT="o" HPOS="200" VPOS="150" WIDTH="20" HEIGHT="24"/>
        <String ID="W6" CONTENT="vodě" HPOS="230" VPOS="150" WIDTH="70" HEIGHT="24"/>
      </TextLine>
      <TextLine ID="L3" HEIGHT="24">
        <String ID="W7" CONTENT="Jan" HPOS="100" VPOS="200" WIDTH="50" HEIGHT="24"/>
        <String ID="W8" CONTENT="Novák" HPOS="160" VPOS="200" WIDTH="80" HEIGHT="24"/>
        <String ID="W9" CONTENT="Eva" HPOS="260" VPOS="200" WIDTH="50" HEIGHT="24"/>
        <String ID="W10" CONTENT="Malá" HPOS="320" VPOS="200" WIDTH="60" HEIGHT="24"/>
      </TextLine>
      <TextLine ID="L4" HEIGHT="22">
        <String ID="W11" CONTENT="Univerzita" HPOS="100" VPOS="240" WIDTH="140" HEIGHT="22"/>
        <String ID="W12" CONTENT="Karlova" HPOS="250" VPOS="240" WIDTH="110" HEIGHT="22"/>
      </TextLine>
      <TextLine ID="L5" HEIGHT="20">
        <String ID="W13" CONTENT="jan@cuni.cz" HPOS="100" VPOS="280" WIDTH="150" HEIGHT="20"/>
      </TextLine>
      <TextLine ID="L6" HEIGHT="20">
        <String ID="W14" CONTENT="Klíčová" HPOS="100" VPOS="340" WIDTH="90" HEIGHT="20"/>
        <String ID="W15" CONTENT="slova:" HPOS="200" VPOS="340" WIDTH="70" HEIGHT="20"/>
        <String ID="W16" CONTENT="hydrologie" HPOS="280" VPOS="340" WIDTH="130" HEIGHT="20"/>
      </TextLine>
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>
"""
    image_path = tmp_path / "rich.jpg"
    alto_path = tmp_path / "rich.xml"
    Image.new("RGB", (1000, 1500), "white").save(image_path)
    alto_path.write_text(rich_alto, encoding="utf-8")
    page = TocPageInput(
        page_key="rich",
        position=0,
        image_path=image_path,
        alto_path=alto_path,
        image_dimensions=PageDimensions(1000, 1500),
        alto_dimensions=PageDimensions(1000, 1500),
    )
    endpoint = _Endpoint(
        {
            "items": [
                {
                    "titleInfo": [{"title": "Pramen u cesty", "subTitle": "Studie o vodě", "lang": "cze"}],
                    "agents": [
                        {"role": "author", "name": "Jan Novák", "affiliation": ["Univerzita Karlova"], "email": ["jan@cuni.cz"]},
                        {"role": "author", "name": "Eva Malá", "affiliation": ["Univerzita Karlova"]},
                    ],
                    "keywords": [{"lang": "cze", "values": ["hydrologie"]}],
                }
            ]
        }
    )
    engine = TocDestinationEngineVLMArticleOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([page])

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.title is not None and entry.title.bbox is not None
    assert entry.subtitle is not None and entry.subtitle.bbox is not None
    assert entry.subtitle.alto.words == ("W4", "W5", "W6")
    assert len(entry.agents) == 2
    assert entry.agents[0].name.bbox is not None and entry.agents[0].name.alto.words == ("W7", "W8")
    assert entry.agents[1].name.bbox is not None and entry.agents[1].name.alto.words == ("W9", "W10")
    # Shared printed affiliation is copied to both authors via copy_identical_paths.
    assert entry.agents[0].affiliations[0].bbox is not None
    assert entry.agents[1].affiliations[0].bbox == entry.agents[0].affiliations[0].bbox
    assert entry.agents[0].emails[0].bbox is not None and entry.agents[0].emails[0].alto.words == ("W13",)
    assert entry.keywords[0].bbox is not None and entry.keywords[0].alto.words == ("W16",)


def test_article_opening_propagates_logprob_confidences_through_filtered_items(tmp_path):
    image_path = tmp_path / "p1.jpg"
    alto_path = tmp_path / "p1.xml"
    Image.new("RGB", (1000, 1500), "white").save(image_path)
    alto_path.write_text(_ALTO, encoding="utf-8")
    page = TocPageInput(
        page_key="p1",
        position=0,
        image_path=image_path,
        alto_path=alto_path,
        image_dimensions=PageDimensions(1000, 1500),
        alto_dimensions=PageDimensions(1000, 1500),
    )
    items = [
        # Filtered out because it has no title/subtitle and is not a review.
        {"titleInfo": [], "genre": "article"},
        {
            "titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}],
            "genre": "review",
            "language": ["cze"],
        },
    ]
    confidences = {
        ("items", 1, "titleInfo", 0, "title"): 0.77,
        ("items", 1, "genre"): 0.88,
        ("items", 1, "language", 0): 0.91,
    }
    [entry] = TocDestinationEngineVLMArticleOpening._proposals(page, items, confidences=confidences)
    assert entry.title is not None and entry.title.confidence == pytest.approx(0.77)
    assert entry.article_genre is not None and entry.article_genre.confidence == pytest.approx(0.88)
    assert entry.language[0].confidence == pytest.approx(0.91)

    # Without logprobs, fallback defaults to 0.95 and can be tuned via engine config.
    default_engine = TocDestinationEngineVLMArticleOpening(_config(), client=object())
    assert default_engine.confidence == pytest.approx(0.95)
    tuned_engine = TocDestinationEngineVLMArticleOpening({**_config(), "confidence": 0.72}, client=object())
    assert tuned_engine.confidence == pytest.approx(0.72)
    [fallback_entry] = TocDestinationEngineVLMArticleOpening._proposals(
        page, items, default_confidence=tuned_engine.confidence
    )
    assert fallback_entry.title is not None and fallback_entry.title.confidence == pytest.approx(0.72)
    with pytest.raises(ValueError, match="confidence"):
        TocDestinationEngineVLMArticleOpening({**_config(), "confidence": 1.5}, client=object())



