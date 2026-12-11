import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from metakat.common.models import PageDimensions
from metakat.toc.engines.core.models import TocPageInput
from metakat.toc.engines.core.toc_destination import engine_vlm_chapter_opening as module
from metakat.toc.engines.core.toc_destination.engine_vlm_chapter_opening import (
    TocDestinationEngineVLMChapterOpening,
)

_ALTO = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" HEIGHT="30">
        <String ID="W1" CONTENT="§." HPOS="100" VPOS="100" WIDTH="30" HEIGHT="30"/>
        <String ID="W2" CONTENT="50." HPOS="140" VPOS="100" WIDTH="50" HEIGHT="30"/>
      </TextLine>
      <TextLine ID="L2" HEIGHT="30">
        <String ID="W3" CONTENT="Britanie" HPOS="100" VPOS="150" WIDTH="120" HEIGHT="30"/>
        <String ID="W4" CONTENT="a" HPOS="230" VPOS="150" WIDTH="20" HEIGHT="30"/>
        <String ID="W5" CONTENT="Amerika." HPOS="260" VPOS="150" WIDTH="130" HEIGHT="30"/>
      </TextLine>
      <TextLine ID="L3" HEIGHT="30">
        <String ID="W6" CONTENT="Kapitola" HPOS="100" VPOS="600" WIDTH="130" HEIGHT="30"/>
        <String ID="W7" CONTENT="III." HPOS="240" VPOS="600" WIDTH="60" HEIGHT="30"/>
      </TextLine>
      <TextLine ID="L4" HEIGHT="30">
        <String ID="W8" CONTENT="Závěr" HPOS="100" VPOS="900" WIDTH="90" HEIGHT="30"/>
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
            content = json.dumps(content, ensure_ascii=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)]
        )

    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))


@contextlib.contextmanager
def _fake_serve(local_config):
    yield "http://127.0.0.1:18125/v1"


def _config(**overrides):
    vlm = {"vllm_server": {"model_dir": "toc/qwen-chapter-opening"}, **overrides.pop("vlm", {})}
    return {
        "name": "toc_destination_engine_vlm_chapter_opening",
        "vlm": vlm,
        **overrides,
    }


def _page(tmp_path, key="0010", *, image_size=(1000, 1500), alto_size=(1000, 1500)):
    image_path = tmp_path / f"{key}.jpg"
    alto_path = tmp_path / f"{key}.xml"
    Image.new("RGB", image_size, "white").save(image_path)
    alto_path.write_text(_ALTO, encoding="utf-8")
    return TocPageInput(
        page_key=key,
        position=9,
        image_path=image_path,
        alto_path=alto_path,
        image_dimensions=PageDimensions(*image_size),
        alto_dimensions=PageDimensions(*alto_size),
    )


def test_defaults_and_positive_single_entry(tmp_path):
    endpoint = _Endpoint(
        {
            "entries": [
                {
                    "designation": "§. 50.",
                    "partNumber": "50",
                    "titleInfo": [{"title": "Britanie a Amerika.", "lang": "cze"}],
                }
            ]
        },
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert len(endpoint.requests) == 1
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in endpoint.requests[0]
    assert endpoint.requests[0]["temperature"] == 0

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.page_key == "0010"
    assert entry.title is not None
    assert entry.title.text == "Britanie a Amerika."
    assert entry.title.lang == "cze"
    assert entry.title.bbox is not None
    assert entry.title.bbox.x == pytest.approx(100.0)
    assert entry.title.bbox.y == pytest.approx(150.0)
    assert entry.title.alto.words == ("W3", "W4", "W5")
    assert entry.designation is not None
    assert entry.designation.text == "§. 50."
    assert entry.designation.bbox is not None
    assert entry.designation.alto.words == ("W2",)
    assert entry.part_number is not None
    assert entry.part_number.text == "50"
    assert entry.part_number.bbox is not None
    assert entry.part_number.alto.words == ("W2",)
    assert entry.parallel_titles == ()
    assert len(result.reports) == 1
    assert result.reports[0].status == "ok"


def test_multiple_entries_preserve_order_and_scale_bbox(tmp_path):
    endpoint = _Endpoint(
        {
            "entries": [
                {"titleInfo": [{"title": "Britanie a Amerika.", "lang": "cze"}]},
                {"designation": "Kapitola III.", "partNumber": "III"},
                {"titleInfo": [{"title": "Závěr"}]},
            ]
        },
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path, image_size=(2000, 3000), alto_size=(1000, 1500))])

    assert len(result.entries) == 3
    first, second, third = result.entries

    assert first.title is not None and first.title.text == "Britanie a Amerika."
    assert first.title.bbox is not None
    assert first.title.bbox.x == pytest.approx(200.0)
    assert first.title.bbox.y == pytest.approx(300.0)
    assert first.designation is None
    assert first.part_number is None

    assert second.title is None
    assert second.designation is not None and second.designation.text == "Kapitola III."
    assert second.designation.bbox is not None
    assert second.designation.bbox.y == pytest.approx(1200.0)
    assert second.part_number is not None and second.part_number.text == "III"
    assert second.alignment_text() == "Kapitola III."

    assert third.title is not None and third.title.text == "Závěr"
    assert third.title.lang is None
    assert third.title.bbox is not None
    assert third.title.bbox.y == pytest.approx(1800.0)


def test_negative_empty_entries_returns_no_proposals(tmp_path):
    endpoint = _Endpoint({"entries": []})
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert result.entries == ()
    assert len(result.reports) == 1
    assert result.reports[0].status == "ok"


def test_optional_null_fields_parallel_titles_and_part_number_only(tmp_path):
    endpoint = _Endpoint(
        {
            "entries": [
                {
                    "designation": None,
                    "partNumber": None,
                    "titleInfo": [
                        {"title": "Britanie a Amerika.", "lang": "cze"},
                        {"title": "Britain and America", "lang": "eng"},
                    ],
                },
                {"partNumber": 50},
                {"designation": "   ", "partNumber": None, "titleInfo": []},
            ]
        },
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert len(result.entries) == 2
    first, second = result.entries
    assert first.title is not None and first.title.text == "Britanie a Amerika."
    assert len(first.parallel_titles) == 1
    assert first.parallel_titles[0].title is not None
    assert first.parallel_titles[0].title.text == "Britain and America"
    assert first.parallel_titles[0].title.lang == "eng"

    assert second.title is None
    assert second.designation is None
    assert second.part_number is not None
    assert second.part_number.text == "50"
    assert second.alignment_text() == "50"


def test_empty_pages_does_not_start_server():
    engine = TocDestinationEngineVLMChapterOpening(_config())
    with mock.patch.object(module, "serve") as serve_mock:
        result = engine.process([])
    assert result.entries == ()
    assert result.reports == ()
    serve_mock.assert_not_called()


def test_truncated_reply_is_skipped_and_reported(tmp_path):
    endpoint = _Endpoint(
        ('{"entries": [{"titleInfo": [{"title": "Brit', "length"),
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([_page(tmp_path)])

    assert result.entries == ()
    assert len(result.reports) == 1
    assert result.reports[0].status == "failed"


def test_config_validation_and_vlm_overrides():
    engine = TocDestinationEngineVLMChapterOpening(_config(vlm={"response_format": "raw", "max_tokens": 1024}))
    assert engine.vlm_config.response_format == "raw"
    assert engine.vlm_config.max_tokens == 1024

    with pytest.raises(ValueError, match="requires vlm.vllm_server"):
        TocDestinationEngineVLMChapterOpening({"name": "toc_destination_engine_vlm_chapter_opening"})
    with pytest.raises(ValueError, match="unsupported settings"):
        TocDestinationEngineVLMChapterOpening(_config(extra_key=1))
    with pytest.raises(ValueError, match="must not set api_url"):
        TocDestinationEngineVLMChapterOpening(_config(vlm={"api_url": "http://example.org"}))


def test_forced_process_uses_schema_and_reuses_session(tmp_path):
    endpoint = _Endpoint(
        {"entries": []},
        {
            "entries": [
                {"titleInfo": [{"title": "Britanie a Amerika.", "lang": "cze"}]},
                {"designation": "Kapitola III.", "partNumber": "III"},
            ]
        },
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    page = _page(tmp_path)
    serve_calls = 0

    @contextlib.contextmanager
    def counting_serve(local_config):
        nonlocal serve_calls
        serve_calls += 1
        yield "http://127.0.0.1:18125/v1"

    with mock.patch.object(module, "serve", side_effect=counting_serve):
        with engine.session():
            pass1 = engine.process([page])
            pass2 = engine.process([page], min_items_by_page={"0010": 2})

    assert serve_calls == 1
    assert pass1.entries == ()
    assert len(pass2.entries) == 2
    assert pass2.entries[0].title.text == "Britanie a Amerika."
    assert pass2.entries[1].designation.text == "Kapitola III."
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    rf = endpoint.requests[1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"]["properties"]["entries"]["minItems"] == 2


def test_forced_process_rejects_empty_entries_and_empty_objects(tmp_path):
    endpoint = _Endpoint({"entries": []}, {"entries": [{}]})
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    page1 = _page(tmp_path, key="0010")
    page2 = _page(tmp_path, key="0011")

    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([page1, page2], min_items_by_page={"0010": 1, "0011": 1})

    assert result.entries == ()
    assert len(result.reports) == 2
    assert all(report.status == "failed" for report in result.reports)


def test_process_enforces_only_specified_pages_and_leaves_others_normal(tmp_path):
    endpoint = _Endpoint(
        {"entries": []},
        {"entries": [{"titleInfo": [{"title": "Britanie a Amerika."}]}]},
    )
    engine = TocDestinationEngineVLMChapterOpening(_config(), client=endpoint.client())
    page1 = _page(tmp_path, key="0010")
    page2 = _page(tmp_path, key="0011")

    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([page1, page2], min_items_by_page={"0011": 1})

    assert len(result.entries) == 1
    assert result.entries[0].resolved_page_key() == "0011"
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    rf = endpoint.requests[1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"]["properties"]["entries"]["minItems"] == 1



def test_registered_in_toc_pipeline():
    from metakat.toc.engines.core.toc_core_engine_pipeline import _STAGE_ENGINES

    entry = _STAGE_ENGINES["destination"]["toc_destination_engine_vlm_chapter_opening"]
    assert entry.module == "metakat.toc.engines.core.toc_destination.engine_vlm_chapter_opening"
    assert entry.attribute == "TocDestinationEngineVLMChapterOpening"
