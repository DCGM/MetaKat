import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from metakat.common.models import BoundingBox
from metakat.biblio.engines.core import biblio_core_engine_vlm_periodical as module
from metakat.biblio.engines.core.biblio_core_engine_vlm_periodical import (
    BiblioCoreEngineVLMPeriodical,
)
from metakat.biblio.engines.core.definitions import load_biblio_core_engine
from metakat.biblio.engines.core.models import BiblioPage

_ALTO_MASTHEAD = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" VPOS="100" HEIGHT="72">
        <String ID="W1" CONTENT="VESMÍR" HPOS="300" VPOS="100" WIDTH="400" HEIGHT="72"/>
      </TextLine>
      <TextLine ID="L2" VPOS="200" HEIGHT="48">
        <String ID="W2" CONTENT="Ročník" HPOS="100" VPOS="200" WIDTH="120" HEIGHT="48"/>
        <String ID="W3" CONTENT="XII." HPOS="230" VPOS="200" WIDTH="80" HEIGHT="48"/>
        <String ID="W4" CONTENT="Číslo" HPOS="400" VPOS="200" WIDTH="100" HEIGHT="48"/>
        <String ID="W5" CONTENT="4." HPOS="510" VPOS="200" WIDTH="50" HEIGHT="48"/>
      </TextLine>
    </TextBlock>
    <TextBlock ID="B2">
      <TextLine ID="L3" VPOS="1200" HEIGHT="48">
        <String ID="W6" CONTENT="V" HPOS="220" VPOS="1200" WIDTH="30" HEIGHT="48"/>
        <String ID="W7" CONTENT="Praze" HPOS="260" VPOS="1200" WIDTH="110" HEIGHT="48"/>
        <String ID="W8" CONTENT="1883." HPOS="380" VPOS="1200" WIDTH="100" HEIGHT="48"/>
      </TextLine>
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>
"""

_ALTO_WITH_DENSE_BODY = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="2000"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L0" VPOS="80" HEIGHT="80">
        <String ID="W0" CONTENT="NÁRODNÍ" HPOS="200" VPOS="80" WIDTH="300" HEIGHT="80"/>
        <String ID="W1" CONTENT="LISTY" HPOS="520" VPOS="80" WIDTH="200" HEIGHT="80"/>
      </TextLine>
    </TextBlock>
    <TextBlock ID="B2">
""" + "".join(
    f'      <TextLine ID="BL{i}" VPOS="{300 + i * 35}" HEIGHT="24">'
    f'<String ID="BW{i}" CONTENT="Long body text line number {i:02d} in the article column." '
    f'HPOS="100" VPOS="{300 + i * 35}" WIDTH="800" HEIGHT="24"/></TextLine>\n'
    for i in range(14)
) + """\
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>
"""

_ALTO_IMPRINT = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P2" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" VPOS="1200" HEIGHT="48">
        <String ID="W1" CONTENT="Tiskem" HPOS="100" VPOS="1200" WIDTH="120" HEIGHT="48"/>
        <String ID="W2" CONTENT="Edv." HPOS="230" VPOS="1200" WIDTH="80" HEIGHT="48"/>
        <String ID="W3" CONTENT="Grégra." HPOS="320" VPOS="1200" WIDTH="140" HEIGHT="48"/>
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
    yield "http://127.0.0.1:18126/v1"


def _config(**overrides):
    vlm = {"vllm_server": {"model_dir": "models/metakat-periodical-biblio-qwen"}, **overrides.pop("vlm", {})}
    return {
        "name": "biblio_core_engine_vlm_periodical",
        "vlm": vlm,
        **overrides,
    }


def _page(tmp_path, key="0001", alto_xml=_ALTO_MASTHEAD, *, image_size=(1000, 1500)):
    image_path = tmp_path / f"{key}.jpg"
    Image.new("RGB", image_size, "white").save(image_path)
    alto_path = None
    if alto_xml is not None:
        alto_path = tmp_path / f"{key}.xml"
        alto_path.write_text(alto_xml, encoding="utf-8")
    return BiblioPage(image=str(image_path), alto=None if alto_path is None else str(alto_path))


def test_single_page_extraction_and_alignment(tmp_path):
    endpoint = _Endpoint(
        {
            "periodical": [{"periodicalTitle": "VESMÍR", "lang": "cze"}],
            "volume": {"volumePartNumber": "Ročník XII.", "volumeDateIssued": "1883"},
            "issue": {"issuePartNumber": "Číslo 4."},
            "publication": [{"placeTerm": ["V Praze"], "dateIssued": "1883"}],
            "language": ["cze"],
        }
    )
    engine = BiblioCoreEngineVLMPeriodical(_config(), client=endpoint.client())
    page = _page(tmp_path, "0001")

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(page,)])

    assert len(result.spans) == 1
    span = result.spans[0]
    assert span is not None
    assert span.page_keys == ("0001",)
    assert span.reading.title_infos[0].title.text == "VESMÍR"
    assert span.reading.title_infos[0].title.lang == "cze"
    assert span.reading.title_infos[0].title.bbox is not None
    assert span.reading.title_infos[0].title.alto.words == ("W1",)
    assert span.periodical_volume is not None
    assert span.periodical_volume.title_infos[0].part_number.text == "Ročník XII."
    assert span.periodical_volume.title_infos[0].part_number.alto.words == ("W2", "W3")
    assert span.periodical_issue is not None
    assert span.periodical_issue.title_infos[0].part_number.text == "Číslo 4."
    assert span.periodical_issue.title_infos[0].part_number.alto.words == ("W4", "W5")
    assert span.supplement is False

    # Prompt has single user message (no system prompt) with body-text-cut ALTO text and line24 image.
    assert len(endpoint.requests) == 1
    messages = endpoint.requests[0]["messages"]
    assert [m["role"] for m in messages] == ["user"]
    text_part = messages[0]["content"][0]["text"]
    assert text_part == "VESMÍR\nRočník XII. Číslo 4.\n\nV Praze 1883."
    assert len(result.reports) == 1
    assert result.reports[0].core_engine == "biblio_core_engine_vlm_periodical"
    assert result.reports[0].images[0].original == (1000, 1500)
    assert result.reports[0].images[0].sent == (512, 768)


def test_dense_body_text_is_cut_from_prompt(tmp_path):
    endpoint = _Endpoint(
        {
            "periodical": [{"periodicalTitle": "NÁRODNÍ LISTY", "lang": "cze"}],
            "supplement": {},
            "language": ["cze"],
        }
    )
    engine = BiblioCoreEngineVLMPeriodical(_config(), client=endpoint.client())
    page = _page(tmp_path, "0001", _ALTO_WITH_DENSE_BODY, image_size=(1000, 2000))

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(page,)])

    span = result.spans[0]
    assert span is not None
    assert span.supplement is True
    assert span.supplement_numbering is None
    text_part = endpoint.requests[0]["messages"][0]["content"][0]["text"]
    assert "NÁRODNÍ LISTY" in text_part
    assert "[... 14 lines of body text omitted ...]" in text_part
    assert "Long body text line number 05" not in text_part


def test_multipage_span_reads_each_page_and_merges(tmp_path):
    endpoint = _Endpoint(
        {
            "periodical": [{"periodicalTitle": "VESMÍR", "lang": "cze"}],
            "volume": {"volumePartNumber": "Ročník XII."},
        },
        {
            "manufacture": [{"manufacturePublisher": ["Edv. Grégra"]}],
        },
    )
    engine = BiblioCoreEngineVLMPeriodical(_config(), client=endpoint.client())
    p1 = _page(tmp_path, "0001", _ALTO_MASTHEAD)
    p2 = _page(tmp_path, "0002", _ALTO_IMPRINT)

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(p1, p2)])

    assert len(endpoint.requests) == 2
    assert len(result.spans) == 1
    span = result.spans[0]
    assert span is not None
    assert span.page_keys == ("0001", "0002")
    assert span.reading.title_infos[0].title.page_key == "0001"
    assert span.reading.manufactures[0].manufacturers[0].text == "Edv. Grégra"
    assert span.reading.manufactures[0].manufacturers[0].page_key == "0002"
    assert len(result.reports) == 2


def test_page_without_alto_and_malformed_reply(tmp_path):
    endpoint = _Endpoint(
        {"periodical": [{"periodicalTitle": "BEZ ALTO", "lang": "cze"}]},
        ("not valid json", "stop"),
    )
    engine = BiblioCoreEngineVLMPeriodical(_config(), client=endpoint.client())
    p1 = _page(tmp_path, "0001", alto_xml=None)
    p2 = _page(tmp_path, "0002", _ALTO_MASTHEAD)

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(p1,), (p2,)])

    assert result.spans[0] is not None
    assert result.spans[0].reading.title_infos[0].title.text == "BEZ ALTO"
    assert result.spans[0].reading.title_infos[0].title.bbox is None
    assert result.spans[1] is None
    assert len(result.reports) == 2


def test_config_validation_and_registry_resolution():
    with pytest.raises(ValueError, match="vlm.vllm_server"):
        BiblioCoreEngineVLMPeriodical({"name": "biblio_core_engine_vlm_periodical"})
    with pytest.raises(ValueError, match="unsupported settings"):
        BiblioCoreEngineVLMPeriodical(_config(unknown_key=1))
    with pytest.raises(ValueError, match="confidence"):
        BiblioCoreEngineVLMPeriodical(_config(confidence=2.0))

    engine = load_biblio_core_engine(_config())
    assert isinstance(engine, BiblioCoreEngineVLMPeriodical)


def test_boxes_are_in_pixels_of_an_image_of_another_size(tmp_path):
    # The ALTO describes the page at 1000x1500; at half the image size the
    # title's box is half the one on the full-size image.
    reply = {"periodical": [{"periodicalTitle": "VESMÍR", "lang": "cze"}]}
    boxes = []
    for size, folder in (((1000, 1500), "full"), ((500, 750), "half")):
        (tmp_path / folder).mkdir()
        engine = BiblioCoreEngineVLMPeriodical(_config(), client=_Endpoint(reply).client())
        with mock.patch.object(module, "serve", _fake_serve):
            result = engine.process([(_page(tmp_path / folder, image_size=size),)])
        boxes.append(result.spans[0].reading.title_infos[0].title.bbox)

    full, half = boxes
    assert half == BoundingBox(full.x / 2, full.y / 2, full.width / 2, full.height / 2)
