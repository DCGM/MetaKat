import contextlib
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from metakat.common.models import BoundingBox
from metakat.biblio.engines.core import biblio_core_engine_vlm_monograph as module
from metakat.biblio.engines.core.biblio_core_engine_vlm_monograph import (
    BiblioCoreEngineVLMMonograph,
)
from metakat.biblio.engines.core.definitions import load_biblio_core_engine
from metakat.biblio.engines.core.models import BiblioPage, TitlePageKind

_ALTO_TITLE = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" HEIGHT="48">
        <String ID="W1" CONTENT="BABIČKA" HPOS="200" VPOS="200" WIDTH="300" HEIGHT="48"/>
      </TextLine>
      <TextLine ID="L2" HEIGHT="48">
        <String ID="W2" CONTENT="Božena" HPOS="220" VPOS="300" WIDTH="140" HEIGHT="48"/>
        <String ID="W3" CONTENT="Němcová" HPOS="370" VPOS="300" WIDTH="170" HEIGHT="48"/>
      </TextLine>
    </TextBlock>
    <TextBlock ID="B2">
      <TextLine ID="L3" HEIGHT="48">
        <String ID="W4" CONTENT="V" HPOS="220" VPOS="1200" WIDTH="30" HEIGHT="48"/>
        <String ID="W5" CONTENT="Praze" HPOS="260" VPOS="1200" WIDTH="110" HEIGHT="48"/>
        <String ID="W6" CONTENT="1855." HPOS="380" VPOS="1200" WIDTH="100" HEIGHT="48"/>
      </TextLine>
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>
"""

_ALTO_IMPRINT = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P2" WIDTH="1000" HEIGHT="1500"><PrintSpace>
    <TextBlock ID="B1">
      <TextLine ID="L1" HEIGHT="48">
        <String ID="W1" CONTENT="Tiskem" HPOS="100" VPOS="1200" WIDTH="120" HEIGHT="48"/>
        <String ID="W2" CONTENT="Jar." HPOS="230" VPOS="1200" WIDTH="70" HEIGHT="48"/>
        <String ID="W3" CONTENT="Pospíšila." HPOS="310" VPOS="1200" WIDTH="180" HEIGHT="48"/>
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
    vlm = {"vllm_server": {"model_dir": "models/metakat-monograph-biblio-qwen"}, **overrides.pop("vlm", {})}
    return {
        "name": "biblio_core_engine_vlm_monograph",
        "vlm": vlm,
        **overrides,
    }


def _page(tmp_path, key="0001", alto_xml=_ALTO_TITLE, *, image_size=(1000, 1500)):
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
            "titleInfo": [{"title": "BABIČKA", "lang": "cze"}],
            "agents": [{"role": "author", "type": "personal", "name": "Božena Němcová"}],
            "publication": [{"placeTerm": ["V Praze"], "dateIssued": "1855"}],
            "language": ["cze"],
            "pageKind": "titlePage",
        }
    )
    engine = BiblioCoreEngineVLMMonograph(_config(), client=endpoint.client())
    page = _page(tmp_path, "0001")

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(page,)])

    assert len(result.spans) == 1
    span = result.spans[0]
    assert span is not None
    assert span.page_keys == ("0001",)
    assert span.kind == TitlePageKind.TITLE_PAGE
    assert span.reading.title_infos[0].title.text == "BABIČKA"
    assert span.reading.title_infos[0].title.lang == "cze"
    assert span.reading.title_infos[0].title.bbox is not None
    assert span.reading.title_infos[0].title.alto.words == ("W1",)
    assert span.reading.agents[0].name.text == "Božena Němcová"
    assert span.reading.agents[0].name.alto.words == ("W2", "W3")
    assert span.reading.publications[0].date_issued.text == "1855"

    # Prompt has single user message (no system prompt) with ALTO text and line24 image (48px -> 24px => 500x750, min_pixels=393216 -> 512x768)
    assert len(endpoint.requests) == 1
    messages = endpoint.requests[0]["messages"]
    assert [m["role"] for m in messages] == ["user"]
    text_part = messages[0]["content"][0]["text"]
    assert "BABIČKA\nBožena Němcová\n\nV Praze 1855." == text_part
    assert len(result.reports) == 1
    assert result.reports[0].core_engine == "biblio_core_engine_vlm_monograph"
    assert result.reports[0].images[0].original == (1000, 1500)
    assert result.reports[0].images[0].sent == (512, 768)


def test_multipage_span_reads_each_page_and_merges(tmp_path):
    endpoint = _Endpoint(
        {
            "titleInfo": [{"title": "BABIČKA", "lang": "cze"}],
            "pageKind": "titlePage",
        },
        {
            "manufacture": [{"manufacturePublisher": ["Jar. Pospíšila"]}],
            "pageKind": "imprint",
        },
    )
    engine = BiblioCoreEngineVLMMonograph(_config(), client=endpoint.client())
    p1 = _page(tmp_path, "0001", _ALTO_TITLE)
    p2 = _page(tmp_path, "0002", _ALTO_IMPRINT)

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(p1, p2)])

    assert len(endpoint.requests) == 2
    assert len(result.spans) == 1
    span = result.spans[0]
    assert span is not None
    assert span.page_keys == ("0001", "0002")
    assert span.kind == TitlePageKind.TITLE_PAGE
    assert span.reading.title_infos[0].title.page_key == "0001"
    assert span.reading.manufactures[0].manufacturers[0].text == "Jar. Pospíšila"
    assert span.reading.manufactures[0].manufacturers[0].page_key == "0002"
    assert len(result.reports) == 2


def test_page_without_alto_and_malformed_reply(tmp_path):
    endpoint = _Endpoint(
        {"titleInfo": [{"title": "BEZ ALTO", "lang": "cze"}]},
        ("not valid json", "stop"),
    )
    engine = BiblioCoreEngineVLMMonograph(_config(), client=endpoint.client())
    p1 = _page(tmp_path, "0001", alto_xml=None)
    p2 = _page(tmp_path, "0002", _ALTO_TITLE)

    with mock.patch.object(module, "serve", _fake_serve):
        result = engine.process([(p1,), (p2,)])

    assert result.spans[0] is not None
    assert result.spans[0].reading.title_infos[0].title.text == "BEZ ALTO"
    assert result.spans[0].reading.title_infos[0].title.bbox is None
    assert result.spans[1] is None
    assert len(result.reports) == 2


def test_config_validation_and_registry_resolution():
    with pytest.raises(ValueError, match="vlm.vllm_server"):
        BiblioCoreEngineVLMMonograph({"name": "biblio_core_engine_vlm_monograph"})
    with pytest.raises(ValueError, match="unsupported settings"):
        BiblioCoreEngineVLMMonograph(_config(unknown_key=1))
    with pytest.raises(ValueError, match="confidence"):
        BiblioCoreEngineVLMMonograph(_config(confidence=2.0))

    engine = load_biblio_core_engine(_config())
    assert isinstance(engine, BiblioCoreEngineVLMMonograph)


def test_boxes_are_in_pixels_of_an_image_of_another_size(tmp_path):
    # The ALTO describes the page at 1000x1500; at half the image size the
    # title's box is half the one on the full-size image.
    reply = {"titleInfo": [{"title": "BABIČKA", "lang": "cze"}], "pageKind": "titlePage"}
    boxes = []
    for size, folder in (((1000, 1500), "full"), ((500, 750), "half")):
        (tmp_path / folder).mkdir()
        engine = BiblioCoreEngineVLMMonograph(_config(), client=_Endpoint(reply).client())
        with mock.patch.object(module, "serve", _fake_serve):
            result = engine.process([(_page(tmp_path / folder, image_size=size),)])
        boxes.append(result.spans[0].reading.title_infos[0].title.bbox)

    full, half = boxes
    assert half == BoundingBox(full.x / 2, full.y / 2, full.width / 2, full.height / 2)
