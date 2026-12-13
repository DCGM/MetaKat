import base64
import contextlib
import io
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from metakat.common.models import AgentRole, AltoRefs
from metakat.schemas.base_objects import TocEntryKind
from metakat.toc.engines.core.models import TocPageInput, TocPageNumberKind
from metakat.toc.engines.core.toc_core_engine_pipeline import check_toc_pipeline_stages
from metakat.toc.engines.core.toc_extraction import engine_vlm_windowed as module
from metakat.toc.engines.core.toc_extraction.engine_vlm_windowed import TocExtractionEngineVLMWindowed
from metakat.toc.engines.core.toc_extraction.vlm_windowed.windowing import (
    GUTTER_WIDTH,
    SEAM_TILE_SIZE,
    Line,
    advance,
    fit_marked_window,
    line24_target_size,
    prompt,
    read_alto,
    reading_regions,
    render_window,
    scan_window_size,
    restore_source_pages,
    split_window,
    stitch_window,
    window_plan,
)

_ALTO = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="{width}" HEIGHT="{height}"><PrintSpace>{blocks}</PrintSpace></Page></Layout>
</alto>
"""


def _line(block, line, y, *words, height=30):
    strings = "".join(
        f'<String ID="{block}{line}W{index}" CONTENT="{text}" HPOS="{x}" VPOS="{y}" WIDTH="{w}" HEIGHT="{height}"/>'
        for index, (text, x, w) in enumerate(words)
    )
    return f'<TextBlock ID="{block}"><TextLine ID="{block}L{line}">{strings}</TextLine></TextBlock>'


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


def _config(**overrides):
    vlm = {"vllm_server": {"model_dir": "toc/qwen-toc"}, **overrides.pop("vlm", {})}
    return {
        "name": "toc_extraction_engine_vlm_windowed",
        "vlm": vlm,
        **overrides,
    }


def _decode_request_image(request):
    parts = request["messages"][0]["content"]
    image_url = next(part["image_url"]["url"] for part in parts if part["type"] == "image_url")
    payload = image_url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(payload)))


def _request_text(request):
    parts = request["messages"][0]["content"]
    return next(part["text"] for part in parts if part["type"] == "text")


@contextlib.contextmanager
def _fake_serve(local_config):
    yield "http://127.0.0.1:18123/v1"


@pytest.fixture
def multipage_toc(tmp_path):
    first_alto = _ALTO.format(
        width=1000,
        height=1500,
        blocks=(
            _line("A", 1, 100, ("OBSAH", 400, 120))
            + _line("B", 2, 200, ("I.", 100, 30), ("Úvod", 140, 100), ("5", 800, 20))
            + _line("C", 3, 300, ("II.", 100, 30), ("Les", 140, 60), ("a", 210, 20), ("voda", 240, 90), ("12", 800, 30))
            + _line("D", 4, 400, ("III.", 100, 40), ("Závěr", 150, 100), ("30", 800, 30))
        ),
    )
    second_alto = _ALTO.format(
        width=1000,
        height=1500,
        blocks=(
            _line("E", 1, 100, ("Jan", 100, 40), ("Novák:", 150, 60), ("Pramen", 220, 120), ("u", 350, 15), ("cesty", 370, 60), ("34", 800, 30))
            + _line("F", 2, 200, ("Recenze:", 100, 90), ("Karel", 200, 60), ("Čapek:", 270, 70), ("R.U.R.", 350, 80), ("40", 800, 30))
        ),
    )
    pages = []
    for position, (key, alto) in enumerate((("0007", first_alto), ("0008", second_alto))):
        Image.new("RGB", (1000, 1500), "white").save(tmp_path / f"{key}.jpg")
        (tmp_path / f"{key}.xml").write_text(alto, encoding="utf-8")
        pages.append(TocPageInput(key, 6 + position, tmp_path / f"{key}.jpg", tmp_path / f"{key}.xml"))
    return pages


def test_reading_regions_splits_two_columns_and_spanning_heading():
    lines = [Line(250, 40, 750, 70, "OBSAH ROČNÍKU")]
    for index in range(10):
        y = 120 + index * 40
        lines.append(Line(60, y, 420, y + 25, f"Levá kapitola {index}"))
        lines.append(Line(560, y, 920, y + 25, f"Pravá kapitola {index}"))
    cuts, regions = reading_regions(1000, 1000, lines)
    assert len(cuts) == 1
    assert 420 <= cuts[0] <= 560
    assert len(regions) == 3
    assert [line.text for line in regions[0][1]] == ["OBSAH ROČNÍKU"]
    assert all(line.text.startswith("Levá") for line in regions[1][1])
    assert all(line.text.startswith("Pravá") for line in regions[2][1])


def test_line24_target_size_respects_min_width_and_token_cap():
    assert line24_target_size((400, 600), 48) == (400, 600)
    assert line24_target_size((1200, 1800), 96) == (512, 768)
    assert scan_window_size((0, 0, 600, 900), 24, (1000, 1500), (500, 750)) == (300, 450)
    w, h = line24_target_size((3000, 5000), 24)
    assert max(1, round(w / 32)) * max(1, round(h / 32)) <= 2500


def test_advance_and_restore_source_pages():
    headings, recent = [], []
    advance(
        headings,
        recent,
        [
            {"level": 1, "kind": "heading", "titleInfo": [{"title": "Část I"}], "tocPage": 0},
            {"level": 2, "kind": "item", "titleInfo": [{"title": "A"}], "tocPage": 0},
            {"level": 2, "kind": "item", "titleInfo": [{"title": "B"}], "tocPage": 1},
            {"level": 2, "kind": "item", "titleInfo": [{"title": "C"}], "tocPage": 1},
        ],
    )
    assert headings == [{"level": 1, "kind": "heading", "titleInfo": [{"title": "Část I"}]}]
    assert [item["titleInfo"][0]["title"] for item in recent] == ["B", "C"]
    assert all("tocPage" not in item for item in recent)

    restored = restore_source_pages(
        [{"title": "x", "tocPage": 0}, {"title": "y", "tocPage": 1}],
        [3, 4],
    )
    assert [item["tocPage"] for item in restored] == [3, 4]
    with pytest.raises(ValueError, match="Invalid tocPage"):
        restore_source_pages([{"tocPage": 2}], [3, 4])


def test_stitched_window_keeps_narrow_previous_crop_at_native_size():
    window = {"crop": [0, 0, 400, 600], "core": [0, 0, 400, 600], "before": [], "lines": []}
    previous_regions = [((0, 0, 100, 100), [Line(0, 10, 100, 30, "Previous line")])]
    stitched = stitch_window(window, (400, 600), "previous", (100, 100), previous_regions,
                             previous_image_size=(100, 100))
    assert stitched["previous_parts"][0][1:] == (100, 100)
    previous = Image.new("RGB", (100, 100), "red")
    current = Image.new("RGB", (400, 600), "blue")
    rendered = render_window(current, stitched, 400, 600, previous_image=previous)
    assert rendered.getpixel((GUTTER_WIDTH + 99, 2)) == (255, 0, 0)
    assert rendered.getpixel((GUTTER_WIDTH + 100, 2)) == (255, 255, 255)


@pytest.mark.parametrize("with_previous", [False, True])
def test_final_toc_image_fits_visual_budget(with_previous):
    size = (1615, 1599)
    window = {"crop": [0, 0, *size], "core": [0, 0, *size], "before": [], "lines": []}
    previous = None
    if with_previous:
        previous = Image.new("RGB", (1600, 512), "red")
        previous_regions = [((0, 0, 1600, 512), [Line(0, 0, 1600, 512, "Previous line")])]
        window = stitch_window(window, size, "previous", previous.size, previous_regions,
                               previous_image_size=previous.size)
    image = Image.new("RGB", size, "blue")
    fitted, fitted_size = fit_marked_window(window, size)
    rendered = render_window(image, fitted, *size, fitted_size, previous)
    assert fitted_size != size
    assert round(rendered.width / 32) * round(rendered.height / 32) <= 2500
    if with_previous:
        assert fitted["page_seams"][0] == sum(part[2] for part in fitted["previous_parts"])
        assert fitted["core"][1] == fitted["page_seams"][0]


def test_stitched_window_renders_left_stripe_and_horizontal_checker_seam(multipage_toc):
    pw, ph, plines = read_alto(multipage_toc[0].alto_path)
    _, prev_regions = reading_regions(pw, ph, plines)
    w, h, lines = read_alto(multipage_toc[1].alto_path)
    _, regions = reading_regions(w, h, lines)
    win = window_plan(regions)[0]
    size = line24_target_size((w, h), 30)
    stitched = stitch_window(win, size, multipage_toc[0].page_key, (pw, ph), prev_regions)

    with Image.open(multipage_toc[0].image_path) as pimg, Image.open(multipage_toc[1].image_path) as img:
        rendered = render_window(img.convert("RGB"), stitched, w, h, size, pimg.convert("RGB"))

    assert rendered.width == stitched["content_width"] + GUTTER_WIDTH
    assert rendered.height == stitched["content_height"] + SEAM_TILE_SIZE
    # Left gutter is white beside previous-page context and black beside target rows.
    assert rendered.getpixel((4, 2)) == (255, 255, 255)
    assert rendered.getpixel((4, rendered.height - 10)) == (0, 0, 0)
    # Checker seam has alternating black and white 12px tiles.
    seam_y = stitched["page_seams"][0] + 4
    assert rendered.getpixel((GUTTER_WIDTH + 2, seam_y)) == (0, 0, 0)
    assert rendered.getpixel((GUTTER_WIDTH + SEAM_TILE_SIZE + 2, seam_y)) == (255, 255, 255)

    text = prompt(stitched, [], [])
    assert "Use tocPage 0 above the stripe or 1 below it." in text
    assert "Page border in the image (coordinates out of 1000): y " in text
    assert "OCR above: II. Les a voda 12 III. Závěr 30" in text


def test_multipage_windowed_extraction_stitches_carries_context_and_grounds_alto(multipage_toc):
    endpoint = _Endpoint(
        # Scan 0007, window 0 (lines 1-2)
        {"entries": [
            {"tocPage": 0, "level": 1, "kind": "item", "partNumber": "I", "designation": "I.",
             "titleInfo": [{"title": "Úvod", "lang": "cze"}], "pageReference": "5", "pages": ["5"]},
        ]},
        # Scan 0007, window 1 (lines 3-4)
        {"entries": [
            {"tocPage": 0, "level": 1, "kind": "heading", "partNumber": "II", "designation": "II.",
             "titleInfo": [{"title": "Les a voda", "lang": "cze"}], "pageReference": "12", "pages": ["12"]},
        ]},
        # Scan 0008, window 0 (stitched with 0007): emits one entry attributed to scan 0 (0007)
        # and two entries on scan 1 (0008), including an untitled review with reviewedWorks.
        {"entries": [
            {"tocPage": 0, "level": 1, "kind": "item", "partNumber": "III", "designation": "III.",
             "titleInfo": [{"title": "Závěr", "lang": "cze"}], "pageReference": "30", "pages": ["30"]},
            {"tocPage": 1, "level": 2, "kind": "item",
             "titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}],
             "agents": [{"role": "author", "type": "personal", "name": "Jan Novák"}],
             "pageReference": "34", "pages": ["34"]},
            {"tocPage": 1, "level": 2, "kind": "item", "genre": "review", "titleInfo": [],
             "reviewedWorks": [{"titleInfo": [{"title": "R.U.R.", "lang": "cze"}]}],
             "pageReference": "40", "pages": ["40"]},
        ]},
    )

    engine = TocExtractionEngineVLMWindowed(_config(max_lines=2), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve) as served:
        result = engine.process(multipage_toc)

    assert served.call_count == 1
    assert len(endpoint.requests) == 3
    assert endpoint.requests[0]["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in endpoint.requests[0]

    # Window 0: single page, empty previous context.
    req0 = _request_text(endpoint.requests[0])
    assert "Use tocPage 0 for this view." in req0
    assert 'Previous TOC context: {"headings":[],"recentItems":[]}' in req0

    # Window 1: same scan, carries recent item from window 0.
    req1 = _request_text(endpoint.requests[1])
    assert "Use tocPage 0 for this view." in req1
    assert '"title":"Úvod"' in req1

    # Window 2: stitched boundary view, carries heading + recent item from scan 0007.
    req2 = _request_text(endpoint.requests[2])
    assert "Use tocPage 0 above the stripe or 1 below it." in req2
    assert '"title":"Les a voda"' in req2
    assert '"title":"Úvod"' in req2
    assert _decode_request_image(endpoint.requests[2]).width > 512

    # Three root entries: I. Úvod (0007), II. Les a voda (0007), III. Závěr (0007) with two children on 0008.
    assert len(result.entries) == 3
    intro, forest, conclusion = result.entries
    assert intro.toc_page_key == "0007"
    assert intro.title_toc_page.text == "Úvod"
    assert intro.title_toc_page.alto == AltoRefs(blocks=("B",), lines=("BL2",), words=("B2W1",))
    assert intro.page_number_toc_page.kind is TocPageNumberKind.SINGLE

    assert forest.kind_toc_page.text == TocEntryKind.HEADING
    assert forest.toc_page_key == "0007"

    assert conclusion.toc_page_key == "0007"
    assert conclusion.title_toc_page.text == "Závěr"
    assert len(conclusion.children) == 2

    article, review = conclusion.children
    assert article.toc_page_key == "0008"
    assert article.title_toc_page.text == "Pramen u cesty"
    assert article.agents_toc_page[0].role is AgentRole.AUTHOR
    assert article.agents_toc_page[0].name.text == "Jan Novák"

    assert review.toc_page_key == "0008"
    assert review.title_toc_page is None
    assert len(review.reviewed_works_toc_page) == 1
    assert review.reviewed_works_toc_page[0].title is not None
    assert review.reviewed_works_toc_page[0].title.text == "R.U.R."

    assert len(result.reports) == 3
    assert [report.core_engine for report in result.reports] == ["toc_extraction_engine_vlm_windowed"] * 3
    assert result.reports[2].page_keys == ("0007", "0008")


def test_malformed_window_is_skipped_and_invalid_toc_page_falls_back(multipage_toc):
    endpoint = _Endpoint(
        "not valid json",
        {"entries": [
            {"tocPage": 99, "level": 1, "kind": "item",
             "titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}], "pageReference": "34", "pages": ["34"]},
        ]},
    )
    engine = TocExtractionEngineVLMWindowed(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process(multipage_toc)

    assert len(result.entries) == 1
    assert result.entries[0].toc_page_key == "0008"
    assert result.entries[0].title_toc_page.text == "Pramen u cesty"
    assert len(result.reports) == 2
    assert result.reports[0].status == "failed"
    assert result.reports[1].status == "ok"


def test_empty_toc_pages_returns_empty_without_starting_vllm():
    engine = TocExtractionEngineVLMWindowed(_config(), client=_Endpoint().client())
    with mock.patch.object(module, "serve") as served:
        result = engine.process([])
    assert result.entries == ()
    served.assert_not_called()


def test_config_validation_and_pipeline_preflight():
    with pytest.raises(ValueError, match="requires vlm.vllm_server"):
        TocExtractionEngineVLMWindowed({"name": "toc_extraction_engine_vlm_windowed"})
    with pytest.raises(ValueError, match="unsupported settings"):
        TocExtractionEngineVLMWindowed(_config(prompt_profile="book"))
    with pytest.raises(ValueError, match="must not set api_url"):
        TocExtractionEngineVLMWindowed(_config(vlm={"api_url": "http://example.org"}))
    with pytest.raises(ValueError, match="confidence"):
        TocExtractionEngineVLMWindowed(_config(confidence=1.5))
    with pytest.raises(ValueError, match="max_lines"):
        TocExtractionEngineVLMWindowed(_config(max_lines=0))

    check_toc_pipeline_stages({
        "name": "toc_core_engine_pipeline",
        "destination": {"name": "toc_destination_engine_vlm_article_opening"},
        "extraction": {"name": "toc_extraction_engine_vlm_windowed"},
        "alignment": {"name": "toc_alignment_engine_fuzzy"},
    })


def test_split_window_halves_rows_and_preserves_context(multipage_toc):
    w, h, lines = read_alto(multipage_toc[0].alto_path)
    _, regions = reading_regions(w, h, lines)
    full = window_plan(regions, max_lines=32)[0]
    assert len(full["lines"]) == 4

    top, bottom = split_window(full, regions)
    assert top["lines"] == full["lines"][:2]
    assert top["before"] == []
    assert top["after"] == full["lines"][2:4]
    assert bottom["lines"] == full["lines"][2:]
    assert bottom["before"] == full["lines"][:2]
    assert bottom["after"] == []

    top_a, top_b = split_window(top, regions)
    assert len(top_a["lines"]) == 1
    assert len(top_b["lines"]) == 1
    assert split_window(top_a, regions) is None


def test_truncated_window_splits_and_carries_context_and_stitch(multipage_toc):
    endpoint = _Endpoint(
        # Scan 0007 w0 (4 lines) truncates -> splits into w0a (2 lines) + w0b (2 lines).
        ('{"entries": [{"tocPage": 0, "level": 1', "length"),
        # Scan 0007 w0a (first 2 lines)
        {"entries": [
            {"tocPage": 0, "level": 1, "kind": "heading", "partNumber": "I", "designation": "I.",
             "titleInfo": [{"title": "Úvod", "lang": "cze"}], "pageReference": "5", "pages": ["5"]},
        ]},
        # Scan 0007 w0b (last 2 lines)
        {"entries": [
            {"tocPage": 0, "level": 2, "kind": "item", "partNumber": "II", "designation": "II.",
             "titleInfo": [{"title": "Les a voda", "lang": "cze"}], "pageReference": "12", "pages": ["12"]},
        ]},
        # Scan 0008 w0 (2 lines, stitched with 0007) truncates -> splits into w0a (stitched) + w0b (unstitched).
        ('{"entries": [{"tocPage": 1', "length"),
        # Scan 0008 w0a (stitched, 1 line)
        {"entries": [
            {"tocPage": 1, "level": 2, "kind": "item",
             "titleInfo": [{"title": "Pramen u cesty", "lang": "cze"}], "pageReference": "34", "pages": ["34"]},
        ]},
        # Scan 0008 w0b (unstitched, 1 line)
        {"entries": [
            {"tocPage": 0, "level": 2, "kind": "item", "genre": "review", "titleInfo": [],
             "reviewedWorks": [{"titleInfo": [{"title": "R.U.R.", "lang": "cze"}]}],
             "pageReference": "40", "pages": ["40"]},
        ]},
    )

    engine = TocExtractionEngineVLMWindowed(_config(), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process(multipage_toc)

    assert len(endpoint.requests) == 6
    # w0b on scan 0007 receives the heading emitted by w0a.
    assert '"title":"Úvod"' in _request_text(endpoint.requests[2])
    # w0a on scan 0008 keeps the previous-page stitch; w0b is single-page unstitched.
    assert "Use tocPage 0 above the stripe or 1 below it." in _request_text(endpoint.requests[4])
    assert "Use tocPage 0 for this view." in _request_text(endpoint.requests[5])

    assert [report.status for report in result.reports] == ["failed", "ok", "ok", "failed", "ok", "ok"]
    assert result.reports[3].page_keys == ("0007", "0008")
    assert result.reports[4].page_keys == ("0007", "0008")
    assert result.reports[5].page_keys == ("0008",)

    assert len(result.entries) == 1
    root = result.entries[0]
    assert root.title_toc_page.text == "Úvod"
    assert [child.toc_page_key for child in root.children] == ["0007", "0008", "0008"]


def test_truncated_single_line_window_is_skipped(multipage_toc):
    endpoint = _Endpoint(
        ('{"entries": [', "length"),
        {"entries": []},
    )
    engine = TocExtractionEngineVLMWindowed(_config(max_lines=1), client=endpoint.client())
    with mock.patch.object(module, "serve", side_effect=_fake_serve):
        result = engine.process([multipage_toc[1]])

    assert len(endpoint.requests) == 2
    assert [report.status for report in result.reports] == ["failed", "ok"]
    assert result.entries == ()
