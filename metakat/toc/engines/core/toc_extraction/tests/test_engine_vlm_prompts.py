import json
from types import SimpleNamespace

import pytest
from PIL import Image

from metakat.toc.engines.core.toc_core_engine_pipeline import check_toc_pipeline_stages
from metakat.toc.engines.core.toc_extraction.engine_vlm_prompts import (
    TocExtractionEngineVLMPrompts,
    build_hierarchy,
    page_number,
    page_runs,
)
from metakat.toc.engines.core.models import TocPageInput, TocPageNumberKind, TocPageRun
from metakat.common.models import AgentRole, AltoRefs, BoundingBox
from metakat.schemas.base_objects import NameType, TocEntryKind

# Two TOC pages: the first lists two chapters, the second a section of the
# second chapter and an appendix whose title the OCR missed.
_ALTO = """\
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="P1" WIDTH="1000" HEIGHT="1500"><PrintSpace>{blocks}</PrintSpace></Page></Layout>
</alto>
"""


def _line(block, line, *words):
    strings = "".join(
        f'<String ID="{block}{line}W{index}" CONTENT="{text}" HPOS="{x}" VPOS="{100 * line}" WIDTH="{width}" '
        f'HEIGHT="30"/>'
        for index, (text, x, width) in enumerate(words)
    )
    return f'<TextBlock ID="{block}"><TextLine ID="{block}L{line}">{strings}</TextLine></TextBlock>'


_FIRST = _ALTO.format(blocks=_line("A", 1, ("OBSAH", 400, 120))
                      + _line("B", 2, ("I.", 100, 30), ("Úvod", 140, 100), ("5", 800, 20))
                      + _line("C", 3, ("II.", 100, 30), ("Les", 140, 60), ("a", 210, 20), ("voda", 240, 90),
                              ("12—30", 800, 80))
                      + _line("E", 4, ("Wald", 140, 60), ("und", 210, 40), ("Wasser", 260, 90)))
_SECOND = _ALTO.format(blocks=_line("D", 1, ("Jan", 100, 40), ("Novák:", 150, 60), ("Pramen", 220, 120),
                                       ("u", 350, 15), ("cesty", 370, 60), ("Petr", 440, 40), ("Malý", 485, 50),
                                       ("(Masarykova", 540, 120), ("univerzita,", 665, 100),
                                       ("1890—1950)", 700, 90), ("14", 800, 30), ("Dr.", 900, 30)))

_REPLY = {"entries": [
    {"tocPage": 0, "level": 1, "kind": "item", "partNumber": "I", "designation": "I.",
     "titleInfo": [{"title": "Úvod", "subTitle": None, "description": None, "lang": "cze", "translated": False}], "agents": [],
     "etal": None, "pageReference": "5", "pages": ["5"]},
    {"tocPage": 0, "level": 1, "kind": "heading", "partNumber": "II", "designation": "II.",
     "titleInfo": [{"title": "Les a voda", "subTitle": None, "description": "O lesích", "lang": "cze", "translated": False},
                   {"title": "Wald und Wasser", "subTitle": None, "description": None, "lang": "ger", "translated": True}],
     "agents": [], "etal": None, "pageReference": "12—30", "pages": [{"start": "12", "end": "30"}]},
    {"tocPage": 1, "level": 2, "kind": "item", "partNumber": None, "designation": None,
     "titleInfo": [{"title": "Pramen", "subTitle": "u cesty", "description": None, "lang": "cze", "translated": False}],
     "agents": [{"role": "author", "type": "personal", "name": "Jan Novák", "termsOfAddress": [], "dates": None,
                 "description": [], "affiliation": []},
                {"role": "translator", "type": "personal", "name": "Petr Malý", "termsOfAddress": ["Dr."],
                 "dates": "1890—1950", "description": ["Masarykova univerzita"],
                 "affiliation": ["Masarykova univerzita"]}], "etal": "a kol.", "pageReference": "14", "pages": ["14"]},
    {"tocPage": 1, "level": 1, "kind": "item", "partNumber": None, "designation": None,
     "titleInfo": [{"title": "Dodatek", "subTitle": None, "description": None, "lang": "cze", "translated": False}], "agents": [],
     "etal": None, "pageReference": "40", "pages": ["40"]},
]}


class _Endpoint:
    def __init__(self, *replies):
        self.replies = [reply if isinstance(reply, str) else json.dumps(reply) for reply in replies]
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies.pop(0)))])

    def client(self):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))


def _config(**overrides):
    return {"name": "toc_extraction_engine_vlm_prompts",
            "vlm": {"api_url": "https://example.org/v1", "model": "some/model", "api_key": "secret",
                    "max_attempts": 2},
            **overrides}


@pytest.fixture
def toc_pages(tmp_path):
    pages = []
    for position, (key, alto) in enumerate((("0007", _FIRST), ("0008", _SECOND))):
        Image.new("RGB", (1000, 1500), "white").save(tmp_path / f"{key}.jpg")
        (tmp_path / f"{key}.xml").write_text(alto, encoding="utf-8")
        pages.append(TocPageInput(key, 6 + position, tmp_path / f"{key}.jpg", tmp_path / f"{key}.xml"))
    return pages


def test_the_toc_pages_are_read_in_one_request_into_the_hierarchy(toc_pages):
    endpoint = _Endpoint(_REPLY)
    engine = TocExtractionEngineVLMPrompts(_config(), client=endpoint.client())

    toc = engine.process(toc_pages)

    first, second, appendix = toc.entries
    assert (first.toc_page_key, first.title_toc_page.text, first.part_number_toc_page.text) == ("0007", "Úvod", "I")
    assert first.title_toc_page.bbox == BoundingBox(140, 200, 100, 30)
    assert first.title_toc_page.alto == AltoRefs(blocks=("B",), lines=("BL2",), words=("B2W1",))
    # The first language version is the title, its synopsis the description;
    # a range is parsed as one.
    assert second.title_toc_page.text == "Les a voda"
    assert (second.description_toc_page.text, first.description_toc_page) == ("O lesích", None)
    # Both are in the language of their version; a number has none.
    assert (second.title_toc_page.lang, second.description_toc_page.lang) == ("cze", "cze")
    assert first.part_number_toc_page.lang is None
    # The title in another language is a parallel version, in its language, located on its own.
    [version] = second.parallel_titles_toc_page
    assert (version.title.text, version.title.lang, version.title.alto.words) == (
        "Wald und Wasser", "ger", ("E4W0", "E4W1", "E4W2"))
    assert (version.subtitle, version.description, first.parallel_titles_toc_page) == (None, None, ())
    assert second.page_number_toc_page.kind is TocPageNumberKind.RANGE
    assert (second.page_number_toc_page.normalized_start(), second.page_number_toc_page.normalized_end()) == (
        "12", "30")
    # The reference as printed, located, and the model's split of it.
    assert (second.page_reference_toc_page.text, second.page_reference_toc_page.alto.words) == ("12—30", ("C3W4",))
    assert second.page_runs_toc_page == (TocPageRun("12", "30"),)
    # Whether an entry is a heading or an item, with the configured confidence.
    assert [(c.kind_toc_page.text, c.kind_toc_page.confidence) for c in (first, second, second.children[0])] == [
        (TocEntryKind.ITEM, .95), (TocEntryKind.HEADING, .95), (TocEntryKind.ITEM, .95)]
    # A level-2 entry on the next page is a child of the last level-1 entry before it.
    [section] = second.children
    assert (section.toc_page_key, section.title_toc_page.text) == ("0008", "Pramen")
    assert section.page_number_toc_page.alto.words == ("D1W10",)
    # A subtitle and a byline are read apart from the title, each located in the ALTO.
    assert (section.subtitle_toc_page.text, section.subtitle_toc_page.alto.words) == ("u cesty", ("D1W3", "D1W4"))
    author, translator = section.agents_toc_page
    assert (author.role, author.type, author.affiliations) == (AgentRole.AUTHOR, NameType.PERSONAL, ())
    assert (author.name.text, author.name.alto.words) == ("Jan Novák", ("D1W0", "D1W1"))
    # Every role is read, with the agent's affiliations, each located on its own.
    assert (translator.role, translator.name.text) == (AgentRole.TRANSLATOR, "Petr Malý")
    [affiliation], [description] = translator.affiliations, translator.descriptions
    assert (description.text, description.alto.words) == ("Masarykova univerzita", ("D1W7", "D1W8"))
    # The institution is printed in the description's words and takes them.
    assert (affiliation.text, affiliation.alto.words) == ("Masarykova univerzita", ("D1W7", "D1W8"))
    assert (translator.dates.text, translator.dates.alto.words, author.dates) == ("1890—1950", ("D1W9",), None)
    [term] = translator.terms_of_address
    assert (term.text, term.alto.words, author.terms_of_address) == ("Dr.", ("D1W11",), ())
    assert (first.subtitle_toc_page, first.agents_toc_page) == (None, ())
    # The phrase saying there are more agents than named is read with them.
    assert (section.etal_toc_page.text, first.etal_toc_page) == ("a kol.", None)
    # A title the OCR does not hold keeps its page, without a box.
    assert (appendix.title_toc_page.page_key, appendix.title_toc_page.bbox) == ("0008", None)
    assert {evidence.confidence for evidence in (first.title_toc_page, section.title_toc_page)} == {0.95}

    [request] = endpoint.requests
    system, user = request["messages"]
    text = user["content"][0]["text"]
    words = " ".join(text.split())
    # The system prompt is the same for any pages, so it can be cached.
    assert "{{" not in system["content"][0]["text"] and "OCR (optional support)" not in system["content"][0]["text"]
    assert "NEVER TAKE THE LETTER CASE FROM THE OCR" in system["content"][0]["text"]
    assert "The 2 input page images follow" in text
    # Each page's OCR under its image index, its lines and blocks kept.
    assert "OBSAH\n\nI. Úvod 5\n\nII. Les a voda 12—30" in text
    assert "=== Image 0 === OCR (optional support): OBSAH" in words
    assert "=== Image 1 === OCR (optional support): Jan Novák: Pramen u cesty Petr Malý (Masarykova univerzita, 1890—1950) 14" in words
    assert "nnotation" not in text + system["content"][0]["text"] and "DRAFT" not in text
    assert [part["type"] for part in user["content"]].count("image_url") == 2
    assert request["response_format"]["json_schema"]["schema"] == engine.schema


def test_the_main_version_is_the_one_not_flagged_translated_wherever_it_is_printed(toc_pages):
    reply = json.loads(json.dumps(_REPLY))
    reply["entries"][1]["titleInfo"].reverse()
    engine = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(reply).client())

    second = engine.process(toc_pages).entries[1]

    assert (second.title_toc_page.text, second.title_toc_page.lang) == ("Les a voda", "cze")
    assert second.title_translated_toc_page is False
    assert [version.title.text for version in second.parallel_titles_toc_page] == ["Wald und Wasser"]


def test_article_profile_uses_shared_extraction_for_an_untitled_review(toc_pages):
    base = _REPLY["entries"][2]
    reply = {"entries": [{
        **base,
        "level": 1,
        "titleInfo": [],
        "agents": [{"name": "Jan Novák", "type": "personal", "role": "reviewer"}],
        "authorCipher": None,
        "reviewedWorks": [{
            "citation": None, "agents": [], "etal": None,
            "titleInfo": [{"title": "Pramen", "subTitle": "u cesty", "lang": "cze", "translated": False}],
        }],
    }]}
    endpoint = _Endpoint(reply)
    engine = TocExtractionEngineVLMPrompts(_config(prompt_profile="article"), client=endpoint.client())

    [entry] = engine.process(toc_pages).entries

    assert entry.title_toc_page is None
    [work] = entry.reviewed_works_toc_page
    assert (work.title.text, work.subtitle.text) == ("Pramen", "u cesty")
    [reviewer] = entry.agents_toc_page
    assert (reviewer.role, reviewer.name.text) == (AgentRole.REVIEWER, "Jan Novák")
    [request] = endpoint.requests
    assert "journal issue" in request["messages"][0]["content"][0]["text"]
    schema = request["response_format"]["json_schema"]["schema"]
    assert "reviewedWorks" in schema["properties"]["entries"]["items"]["properties"]


def test_an_author_named_inside_the_title_takes_the_title_words(tmp_path):
    Image.new("RGB", (1000, 1500), "white").save(tmp_path / "0007.jpg")
    (tmp_path / "0007.xml").write_text(_ALTO.format(blocks=_line("A", 1, ("Erbenova", 100, 120),
                                                                 ("Kytice", 230, 90), ("7", 800, 20))),
                                       encoding="utf-8")
    reply = {"entries": [
        {"tocPage": 0, "level": 1, "kind": "item", "partNumber": None, "designation": None,
         "titleInfo": [{"title": "Erbenova Kytice", "subTitle": None, "description": None, "lang": "cze",
                        "translated": False}],
         "agents": [{"role": "author", "type": "personal", "name": "Erbenova", "termsOfAddress": [], "dates": None,
                     "description": [], "affiliation": []}],
         "etal": None, "pageReference": "7", "pages": ["7"]},
    ]}
    engine = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(reply).client())

    [entry] = engine.process([TocPageInput("0007", 6, tmp_path / "0007.jpg", tmp_path / "0007.xml")]).entries

    # The title stays whole, and the author takes its own words from it.
    assert (entry.title_toc_page.text, entry.title_toc_page.alto.words) == ("Erbenova Kytice", ("A1W0", "A1W1"))
    [author] = entry.agents_toc_page
    assert (author.name.text, author.name.alto.words) == ("Erbenova", ("A1W0",))


def test_a_person_in_two_roles_is_located_for_each_with_their_terms_and_dates(tmp_path):
    Image.new("RGB", (1000, 1500), "white").save(tmp_path / "0007.jpg")
    (tmp_path / "0007.xml").write_text(_ALTO.format(blocks=_line(
        "A", 1, ("Dr.", 100, 30), ("Jan", 140, 40), ("Novák", 190, 60), ("(1850—1910):", 260, 120),
        ("Pramen", 390, 90), ("7", 800, 20))), encoding="utf-8")
    person = {"type": "personal", "name": "Jan Novák", "termsOfAddress": ["Dr."], "dates": "1850—1910",
              "description": [], "affiliation": []}
    reply = {"entries": [
        {"tocPage": 0, "level": 1, "kind": "item", "partNumber": None, "designation": None,
         "titleInfo": [{"title": "Pramen", "subTitle": None, "description": None, "lang": "cze", "translated": False}],
         "agents": [{"role": "author", **person}, {"role": "illustrator", **person}],
         "etal": None, "pageReference": "7", "pages": ["7"]},
    ]}
    engine = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(reply).client())

    [entry] = engine.process([TocPageInput("0007", 6, tmp_path / "0007.jpg", tmp_path / "0007.xml")]).entries

    for agent in entry.agents_toc_page:
        assert agent.name.alto.words == ("A1W1", "A1W2")
        assert [term.alto.words for term in agent.terms_of_address] == [("A1W0",)]
        assert agent.dates.alto.words == ("A1W3",)


def test_a_page_without_ocr_text_is_read_from_its_image(toc_pages, tmp_path):
    (tmp_path / "0008.xml").write_text(_ALTO.format(blocks=""), encoding="utf-8")
    endpoint = _Endpoint({"entries": []})

    assert TocExtractionEngineVLMPrompts(_config(), client=endpoint.client()).process(toc_pages).entries == ()
    text = endpoint.requests[0]["messages"][1]["content"][0]["text"]
    assert "=== Image 1 === OCR: not provided. Read the image directly." in " ".join(text.split())


def test_no_valid_reply_gives_no_toc(toc_pages):
    engine = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint("nope", '{"entries": 1}').client())

    assert engine.process(toc_pages).entries == ()


def test_the_call_is_reported_with_its_pages_whether_it_succeeds_or_not(toc_pages):
    read = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(_REPLY).client()).process(toc_pages)
    failed = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint("nope", "nope").client()).process(toc_pages)

    [report] = read.reports
    assert (report.status, report.page_keys, report.core_engine) == (
        "ok", ("0007", "0008"), "toc_extraction_engine_vlm_prompts")
    assert [ref.role for ref in report.prompts] == ["developer", "developer", "user", "schema"]
    assert report.prompts[1].path.endswith("common/vlm/prompts/ocr_rules.txt")
    [report] = failed.reports
    assert (report.status, len(report.attempts)) == ("failed", 2)


def test_an_entry_printed_with_only_its_designation_is_not_titled_by_it(tmp_path):
    Image.new("RGB", (1000, 1500), "white").save(tmp_path / "0009.jpg")
    (tmp_path / "0009.xml").write_text(
        _ALTO.format(blocks=_line("A", 1, ("Kapitola", 100, 150), ("3", 260, 20), ("40", 800, 30))), encoding="utf-8")
    page = TocPageInput("0009", 8, tmp_path / "0009.jpg", tmp_path / "0009.xml")
    reply = {"entries": [{"tocPage": 0, "level": 1, "kind": "item", "partNumber": "3", "designation": "Kapitola 3",
                          "titleInfo": [], "agents": [], "etal": None, "pageReference": "40", "pages": ["40"]}]}

    [chapter] = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(reply).client()).process([page]).entries

    # The normalization makes its title from the designation.
    assert chapter.title_toc_page is None
    assert (chapter.designation_toc_page.text, chapter.part_number_toc_page.text) == ("Kapitola 3", "3")
    assert chapter.designation_toc_page.alto.words == ("A1W0", "A1W1")
    # The number is printed in the designation's words and takes them from it.
    assert chapter.part_number_toc_page.alto.words == ("A1W1",)
    assert chapter.part_number_toc_page.bbox == BoundingBox(260, 100, 20, 30)


def test_no_toc_pages_need_no_request():
    assert TocExtractionEngineVLMPrompts(_config(), client=object()).process(()).entries == ()


@pytest.mark.parametrize("overrides, message", [
    ({"confidence": 2}, "confidence"),
    ({"schema_path": "x"}, "unsupported settings: schema_path"),
    ({"vlm": {"vllm_server": {"model_dir": "m"}, "api_url": "u"}}, "must not set api_url"),
])
def test_invalid_configuration_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        TocExtractionEngineVLMPrompts(_config(**overrides), client=object())


def test_the_stage_is_registered():
    check_toc_pipeline_stages({
        "destination": {"name": "toc_destination_engine_yolo_alto"},
        "extraction": {"name": "toc_extraction_engine_vlm_prompts"},
        "alignment": {"name": "toc_alignment_engine_fuzzy"},
    })


def _ocr_page(tmp_path, blocks):
    from text_geometry_aligner import ALTOReader

    path = tmp_path / "alignment.xml"
    path.write_text(_ALTO.format(blocks=blocks))
    return ALTOReader().read(path)


def test_repeated_titles_keep_their_own_page_references(tmp_path):
    page = _ocr_page(tmp_path,
        _line("A", 1, ("Repeat", 100, 150), ("5", 800, 20))
        + _line("B", 2, ("Repeat", 100, 150), ("9", 800, 20)))
    entries = [{"tocPage": 0, "titleInfo": [{"title": "Repeat"}], "pageReference": number}
               for number in ("5", "9")]
    located = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries, [page])

    for index, block in enumerate(("A", "B")):
        assert located[index, "title"][1].words[0].alto_line_id == f"{block}L{index + 1}"
        assert located[index, "pageReference"][1].words[0].alto_line_id == f"{block}L{index + 1}"


def test_a_description_printed_once_for_several_agents_is_located_for_each_only_within_its_entry(tmp_path):
    page = _ocr_page(tmp_path,
        _line("A", 1, ("Les", 100, 80), ("Jan", 300, 60), ("Petr", 400, 60), ("professori", 500, 150))
        + _line("B", 2, ("Pole", 100, 80)))
    agents = [{"role": "author", "name": name, "description": ["professori"]} for name in ("Jan", "Petr")]
    entries = [{"tocPage": 0, "titleInfo": [{"title": "Les"}], "agents": agents},
               # "Týž" expanded: the name is not printed with this entry.
               {"tocPage": 0, "titleInfo": [{"title": "Pole"}], "agents": [{"role": "author", "name": "Jan"}]}]

    located = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries, [page])

    assert [located[0, "agents", item, "descriptions", 0][1].words[0].text for item in (0, 1)] == ["professori"] * 2
    assert located[0, "agents", 0, "name"][1].words[0].text == "Jan"
    assert (1, "agents", 0, "name") not in located


def test_interleaved_two_columns_align_in_entry_order_without_changing_ocr(tmp_path):
    # OCR interleaves left/right rows; the TOC lists the complete left column first.
    blocks = "".join(_line(f"{column}{row}", row + 1, (f"{prefix}{row}", x, 180))
                     for row in range(6)
                     for column, prefix, x in (("L", "Applesubject", 50), ("R", "Zebrathing", 600)))
    page = _ocr_page(tmp_path, blocks)
    originals = tuple(page.words)
    entries = [{"tocPage": 0, "titleInfo": [{"title": f"{prefix}{row}"}]}
               for prefix in ("Applesubject", "Zebrathing") for row in range(6)]

    located = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries, [page])

    assert len(located) == 12
    for index, entry in enumerate(entries):
        region = located[index, "title"][1]
        assert region.words[0].text == entry["titleInfo"][0]["title"]
        assert region.words[0].bbox.x == (50 if index < 6 else 600)
        assert region.words[0].alto_line_id == f'{"L" if index < 6 else "R"}{index % 6}L{index % 6 + 1}'
    assert tuple(page.words) == originals


def test_parallel_title_versions_disable_column_reordering_for_only_that_toc(monkeypatch):
    from metakat.toc.engines.core.toc_extraction import engine_vlm_prompts as engine_vlm

    factory = engine_vlm._text_aligner
    decisions = []

    def record(**kwargs):
        decisions.append(kwargs["reorder_columns"])
        return factory(**kwargs)

    monkeypatch.setattr(engine_vlm, "_text_aligner", record)
    engine = TocExtractionEngineVLMPrompts(_config(), client=object())
    engine._locate([{"titleInfo": [{"title": "Les"}, {"title": "Wald"}]}], [])
    engine._locate([{"titleInfo": [{"title": "Les"}, {"title": None}]}], [])
    assert decisions == [False, True]


def test_unmatched_entry_can_continue_onto_next_page(toc_pages):
    from text_geometry_aligner import ALTOReader

    pages = [ALTOReader().read(page.alto_path) for page in toc_pages]
    entries = [{"tocPage": 0, "titleInfo": [{"title": "Pramen"}], "pageReference": "14"}]
    located = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries, pages)
    assert located[0, "title"][0] == located[0, "pageReference"][0] == 1


def test_a_toc_over_several_pages_is_aligned_as_one_text(tmp_path):
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    first = _ocr_page(tmp_path / "1", _line("A", 1, ("Úvod", 100, 80), ("3", 800, 20))
                      + _line("B", 2, ("Dějiny", 100, 120), ("české", 230, 100)))
    second = _ocr_page(tmp_path / "2", _line("A", 1, ("země", 100, 80), ("15", 800, 20)))
    entries = [{"tocPage": 0, "titleInfo": [{"title": "Úvod"}], "pageReference": "3"},
               {"tocPage": 0, "titleInfo": [{"title": "Dějiny české země"}], "pageReference": "15"},
               # A tocPage the model got wrong does not hide the entry.
               {"tocPage": 1, "titleInfo": [{"title": "Úvod"}], "pageReference": "3"}]

    located = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries[:2], [first, second])

    # The title runs over the page break: it keeps its words on the page it starts on.
    page_index, title = located[1, "title"]
    assert (page_index, [word.text for word in title.words]) == (0, ["Dějiny", "české"])
    assert located[1, "pageReference"][0] == 1
    late = TocExtractionEngineVLMPrompts(_config(), client=object())._locate(entries[2:], [first, second])
    assert late[0, "title"][0] == 0


@pytest.mark.parametrize("printed, pages, kind, numbers", [
    ("35", ["35"], TocPageNumberKind.SINGLE, [35]),
    ("3—98", [{"start": "3", "end": "98"}], TocPageNumberKind.RANGE, [3, 98]),
    ("XII", ["XII"], TocPageNumberKind.SINGLE, [12]),
    ("125., 138., 286", ["125", "138", "286"], TocPageNumberKind.LIST, [125, 138, 286]),
    ("58, 69, 81—83", ["58", "69", {"start": "81", "end": "83"}], TocPageNumberKind.LIST, [58, 69, 81]),
    ("98—3", [{"start": "98", "end": "3"}], TocPageNumberKind.SINGLE, [98]),
    ("12a", ["12a"], None, []),
    ("mapa za titulem", [], None, []),
])
def test_the_page_reference_is_parsed_from_the_models_split_and_kept_as_printed(printed, pages, kind, numbers):
    reference = SimpleNamespace(text=printed, confidence=.9, bbox=None, page_key="p", alto=AltoRefs(), lang=None)

    number = page_number(reference, page_runs(pages))

    assert number.text == printed
    assert (number.kind, [item[1] for item in number.normalized_items]) == (kind, numbers)


def test_the_models_split_keeps_its_printed_tokens():
    assert page_runs(["125", {"start": "81", "end": "83"}, " ", {"start": "", "end": "9"}]) == (
        TocPageRun("125"), TocPageRun("81", "83"))


def test_a_kind_the_schema_does_not_know_is_not_read():
    [entry] = build_hierarchy([{"kind": "chapter"}], lambda *args, **kwargs: None, ["p"])

    assert entry.kind_toc_page is None


def test_located_boxes_are_in_pixels_of_an_image_of_another_size(tmp_path):
    # The ALTO describes the pages at 1000x1500, the images are half that size.
    pages = []
    for position, (key, alto) in enumerate((("0007", _FIRST), ("0008", _SECOND))):
        Image.new("RGB", (500, 750), "white").save(tmp_path / f"{key}.jpg")
        (tmp_path / f"{key}.xml").write_text(alto, encoding="utf-8")
        pages.append(TocPageInput(key, 6 + position, tmp_path / f"{key}.jpg", tmp_path / f"{key}.xml"))
    engine = TocExtractionEngineVLMPrompts(_config(), client=_Endpoint(_REPLY).client())

    first = engine.process(pages).entries[0]

    assert first.title_toc_page.bbox == BoundingBox(70, 100, 50, 15)


def test_entries_to_toc_base_propagates_per_field_logprob_confidences(tmp_path):
    from metakat.toc.engines.core.toc_extraction.engine_vlm_prompts import (
        entries_to_toc_base,
        slice_entry_confidences,
    )

    page = _ocr_page(tmp_path, _line("A", 1, ("Úvod", 100, 80), ("Jan", 220, 60), ("17", 800, 30)))
    raw_entries = [
        "skip-non-mapping",
        {
            "tocPage": 0,
            "level": 1,
            "kind": "item",
            "titleInfo": [
                {"title": "Translated", "translated": True, "lang": "eng"},
                {"title": "Úvod", "lang": "cze"},
            ],
            "agents": [
                {"role": "unknown_role", "name": "Ignored"},
                {"role": "author", "name": "Jan"},
            ],
            "pageReference": "17",
            "pages": ["17"],
        },
    ]
    confidences = {
        ("entries", 1, "titleInfo", 0, "title"): 0.61,
        ("entries", 1, "titleInfo", 1, "title"): 0.82,
        ("entries", 1, "agents", 1, "name"): 0.73,
        ("entries", 1, "pageReference"): 0.91,
        ("entries", 1, "kind"): 0.88,
    }
    entries = [e for e in raw_entries if isinstance(e, dict)]
    toc = entries_to_toc_base(
        entries,
        [page],
        ["0001"],
        0.95,
        entry_confidences=slice_entry_confidences(raw_entries, confidences),
    )
    [entry] = toc.entries
    assert entry.title_toc_page.text == "Úvod"
    assert entry.title_toc_page.confidence == pytest.approx(0.82)
    assert entry.parallel_titles_toc_page[0].title.confidence == pytest.approx(0.61)
    assert entry.agents_toc_page[0].name.confidence == pytest.approx(0.73)
    assert entry.page_reference_toc_page.confidence == pytest.approx(0.91)
    assert entry.page_number_toc_page.confidence == pytest.approx(0.91)
    assert entry.kind_toc_page.confidence == pytest.approx(0.88)

