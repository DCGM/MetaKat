from types import SimpleNamespace
from uuid import uuid4

import pytest

from metakat.toc.engines.bind.toc_bind_engine_article import TocBindEngineArticle
from metakat.toc.engines.core.toc_page_analysis.engine_vlm_article_opening import TocPageAnalysisEngineVLMArticleOpening
from metakat.toc.engines.core.article_metadata import ArticleTitleEvidence
from metakat.toc.engines.core.toc_core_engine_pipeline import TocPipelineCoreEngine
from metakat.toc.engines.core.toc_alignment.engine_fuzzy import TocAlignmentEngineFuzzy
from metakat.toc.engines.core.toc_page_analysis.models import DestinationPageEvidence
from metakat.toc.engines.core.toc_extraction.engine_vlm_prompts import _entry_texts, build_hierarchy
from metakat.toc.engines.core.models import TocEntryBase, TocEntryResult, TocBase, TocResult
from metakat.common.models import DetectionEvidence
from metakat.schemas.base_objects import MetakatArticle, MetakatIO, MetakatPage, Value


def test_article_aligns_title_without_box_and_excludes_toc_from_destinations(tmp_path):
    files = []
    for stem in ("toc", "opening", "body"):
        for suffix in (".jpg", ".xml"):
            (tmp_path / (stem + suffix)).touch()
        files.append(stem)
    title = DetectionEvidence("Independent article", 0.9, None, "toc")
    proposal = DestinationPageEvidence(ArticleTitleEvidence(title.text, 0.9, None, "opening"))
    seen = []

    def destinations(pages):
        seen.extend(page.page_key for page in pages)
        return (proposal,), ()

    page_analysis = TocPageAnalysisEngineVLMArticleOpening({
        "name": "toc_page_analysis_engine_vlm_article_opening", "local": {"model_dir": "model"},
    })
    page_analysis.propose = destinations
    engine = TocPipelineCoreEngine(
        {"name": "toc_core_engine_pipeline"},
        toc_page_analysis_engine=page_analysis,
        toc_extraction_engine=SimpleNamespace(process=lambda _: TocBase((TocEntryBase("toc", title),))),
        toc_alignment_engine=TocAlignmentEngineFuzzy({"name": "toc_alignment_engine_fuzzy"}),
    )
    result = engine.process([str(tmp_path / (stem + ".jpg")) for stem in files],
                            [str(tmp_path / (stem + ".xml")) for stem in files],
                            page_types=[("tableOfContents", 0.9), None, None])
    assert seen == ["opening", "body"]
    assert result.chapters[0].page_start_key == "opening"
    assert result.chapters[0].title is proposal.title


def test_article_binding_keeps_destination_metadata_and_page_provenance():
    issue, batch = uuid4(), uuid4()
    pages = {key: MetakatPage(id=uuid4(), batch_id=batch, batch_index=i, pageIndex=i, parent_id=issue)
             for i, key in enumerate(("toc", "opening"))}
    title = ArticleTitleEvidence("Nový text", 0.9, None, "opening", lang="cze", item={
        "titleInfo": [{"title": "Nový text", "subTitle": "Část", "lang": "cze"},
                      {"title": "New text", "lang": "eng"}],
        "agents": [{"name": "Alena Nová", "role": "author", "affiliation": ["Brno"]}],
        "genre": "review",
        "abstracts": [{"text": "A short summary.", "lang": "eng"}],
    })
    result = TocResult((TocEntryResult("toc", DetectionEvidence("Nový text", 0.9, None, "toc"),
                                      title=title, page_start_key="opening"),))
    binder = object.__new__(TocBindEngineArticle)
    articles, boxes, mapping, _ = binder.extract_metakat_elements_from_pipeline(result, pages, container_id=issue)
    article, = articles
    assert isinstance(article, MetakatArticle)
    assert article.parent_id == issue
    assert [value.text for value in article.title] == ["Nový text", "New text"]
    assert article.title[1].translated
    assert article.author[0].text == "Alena Nová"
    assert article.articleGenre.text == "review"
    assert article.abstract[0].text == "A short summary."
    assert article.abstract[0].lang == "eng"
    assert mapping[article.abstract[0].id] == pages["opening"].id
    assert mapping[article.author[0].id] == pages["opening"].id
    assert mapping[article.titleTocPage[0].id] == pages["toc"].id
    assert not boxes


@pytest.mark.parametrize("with_opening", [True, False])
def test_untitled_review_survives_alignment_and_binding(tmp_path, with_opening):
    for stem in ("toc", "opening"):
        (tmp_path / f"{stem}.jpg").touch()
        (tmp_path / f"{stem}.xml").write_text(
            '<alto><Layout><Page WIDTH="100" HEIGHT="100"><PrintSpace>'
            '<TextBlock ID="B"><TextLine ID="L">'
            '<String ID="S" CONTENT="Book" HPOS="10" VPOS="10" WIDTH="30" HEIGHT="10"/>'
            '</TextLine></TextBlock></PrintSpace></Page></Layout></alto>'
        )
    review = {
        "kind": "item", "titleInfo": [], "genre": "review",
        "reviewedWorks": [{"titleInfo": [{"title": "Book", "subTitle": "A substantially longer subtitle"}]}],
        "agents": [{"name": "Reviewer Name", "role": "author"}],
    }

    def evidence(index, field, text, *args, **kwargs):
        return DetectionEvidence(text, 0.9, None, "toc") if text else None

    full_title = "Book: A substantially longer subtitle"
    assert _entry_texts(review)["reviewedWorkTitle"] == full_title
    toc = TocBase(build_hierarchy([review], evidence, ["toc"]))

    def destinations(pages):
        proposals = TocPageAnalysisEngineVLMArticleOpening._proposals(pages[0], [{**review, "titleInfo": None}])
        assert proposals[0].alignment_text() == full_title
        return (proposals if with_opening else ()), ()

    page_analysis = TocPageAnalysisEngineVLMArticleOpening({
        "name": "toc_page_analysis_engine_vlm_article_opening", "local": {"model_dir": "model"},
    })
    page_analysis.propose = destinations
    engine = TocPipelineCoreEngine(
        {"name": "toc_core_engine_pipeline"},
        toc_page_analysis_engine=page_analysis,
        toc_extraction_engine=SimpleNamespace(process=lambda _: toc),
        toc_alignment_engine=TocAlignmentEngineFuzzy({"name": "toc_alignment_engine_fuzzy"}),
    )
    result = engine.process([str(tmp_path / f"{stem}.jpg") for stem in ("toc", "opening")],
                            [str(tmp_path / f"{stem}.xml") for stem in ("toc", "opening")],
                            page_types=[("tableOfContents", 0.9), None])
    resolved, = result.chapters
    assert resolved.page_start_key == ("opening" if with_opening else None)
    issue, batch = uuid4(), uuid4()
    pages = {key: MetakatPage(id=uuid4(), batch_id=batch, batch_index=i, pageIndex=i, parent_id=issue)
             for i, key in enumerate(("toc", "opening"))}
    binder = object.__new__(TocBindEngineArticle)
    articles, _, mapping, _ = binder.extract_metakat_elements_from_pipeline(result, pages, container_id=issue)
    article, = articles
    assert article.title is None
    assert article.titleTocPage is None
    assert article.articleGenre.text == "review"
    assert article.authorTocPage[0].text == "Reviewer Name"
    work, = article.reviewedWorkTitle
    assert work.text == ("Book" if with_opening else full_title)
    assert mapping[work.id] == pages["opening" if with_opening else "toc"].id


def test_article_alignment_accepts_recovered_printed_number_without_geometry():
    batch_id = uuid4()
    pages = MetakatIO(batch_id=batch_id)
    page = MetakatPage(
        id=uuid4(), batch_id=batch_id, batch_index=2,
        pageNumber=Value(id=uuid4(), text="57", confidence=0.9),
    )
    number = TocBindEngineArticle._physical_page_number_from_metakat(page, "0058", pages)
    assert number.value == 57
    assert number.page_key == "0058"
    assert number.bbox is None
