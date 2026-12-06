from types import SimpleNamespace
from uuid import uuid4

import pytest

from metakat.article.bind import ArticleBindEngine
from metakat.article.models import ArticleTitleEvidence
from metakat.article.pipeline import ArticlePipelineCoreEngine
from metakat.article.toc_luna import GuardedLunaClient
from metakat.chapter.engines.core.chapter_alignment.engine_fuzzy import ChapterAlignmentEngineFuzzy
from metakat.chapter.engines.core.chapter_page_analysis.models import ChapterPageAnalysisResult, DestinationChapterEvidence
from metakat.chapter.engines.core.models import ChapterBase, ChapterResult, TocBase, TocResult
from metakat.common.models import DetectionEvidence
from metakat.common.vlm.client import VLMConfig, VLMPrompt, VLMResponseError
from metakat.schemas.base_objects import MetakatArticle, MetakatIO, MetakatPage, Value


def test_article_aligns_title_without_box_and_excludes_toc_from_destinations(tmp_path):
    files = []
    for stem in ("toc", "opening", "body"):
        for suffix in (".jpg", ".xml"):
            (tmp_path / (stem + suffix)).touch()
        files.append(stem)
    title = DetectionEvidence("Independent article", 0.9, None, "toc")
    proposal = DestinationChapterEvidence(ArticleTitleEvidence(title.text, 0.9, None, "opening"))
    seen = []

    def destinations(pages):
        seen.extend(page.page_key for page in pages)
        return (proposal,), ()

    engine = ArticlePipelineCoreEngine(
        {"name": "article_core_engine_pipeline"},
        chapter_page_analysis_engine=SimpleNamespace(
            process=lambda pages: ChapterPageAnalysisResult(pages[:1], ()),
            propose=destinations,
        ),
        chapter_extraction_engine=SimpleNamespace(process=lambda _: TocBase((ChapterBase("toc", title),))),
        chapter_alignment_engine=ChapterAlignmentEngineFuzzy({"name": "chapter_alignment_engine_fuzzy"}),
    )
    result = engine.process([str(tmp_path / (stem + ".jpg")) for stem in files],
                            [str(tmp_path / (stem + ".xml")) for stem in files])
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
    })
    result = TocResult((ChapterResult("toc", DetectionEvidence("Nový text", 0.9, None, "toc"),
                                      title=title, page_start_key="opening"),))
    binder = object.__new__(ArticleBindEngine)
    articles, boxes, mapping, _ = binder.extract_metakat_elements_from_pipeline(result, pages, container_id=issue)
    article, = articles
    assert isinstance(article, MetakatArticle)
    assert article.parent_id == issue
    assert [value.text for value in article.title] == ["Nový text", "New text"]
    assert article.title[1].translated
    assert article.author[0].text == "Alena Nová"
    assert article.articleGenre.text == "review"
    assert mapping[article.author[0].id] == pages["opening"].id
    assert mapping[article.titleTocPage[0].id] == pages["toc"].id
    assert not boxes


def test_article_alignment_accepts_recovered_printed_number_without_geometry():
    batch_id = uuid4()
    pages = MetakatIO(batch_id=batch_id)
    page = MetakatPage(
        id=uuid4(), batch_id=batch_id, batch_index=2,
        pageNumber=Value(id=uuid4(), text="57", confidence=0.9),
    )
    number = ArticleBindEngine._physical_page_number_from_metakat(page, "0058", pages)
    assert number.value == 57
    assert number.page_key == "0058"
    assert number.bbox is None


@pytest.mark.parametrize(("finish", "attempts"), [("length", 1), ("stop", 2)])
def test_paid_failure_limit_persists_across_clients(tmp_path, finish, attempts):
    sent = []

    def create(**request):
        sent.append(request)
        message = SimpleNamespace(content="incomplete JSON", refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)])

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    config = VLMConfig(api_url="https://openrouter.ai/api/v1", model="luna", api_key="fixture", max_attempts=1)
    file = tmp_path / "guard.json"
    for _ in range(attempts):
        with pytest.raises(VLMResponseError):
            GuardedLunaClient(config, sdk, file).request([VLMPrompt("user", "OCR")])
    with pytest.raises(RuntimeError, match="blocked"):
        GuardedLunaClient(config, sdk, file).request([VLMPrompt("user", "OCR")])
    assert len(sent) == attempts
