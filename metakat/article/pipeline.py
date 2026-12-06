"""Article proposals and TOC alignment for one periodical issue."""
from dataclasses import replace

from metakat.chapter.engines.core.chapter_core_engine_pipeline import ChapterPipelineCoreEngine


class ArticlePipelineCoreEngine(ChapterPipelineCoreEngine):
    """Reuse TOC extraction and alignment with article-opening evidence."""

    def _destination_analysis(self, analysis, pages, reference_toc):
        toc_keys = {page.page_key for page in analysis.toc_pages}
        candidates = tuple(page for page in pages if page.page_key not in toc_keys)
        proposals, reports = (
            self.chapter_page_analysis_engine.propose(candidates)
            if reference_toc.chapters else ((), ())
        )
        return replace(analysis, destination_chapters=proposals, reports=reports)
