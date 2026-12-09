"""Bind aligned journal entries as articles under periodical issues."""
from contextlib import nullcontext
from pathlib import Path

from metakat.article.models import ArticleTitleEvidence, objects, strings
from metakat.chapter.engines.bind.chapter_bind_engine_base import ChapterBindEngineBase
from metakat.common.models import AgentRole, DetectionEvidence
from metakat.schemas.base_objects import (
    AgentValue, ArticleGenre, ClassifiedValue, DocumentType, GroupType, MetakatArticle, MetakatGroup, NameType, TitleValue,
)


class ArticleBindEngine(ChapterBindEngineBase):
    part_class = MetakatArticle
    part_type = DocumentType.ARTICLE.value
    # The periodical numbering stage also supplies numbers recovered from a run.
    use_page_numbers_without_geometry = True

    def process(self, batch_dir, metakat_io, proarc_io=None):
        extraction = self.core_engine.chapter_extraction_engine
        guard = getattr(extraction, "guard_for_run", None)
        with (guard(Path(batch_dir)) if guard is not None else nullcontext()):
            return super().process(batch_dir, metakat_io, proarc_io)

    @staticmethod
    def _document_groups(metakat_io):
        return [group for group in ChapterBindEngineBase._document_groups(metakat_io)
                if group.container.type == "issue"]

    def _destination_title(self, resolved):
        title = resolved.title
        if isinstance(title, ArticleTitleEvidence) and title.title_index is None:
            return None
        return title

    def _destination_fields(self, resolved, new_value):
        fields, groups = self._opening_fields(resolved, new_value)
        fallback = resolved.alignment_fallback_toc_page
        if fallback is not None:
            if "reviewedWorkTitle" not in fields:
                fields["reviewedWorkTitle"] = [new_value(fallback, fallback.text)]
            fields.setdefault("articleGenre", ClassifiedValue(text=ArticleGenre.REVIEW, confidence=fallback.confidence))
        return fields, groups

    def _opening_fields(self, resolved, new_value):
        title = resolved.title
        if not isinstance(title, ArticleTitleEvidence):
            return {}, []

        fields = {}
        groups = []

        def add(field, text, lang=None, value_type=None, **attributes):
            if isinstance(text, bool) or not isinstance(text, (str, int)) or not str(text).strip():
                return None
            evidence = DetectionEvidence(str(text).strip(), title.confidence, None, title.page_key,
                                         lang=lang if isinstance(lang, str) else None)
            args = (value_type,) if value_type is not None else ()
            value = new_value(evidence, evidence.text, *args, **attributes)
            fields.setdefault(field, []).append(value)
            return value.id

        def group(kind, members):
            ids = [member for member in members if member is not None]
            if len(ids) > 1:
                groups.append(MetakatGroup(type=kind, members=ids))

        item = title.item
        title_infos = objects(item.get("titleInfo")) if title.title_index is not None else []
        for index, info in enumerate(title_infos):
            lang = info.get("lang")
            translated = index != title.title_index
            members = [add("title", info.get("title"), lang, TitleValue, translated=True)] if translated else []
            if translated or info.get("title"):
                members.append(add("subTitle", info.get("subTitle"), lang, TitleValue, translated=translated))
            members.append(add("partNumber", info.get("partNumber"), lang))
            if translated:
                group(GroupType.TITLE_INFO, members)

        for agent in objects(item.get("agents")):
            role = agent.get("role")
            role = role if isinstance(role, str) and role in AgentRole._value2member_map_ else AgentRole.OTHER.value
            kind = agent.get("type")
            kind = NameType(kind) if isinstance(kind, str) and kind in NameType._value2member_map_ else None
            members = [add(role, agent.get("name"), value_type=AgentValue, type=kind)]
            for key, field in (("affiliation", "affiliation"), ("termsOfAddress", "termsOfAddress"), ("email", "email")):
                for value in strings(agent.get(key)):
                    members.append(add(field, value))
            group(GroupType.AGENT, members)

        add("dateIssued", item.get("dateIssued"))
        genre = item.get("genre")
        if isinstance(genre, str) and genre in ArticleGenre._value2member_map_:
            fields["articleGenre"] = ClassifiedValue(text=ArticleGenre(genre), confidence=title.confidence)
        languages = strings(item.get("language"))
        if languages:
            fields["language"] = [ClassifiedValue(text=lang, confidence=title.confidence) for lang in languages]
        for abstract in objects(item.get("abstracts")):
            add("abstract", abstract.get("text"), abstract.get("lang"))
        for keywords in objects(item.get("keywords")):
            for word in strings(keywords.get("values")):
                add("keywords", word, keywords.get("lang"))
        for work in objects(item.get("reviewedWorks")):
            for info in objects(work.get("titleInfo")):
                add("reviewedWorkTitle", info.get("title"), info.get("lang"))
            for person in objects(work.get("agents")):
                if person.get("role") == "author":
                    add("reviewedWorkAuthor", person.get("name"))
            publication = work.get("publication")
            if isinstance(publication, dict):
                imprint = ", ".join(str(publication[key]) for key in ("placeTerm", "publisher", "dateIssued")
                                    if publication.get(key))
                add("reviewedWorkImprint", imprint)
        return fields, groups
