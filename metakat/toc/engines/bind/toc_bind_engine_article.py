"""Bind aligned periodical entries as articles under periodical issues."""
from metakat.common.models import AgentRole
from metakat.schemas.base_objects import (
    AgentValue, DocumentType, GroupType, MetakatArticle, MetakatGroup, TitleValue,
)
from metakat.toc.engines.bind.toc_bind_engine_base import TocBindEngineBase


class TocBindEngineArticle(TocBindEngineBase):
    part_class = MetakatArticle
    part_type = DocumentType.ARTICLE.value
    # The periodical numbering stage also supplies numbers recovered from a run.
    use_page_numbers_without_geometry = True

    @staticmethod
    def _document_groups(metakat_io):
        return [group for group in TocBindEngineBase._document_groups(metakat_io)
                if group.container.type == "issue"]

    def _destination_fields(self, resolved, new_value):
        destination = resolved.destination
        if destination is None:
            return {}, []

        fields = {}
        groups = []

        def add(field, evidence, value_type=None, **attributes):
            if evidence is None:
                return None
            args = (value_type,) if value_type is not None else ()
            value = new_value(evidence, evidence.text, *args, **attributes)
            fields.setdefault(field, []).append(value)
            return value.id

        def group(kind, members):
            ids = [member for member in members if member is not None]
            if len(ids) > 1:
                groups.append(MetakatGroup(type=kind, members=ids))

        if destination.title is not None:
            add("subTitle", destination.subtitle, TitleValue, translated=False)
        add("partNumber", destination.part_number)

        for version in destination.parallel_titles:
            members = [
                add("title", version.title, TitleValue, translated=True),
                add("subTitle", version.subtitle, TitleValue, translated=True),
                add("partNumber", version.part_number),
            ]
            group(GroupType.TITLE_INFO, members)

        for agent in destination.agents:
            members = [add(agent.role.value, agent.name, AgentValue, type=agent.type)]
            for value in agent.affiliations:
                members.append(add("affiliation", value))
            for value in agent.terms_of_address:
                members.append(add("termsOfAddress", value))
            for value in agent.emails:
                members.append(add("email", value))
            group(GroupType.AGENT, members)

        add("authorCipher", destination.author_cipher)
        add("dateIssued", destination.date_issued)

        if destination.article_genre is not None:
            fields["articleGenre"] = destination.article_genre
        if destination.language:
            fields["language"] = list(destination.language)
        for abstract in destination.abstracts:
            add("abstract", abstract)
        for keyword in destination.keywords:
            add("keywords", keyword)

        for work in destination.reviewed_works:
            members = []
            if work.title is not None:
                title_text = work.title.text
                if work.subtitle is not None:
                    title_text = f"{title_text}: {work.subtitle.text}"
                value = new_value(work.title, title_text)
                fields.setdefault("reviewedWorkTitle", []).append(value)
                members.append(value.id)
            for person in work.agents:
                if person.role is AgentRole.AUTHOR and person.name is not None:
                    members.append(add("reviewedWorkAuthor", person.name))
            members.append(add("reviewedWorkImprint", work.imprint))
            members.append(add("reviewedWorkCitation", work.citation))
            group(GroupType.REVIEWED_WORK, members)

        return fields, groups
