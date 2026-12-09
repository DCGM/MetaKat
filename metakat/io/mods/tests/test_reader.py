import xml.etree.ElementTree as ET
from uuid import uuid4

import pytest

from metakat.io.mods.reader import read_mods_record, read_mods_records
from metakat.io.mods.record import ModsRecord
from metakat.io.mods.writer import build_mods
from metakat.schemas.base_objects import (
    MetakatSource,
    SourceRole,
    SourceType,
    DocumentType,
    GroupType,
    HierarchyType,
    MetakatIO,
    MetakatIssue,
    MetakatTitle,
    MetakatVolume,
)


def _mods(body, version="3.8"):
    return f'<mods:mods xmlns:mods="http://www.loc.gov/mods/v3" version="{version}">{body}</mods:mods>'


def _read(body, element_type=DocumentType.VOLUME, version="3.8", **record):
    record = {"id": uuid4(), "type": element_type, "hierarchy": HierarchyType.MONOGRAPH, "parent_id": None,
              "mods": _mods(body, version), **record}
    return read_mods_record(ModsRecord(**record))


def _texts(element, field_name):
    return [value.text for value in getattr(element, field_name) or []]


def _group(element, group_type):
    return [group for group in element.groups or [] if group.type == group_type]


def _member_texts(element, group):
    values = {value.id: value.text for _, values in element for value in (values if isinstance(values, list) else [])
              if hasattr(value, "text")}
    return [values.get(member, "group") for member in group.members]


def test_the_record_gives_the_element_its_identity_and_place():
    record_id, parent_id = uuid4(), uuid4()

    issue = _read("<mods:titleInfo><mods:title>Číslo 1</mods:title></mods:titleInfo>", DocumentType.ISSUE,
                  id=record_id, parent_id=parent_id, hierarchy=None)

    assert isinstance(issue, MetakatIssue)
    assert (issue.id, issue.parent_id, issue.hierarchy) == (record_id, parent_id, None)


def test_every_value_is_an_annotated_catalogue_value():
    volume = _read("<mods:titleInfo><mods:title>Kytice</mods:title></mods:titleInfo>"
                   "<mods:language><mods:languageTerm type='code' authority='iso639-2b'>cze</mods:languageTerm>"
                   "</mods:language>")

    # A catalogue gives no confidence; the source is the record's.
    for value in (*volume.title, *volume.language):
        assert (value.annotated, value.confidence, value.source) == (True, None, None)

    source = MetakatSource(type=SourceType.SOFTWARE, role=SourceRole.CATALOGUE, name="ProArc")
    volume = _read("<mods:titleInfo><mods:title>Kytice</mods:title></mods:titleInfo>", source=source)
    assert volume.title[0].source == source.id


def test_a_title_info_is_one_group_with_a_part_group_per_part():
    volume = _read("""
        <mods:titleInfo>
          <mods:nonSort>The </mods:nonSort><mods:title>emoji revolution</mods:title>
          <mods:subTitle>a study</mods:subTitle>
          <mods:partNumber>Díl 1</mods:partNumber><mods:partName>Země</mods:partName>
          <mods:partName>Dodatky</mods:partName>
        </mods:titleInfo>""")

    assert _texts(volume, "title") == ["The emoji revolution"]
    assert volume.title[0].translated is False
    [title_info] = _group(volume, GroupType.TITLE_INFO.value)
    parts = {group.id: group for group in _group(volume, GroupType.PART.value)}
    assert _member_texts(volume, title_info) == ["The emoji revolution", "a study", "group", "group"]
    assert [_member_texts(volume, parts[member]) for member in title_info.members if member in parts] == [
        ["Díl 1", "Země"], ["Dodatky"]]


def test_a_translated_title_is_parallel_and_catalogue_access_points_are_not_read():
    volume = _read("""
        <mods:titleInfo><mods:title>Kytice</mods:title></mods:titleInfo>
        <mods:titleInfo type="translated" lang="ger"><mods:title>Der Blumenstrauss</mods:title></mods:titleInfo>
        <mods:titleInfo type="uniform"><mods:title>Kytice z pověstí národních</mods:title></mods:titleInfo>
        <mods:titleInfo type="abbreviated"><mods:title>Kyt.</mods:title></mods:titleInfo>""")

    assert [(value.text, value.translated, value.lang) for value in volume.title] == [
        ("Kytice", False, None), ("Der Blumenstrauss", True, "ger")]


def test_a_personal_name_is_written_family_first_with_its_date_and_role():
    volume = _read("""
        <mods:name type="personal" usage="primary">
          <mods:namePart type="family">Beneš</mods:namePart><mods:namePart type="given">Edvard</mods:namePart>
          <mods:namePart type="date">1884-1948</mods:namePart>
          <mods:role><mods:roleTerm type="code" authority="marcrelator">aut</mods:roleTerm></mods:role>
          <mods:nameIdentifier>jk01011576</mods:nameIdentifier>
        </mods:name>""")

    [author] = volume.author
    assert (author.text, author.type) == ("Beneš, Edvard", "personal")
    assert _texts(volume, "nameDate") == ["1884-1948"]
    [agent] = _group(volume, GroupType.AGENT.value)
    assert _member_texts(volume, agent) == ["Beneš, Edvard", "1884-1948"]


@pytest.mark.parametrize("role, usage, field_name", [
    ("<mods:role><mods:roleTerm type='code'>red</mods:roleTerm></mods:role>", "", "editor"),
    ("<mods:role><mods:roleTerm type='code'>trl</mods:roleTerm></mods:role>", "", "translator"),
    ("<mods:role><mods:roleTerm type='code'>fmo</mods:roleTerm></mods:role>", "", "other"),
    ("", "usage='primary'", "author"),
    ("", "", "other"),
], ids=["older editor code", "translator", "unknown code", "primary without role", "without role"])
def test_the_role_decides_the_agent_field(role, usage, field_name):
    volume = _read(f"<mods:name type='corporate' {usage}><mods:namePart>Spolek</mods:namePart>{role}</mods:name>")

    assert _texts(volume, field_name) == ["Spolek"]


def test_the_mods_38_and_the_older_publisher_are_both_read():
    agent = _read("""
        <mods:originInfo eventType="publication">
          <mods:place><mods:placeTerm type="code" authority="marccountry">xr</mods:placeTerm></mods:place>
          <mods:place><mods:placeTerm type="text">Praha :</mods:placeTerm></mods:place>
          <mods:agent><mods:namePart>Storch,</mods:namePart>
            <mods:role><mods:roleTerm>publisher</mods:roleTerm></mods:role></mods:agent>
          <mods:dateIssued>1853</mods:dateIssued><mods:edition>2. vyd.</mods:edition>
        </mods:originInfo>""")
    publisher = _read("""
        <mods:originInfo>
          <mods:place><mods:placeTerm type="text">Praha</mods:placeTerm></mods:place>
          <mods:publisher>Storch</mods:publisher><mods:dateIssued>1853</mods:dateIssued>
        </mods:originInfo>""", version="3.6")

    for volume in (agent, publisher):
        assert (_texts(volume, "placeTerm"), _texts(volume, "publisher"), _texts(volume, "dateIssued")) == (
            ["Praha"], ["Storch"], ["1853"])
        [group] = _group(volume, GroupType.ORIGIN_INFO_PUBLICATION.value)
        assert set(_member_texts(volume, group)) >= {"Praha", "Storch", "1853"}
    assert _texts(agent, "edition") == ["2. vyd."]


def test_a_manufacturer_in_an_origin_info_without_event_goes_to_the_manufacture():
    volume = _read("""
        <mods:originInfo>
          <mods:dateIssued>1982</mods:dateIssued>
          <mods:agent><mods:namePart>Rudé právo</mods:namePart>
            <mods:role><mods:roleTerm>manufacturer</mods:roleTerm></mods:role></mods:agent>
        </mods:originInfo>""")

    assert (_texts(volume, "dateIssued"), _texts(volume, "manufacturePublisher"), volume.publisher) == (
        ["1982"], ["Rudé právo"], None)
    [manufacture] = _group(volume, GroupType.ORIGIN_INFO_MANUFACTURE.value)
    assert _member_texts(volume, manufacture) == ["Rudé právo"]


def test_a_machine_encoded_date_is_read_only_when_no_other_is_given():
    transcribed = _read("""<mods:originInfo>
        <mods:dateIssued encoding="marc" point="start">1993</mods:dateIssued>
        <mods:dateIssued encoding="marc" point="end">2006</mods:dateIssued>
        <mods:dateIssued>1993-2006</mods:dateIssued></mods:originInfo>""")
    encoded_only = _read("""<mods:originInfo>
        <mods:dateIssued encoding="marc" point="start">1993</mods:dateIssued>
        <mods:dateIssued encoding="marc" point="end">2006</mods:dateIssued></mods:originInfo>""")

    assert _texts(transcribed, "dateIssued") == _texts(encoded_only, "dateIssued") == ["1993-2006"]


def test_a_placeholder_is_no_value():
    volume = _read("""<mods:originInfo>
        <mods:place><mods:placeTerm type="text">[S.l.]</mods:placeTerm></mods:place>
        <mods:publisher>[s.n.]</mods:publisher><mods:dateIssued>1900</mods:dateIssued></mods:originInfo>""")

    assert (volume.placeTerm, volume.publisher, _texts(volume, "dateIssued")) == (None, None, ["1900"])


def test_languages_form_notes_and_identifiers():
    volume = _read("""
        <mods:language><mods:languageTerm type="code" authority="iso639-2b">cze</mods:languageTerm></mods:language>
        <mods:language objectPart="translation">
          <mods:languageTerm type="code" authority="iso639-2b">ger</mods:languageTerm></mods:language>
        <mods:language objectPart="summary">
          <mods:languageTerm type="code" authority="iso639-2b">eng</mods:languageTerm></mods:language>
        <mods:physicalDescription>
          <mods:form authority="marcform">print</mods:form><mods:form authority="rdacarrier">svazek</mods:form>
          <mods:extent>120 s.</mods:extent><mods:note type="physical details">ilustrace</mods:note>
        </mods:physicalDescription>
        <mods:note type="statement of responsibility">napsal Edvard Beneš.</mods:note>
        <mods:note>Obsahuje rejstřík</mods:note>
        <mods:identifier type="isbn">80-7106-123-4</mods:identifier>
        <mods:identifier type="isbn" invalid="yes">80-0000-000-0</mods:identifier>
        <mods:identifier type="ccnb">cnb000358576</mods:identifier>""")

    assert (_texts(volume, "language"), _texts(volume, "originalLanguage")) == (["cze"], ["ger"])
    assert volume.form.text == "print"
    assert _texts(volume, "illustrativeContent") == ["ilustrace"]
    assert _texts(volume, "statementOfResponsibility") == ["napsal Edvard Beneš."]
    assert (_texts(volume, "isbn"), volume.issn) == (["80-7106-123-4"], None)


def test_a_series_is_a_group_holding_a_group_per_title_info():
    volume = _read("""
        <mods:relatedItem type="series">
          <mods:titleInfo><mods:title>Knihovna</mods:title><mods:partNumber>sv. 3</mods:partNumber></mods:titleInfo>
          <mods:identifier type="issn">1234-5678</mods:identifier>
        </mods:relatedItem>""")

    assert (_texts(volume, "seriesName"), _texts(volume, "seriesPartNumber"), _texts(volume, "seriesIssn")) == (
        ["Knihovna"], ["sv. 3"], ["1234-5678"])
    [series] = _group(volume, GroupType.SERIES.value)
    [title_info] = _group(volume, GroupType.SERIES_TITLE_INFO.value)
    assert series.members[0] == title_info.id
    assert _member_texts(volume, title_info) == ["Knihovna", "sv. 3"]


@pytest.mark.parametrize("mods", ["<not xml", "<record/>", ""], ids=["broken", "no mods element", "empty"])
def test_unreadable_mods_keeps_the_identity_only(mods, caplog):
    record_id = uuid4()

    volume = read_mods_record(ModsRecord(id=record_id, type=DocumentType.VOLUME, hierarchy=HierarchyType.MONOGRAPH,
                                         parent_id=None, mods=mods))

    assert (volume.id, volume.hierarchy, volume.title, volume.groups) == (record_id, "monograph", None, None)
    assert "identity only" in caplog.text


def test_records_are_read_in_their_order():
    title_id, volume_id = uuid4(), uuid4()
    records = [ModsRecord(id=title_id, type=DocumentType.TITLE, hierarchy=HierarchyType.MULTIPART,
                          parent_id=None, mods=_mods("")),
               ModsRecord(id=volume_id, type=DocumentType.VOLUME, hierarchy=HierarchyType.MULTIPART,
                          parent_id=title_id, mods=_mods(""))]

    title, volume = read_mods_records(records)

    assert (type(title), type(volume), volume.parent_id) == (MetakatTitle, MetakatVolume, title_id)


def _all_texts(element):
    texts = {}
    for field_name, value in element:
        if isinstance(value, list) and value and hasattr(value[0], "text"):
            texts[field_name] = [item.text for item in value]
        elif hasattr(value, "text"):
            texts[field_name] = value.text
    return texts


def test_what_the_reader_reads_the_writer_writes_back():
    volume = _read("""
        <mods:titleInfo><mods:title>Kytice</mods:title><mods:subTitle>z pověstí národních</mods:subTitle>
          <mods:partNumber>Díl 1</mods:partNumber></mods:titleInfo>
        <mods:titleInfo type="translated" lang="ger"><mods:title>Der Blumenstrauss</mods:title></mods:titleInfo>
        <mods:name type="personal"><mods:namePart type="family">Erben</mods:namePart>
          <mods:namePart type="given">Karel Jaromír</mods:namePart><mods:namePart type="date">1811-1870</mods:namePart>
          <mods:role><mods:roleTerm type="code">aut</mods:roleTerm></mods:role></mods:name>
        <mods:originInfo><mods:place><mods:placeTerm type="text">Praha</mods:placeTerm></mods:place>
          <mods:publisher>Storch</mods:publisher><mods:dateIssued>1853</mods:dateIssued></mods:originInfo>
        <mods:language><mods:languageTerm type="code" authority="iso639-2b">cze</mods:languageTerm></mods:language>
        <mods:physicalDescription><mods:form authority="marcform">print</mods:form></mods:physicalDescription>
        <mods:note type="statement of responsibility">K. J. Erben</mods:note>
        <mods:relatedItem type="series"><mods:titleInfo><mods:title>Knihovna</mods:title></mods:titleInfo>
        </mods:relatedItem>
        <mods:identifier type="isbn">80-7106-123-4</mods:identifier>""")
    written = ET.tostring(build_mods(volume, MetakatIO(batch_id=uuid4(), elements=[volume]), provenance=False),
                          encoding="unicode")

    again = read_mods_record(ModsRecord(id=volume.id, type=DocumentType.VOLUME,
                                        hierarchy=HierarchyType.MONOGRAPH, parent_id=None, mods=written))

    assert _all_texts(again) == _all_texts(volume)
    assert [group.type for group in again.groups] == [group.type for group in volume.groups]
