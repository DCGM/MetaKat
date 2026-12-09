from uuid import UUID, uuid4

import pytest

from metakat.io.mods.inputs.proarc import read_proarc_package
from metakat.schemas.base_objects import DocumentType, HierarchyType

MODS = '<mods:mods xmlns:mods="http://www.loc.gov/mods/v3"/>'


def _object(model, pid=None, metadata=MODS):
    return {"pid": pid or f"uuid:{uuid4()}", "model": model, "metadata": metadata}


def _ids(package):
    return [UUID(item["pid"][len("uuid:"):]) for item in package["objects"]]


def test_a_single_volume_is_a_monograph_volume_without_a_parent():
    package = {"type": "monograph", "objects": [_object("volume")]}

    [record] = read_proarc_package(package)

    assert (record.id, record.type, record.hierarchy, record.parent_id) == (
        _ids(package)[0], DocumentType.VOLUME, HierarchyType.MONOGRAPH, None)
    assert record.mods == MODS


def test_a_multipart_monograph_puts_its_volumes_under_the_title():
    package = {"type": "monograph", "objects": [_object("title"), _object("volume"), _object("volume")]}
    title_id, first_id, second_id = _ids(package)

    title, first, second = read_proarc_package(package)

    assert (title.type, title.hierarchy, title.parent_id) == (DocumentType.TITLE, HierarchyType.MULTIPART, None)
    assert [(r.id, r.type, r.hierarchy, r.parent_id) for r in (first, second)] == [
        (first_id, DocumentType.VOLUME, HierarchyType.MULTIPART, title_id),
        (second_id, DocumentType.VOLUME, HierarchyType.MULTIPART, title_id),
    ]


def test_a_periodicals_issues_go_under_the_volume_before_them():
    package = {"type": "periodical", "objects": [
        _object("title"), _object("volume"), _object("unit"), _object("unit"), _object("volume"), _object("unit"),
    ]}
    title_id, volume_1, issue_1, issue_2, volume_2, issue_3 = _ids(package)

    records = read_proarc_package(package)

    assert [(r.type, r.hierarchy, r.parent_id) for r in records] == [
        (DocumentType.TITLE, HierarchyType.PERIODICAL, None),
        (DocumentType.VOLUME, HierarchyType.PERIODICAL, title_id),
        (DocumentType.ISSUE, None, volume_1),
        (DocumentType.ISSUE, None, volume_1),
        (DocumentType.VOLUME, HierarchyType.PERIODICAL, title_id),
        (DocumentType.ISSUE, None, volume_2),
    ]


def test_a_periodical_title_alone_is_one_record():
    [record] = read_proarc_package({"type": "periodical", "objects": [_object("title")]})

    assert (record.type, record.hierarchy, record.parent_id) == (
        DocumentType.TITLE, HierarchyType.PERIODICAL, None)


def test_an_issue_with_no_volume_before_it_goes_under_the_title():
    package = {"type": "periodical", "objects": [_object("title"), _object("unit")]}
    title_id, _ = _ids(package)

    _, issue = read_proarc_package(package)

    assert issue.parent_id == title_id


@pytest.mark.parametrize("package", [
    None,
    [],
    {"type": "book", "objects": [_object("volume")]},
    {"type": "monograph", "objects": "nope"},
    {"type": "monograph", "objects": [_object("volume"), "nope"]},
    {"type": "monograph", "objects": []},
    {"type": "monograph", "objects": [_object("volume"), _object("volume", pid="uuid:not-a-uuid")]},
    {"type": "monograph", "objects": [_object("volume", pid="11d0ac33-40c3-4c69-9423-37b5e7ff5c6a")]},
    {"type": "monograph", "objects": [_object("monograph"), _object("picture")]},
    {"type": "periodical", "objects": [_object("periodical"), _object("periodicalitem")]},
    {"type": "monograph", "objects": [_object("volume", metadata=None)]},
    {"type": "monograph", "objects": [_object("volume"), _object("unit")]},
], ids=["none", "list", "unknown type", "objects not a list", "object not a mapping", "no objects",
        "one invalid pid", "pid without prefix", "legacy monograph models", "legacy periodical models",
        "no metadata", "issue in a monograph"])
def test_an_unusable_package_yields_nothing(package):
    assert read_proarc_package(package) is None


def test_a_repeated_pid_discards_the_package():
    pid = f"uuid:{uuid4()}"

    assert read_proarc_package({"type": "monograph", "objects": [_object("title", pid), _object("volume", pid)]}) is None


def test_each_record_names_its_proarc_object_as_its_source():
    package = {"type": "monograph", "objects": [_object("volume"), _object("volume")]}

    records = read_proarc_package(package)

    assert [(r.source.type, r.source.role, r.source.name, r.source.identifier) for r in records] == [
        ("software", "catalogue", "ProArc", item["pid"]) for item in package["objects"]]
    assert records[0].source.id != records[1].source.id
