"""The binders keep the bibliographic elements a batch comes with: their ids, their counts and their values."""
from uuid import uuid4

import pytest

from metakat.biblio.engines.bind.biblio_bind_engine_periodical import BiblioBindEnginePeriodical
from metakat.biblio.engines.bind.catalogue import adopt, segment
from metakat.biblio.engines.bind.tests.test_biblio_binding import _of, _parents, _process, _read, _scan
from metakat.schemas.base_objects import (
    HierarchyType,
    MetakatIssue,
    MetakatTitle,
    MetakatVolume,
    TitleValue,
    Value,
)


def _value(text, cls=Value):
    return cls(text=text, confidence=1.0, id=uuid4(), annotated=True)


def _volume(title=None, hierarchy=HierarchyType.MONOGRAPH, parent=None, number=None, year=None):
    return MetakatVolume(id=uuid4(), hierarchy=hierarchy, parent_id=parent.id if parent else None,
                         title=[_value(title, TitleValue)] if title else None,
                         partNumber=[_value(number)] if number else None,
                         dateIssued=[_value(year)] if year else None)


def _issue(volume, number):
    return MetakatIssue(id=uuid4(), parent_id=volume.id, partNumber=[_value(number)])


def _texts(values):
    return [(value.text, value.annotated) for value in values or ()]


# --- segment -----------------------------------------------------------------

def _no_affinity(position, run):
    return 0.


def test_segment_keeps_the_strongest_starts():
    assert segment(5, 3, [None, .2, .9, .1, .8], [False] * 5, _no_affinity) == [0, 2, 4]


def test_segment_lets_affinity_outweigh_a_slightly_stronger_start():
    affinity = {(0, 0): 1., (1, 0): 1., (2, 1): 1.}
    starts = segment(3, 2, [None, .6, .5], [False] * 3, lambda position, run: affinity.get((position, run), 0.),
                     combine="sum")
    assert starts == [0, 2]


def test_segment_takes_a_mandatory_start_and_skips_a_forbidden_one():
    assert segment(4, 2, [None, .9, .1, None], [False, False, True, False], _no_affinity) == [0, 2]
    assert segment(4, 2, [None, None, None, .1], [False] * 4, _no_affinity) == [0, 3]


@pytest.mark.parametrize("count, parts, mandatory", [
    (2, 3, [False] * 2), (4, 2, [False, True, True, False]),
], ids=["fewer positions than runs", "more mandatory starts than runs allow"])
def test_segment_finds_no_cut_when_none_exists(count, parts, mandatory):
    assert segment(count, parts, [None] + [.5] * (count - 1), mandatory, _no_affinity) is None


# --- adopt -------------------------------------------------------------------

def test_adopt_adds_the_read_values_after_the_supplied_ones_and_keeps_the_identity():
    supplied = _volume("Kytice")
    read = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MULTIPART,
                         title=[Value(text="Kytlce", confidence=.7, id=uuid4())],
                         dateIssued=[Value(text="1853", confidence=.9, id=uuid4())])

    result = adopt(supplied, read)

    assert result is supplied and result.hierarchy == HierarchyType.MONOGRAPH.value
    assert _texts(result.title) == [("Kytice", True), ("Kytlce", None)]
    assert _texts(result.dateIssued) == [("1853", None)]


# --- monograph -----------------------------------------------------------------

def test_a_supplied_volume_takes_the_whole_scan_and_keeps_its_id():
    supplied = _volume("Kytice")
    pages = _scan({4}, {1: .99, 5: .99})

    io, _ = _process(pages, _read(1, 'Kytice'), _read(5, 'Babička'), supplied=[supplied])

    [volume] = _of(io, MetakatVolume)
    assert volume.id == supplied.id and volume.parent_id is None
    assert _parents(io) == [supplied.id] * 8
    assert _texts(volume.title)[0] == ("Kytice", True)
    assert not pages[4].startsDocument.val or _of(io, MetakatVolume)[0] is volume


def test_supplied_volumes_cut_one_document_at_a_title_page():
    first, second = _volume("Kytice"), _volume("Babička")
    pages = _scan((), {1: .99, 5: .99})

    io, _ = _process(pages, _read(1, 'Kytice'), _read(5, 'Babička'), supplied=[first, second])

    assert [volume.id for volume in _of(io, MetakatVolume)] == [first.id, second.id]
    assert _parents(io) == [first.id] * 5 + [second.id] * 3
    assert [volume.parent_id for volume in _of(io, MetakatVolume)] == [None, None]


def test_what_each_part_reads_decides_which_documents_are_joined():
    first, second = _volume("Kytice"), _volume("Babička")
    pages = _scan({3, 6}, {0: .99, 3: .99, 6: .99}, count=9)

    io, _ = _process(pages, _read(0, 'Kytice'), _read(3, 'Kytice'), _read(6, 'Babička'),
                     supplied=[first, second])

    assert _parents(io) == [first.id] * 6 + [second.id] * 3
    # The joined unit takes the reading of the span naming it, as any unit does.
    assert _texts(_of(io, MetakatVolume)[0].title) == [("Kytice", True), ("Kytice", None)]


def test_a_supplied_title_makes_the_scan_one_multipart_work_under_it():
    title = MetakatTitle(id=uuid4(), hierarchy=HierarchyType.MULTIPART, title=[_value("Spisy", TitleValue)])
    first = _volume("Spisy", HierarchyType.MULTIPART, title, number="1")
    second = _volume("Spisy", HierarchyType.MULTIPART, title, number="2")
    pages = _scan({4}, {0: .99, 4: .99})

    io, _ = _process(pages, _read(0, 'Spisy', part='1'), _read(4, 'Spisy', part='2'),
                     supplied=[title, first, second])

    [bound_title] = _of(io, MetakatTitle)
    assert bound_title.id == title.id
    assert [(volume.id, volume.parent_id) for volume in _of(io, MetakatVolume)] == [
        (first.id, title.id), (second.id, title.id)]
    assert _parents(io) == [first.id] * 4 + [second.id] * 4


def test_a_supplied_volume_no_page_could_be_given_is_still_returned():
    volumes = [_volume(f"Svazek {number}") for number in range(3)]
    pages = _scan((), {0: .99}, count=2)

    io, _ = _process(pages, _read(0, 'Svazek 0'), supplied=volumes)

    assert {volume.id for volume in _of(io, MetakatVolume)} == {volume.id for volume in volumes}
    assert set(_parents(io)) <= {volume.id for volume in volumes}


def test_an_annotated_start_is_kept_when_the_scan_is_fitted():
    first, second = _volume("Kytice"), _volume("Babička")
    pages = _scan({2, 5}, {2: .99, 5: .99})
    pages[2].startsDocument = {"val": True, "confidence": 1.0, "annotated": True}

    io, _ = _process(pages, _read(2, 'Kytice'), _read(5, 'Babička'), supplied=[first, second])

    assert _parents(io) == [first.id] * 2 + [second.id] * 6


def test_the_monograph_binder_returns_a_periodicals_structure_as_supplied(caplog):
    title = MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL)
    pages = _scan((), {1: .99})

    io, _ = _process(pages, _read(1, 'Kytice'), supplied=[title])

    assert title in io.elements and "periodical's structure" in caplog.text
    assert len(_of(io, MetakatVolume)) == 1


# --- periodical ----------------------------------------------------------------

def _bound(pages, *readings, supplied=()):
    return _process(pages, *readings, binder=BiblioBindEnginePeriodical, supplied=supplied)


def test_a_supplied_periodical_title_alone_is_the_title_of_what_is_read():
    title = MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL, title=[_value("Zlatá Praha", TitleValue)])
    pages = _scan({4}, {0: .99, 4: .99})

    io, _ = _bound(pages, _read(0, 'Zlatá Praha', issue='1'), _read(4, 'Zlatá Praha', issue='2'), supplied=[title])

    [bound] = _of(io, MetakatTitle)
    assert bound.id == title.id and _texts(bound.title)[0] == ("Zlatá Praha", True)
    [volume] = _of(io, MetakatVolume)
    assert volume.parent_id == title.id and len(_of(io, MetakatIssue)) == 2


def test_supplied_issues_are_the_scans_issues_under_their_volume():
    title = MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL)
    volume = _volume(hierarchy=HierarchyType.PERIODICAL, parent=title, year="1890")
    first, second = _issue(volume, "1"), _issue(volume, "2")
    pages = _scan({3, 6}, {0: .99, 3: .99, 6: .99}, count=9)

    io, _ = _bound(pages, _read(0, 'Zlatá Praha', issue='1'), _read(3, 'Zlatá Praha', issue='1'),
                   _read(6, 'Zlatá Praha', issue='2'), supplied=[title, volume, first, second])

    assert [issue.id for issue in _of(io, MetakatIssue)] == [first.id, second.id]
    assert {issue.parent_id for issue in _of(io, MetakatIssue)} == {volume.id}
    assert [element.id for element in _of(io, MetakatVolume)] == [volume.id]
    assert _parents(io) == [first.id] * 6 + [second.id] * 3


def test_supplied_volumes_cut_the_issues_into_as_many_runs():
    title = MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL)
    volumes = [_volume(hierarchy=HierarchyType.PERIODICAL, parent=title, year=year) for year in ("1890", "1891")]
    pages = _scan({2, 4, 6}, {0: .99, 2: .99, 4: .99, 6: .99})

    io, _ = _bound(pages, *(_read(index, 'Zlatá Praha', issue=str(index), year=year)
                            for index, year in ((0, "1890"), (2, "1890"), (4, "1890"), (6, "1891"))),
                   supplied=[title, *volumes])

    issues = _of(io, MetakatIssue)
    assert [issue.parent_id for issue in issues] == [volumes[0].id] * 3 + [volumes[1].id]
    assert [volume.id for volume in _of(io, MetakatVolume)] == [volume.id for volume in volumes]


@pytest.mark.parametrize("read, warned", [
    ("Babička", True), ("KYTlCE", False), ("Kytice a jiné básně", False),
], ids=["another work", "same work misread", "supplied title within the read one"])
def test_adopt_warns_when_nothing_read_resembles_the_supplied_title(caplog, read, warned):
    supplied = _volume("Kytice")
    reading = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH,
                            title=[TitleValue(text=read, confidence=.8, id=uuid4())])

    adopt(supplied, reading)

    assert ("may not describe this scan" in caplog.text) is warned
    assert _texts(supplied.title) == [("Kytice", True), (read, None)]
