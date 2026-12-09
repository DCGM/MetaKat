import dataclasses

import pytest

from metakat.biblio.engines.bind.biblio_bind_engine_monograph import (
    BiblioBindEngineMonograph,
    MultipartBoundaries,
)
from metakat.biblio.engines.core.models import BiblioReading, BiblioTitleInfo, TitlePageKind
from metakat.biblio.engines.bind.tests.test_biblio_binding import (
    _of, _parents, _process, _read, _scan, _v,
)
from metakat.schemas.base_objects import (
    BooleanValue,
    GroupType,
    HierarchyType,
    MetakatPage,
    MetakatSupplement,
    MetakatTitle,
    MetakatVolume,
    PageType,
)


def test_the_distributor_describes_the_volume():
    io, _ = _process(_scan((), {1: .99}), _read(1, 'Kytice', distributor=('v Praze', 'Fr. Řivnáče')))

    [volume] = _of(io, MetakatVolume)
    assert ([v.text for v in volume.distributionPlaceTerm], [v.text for v in volume.distributor]) == (
        ['v Praze'], ['Fr. Řivnáče'])
    [distribution] = [group for group in volume.groups if group.type == GroupType.ORIGIN_INFO_DISTRIBUTION]
    assert distribution.members == [volume.distributionPlaceTerm[0].id, volume.distributor[0].id]


def test_a_part_number_makes_every_document_a_part_of_one_multipart_monograph():
    pages = _scan({4}, {1: .99, 5: .99})
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(5, 'Dějiny'))
    [title] = _of(io, MetakatTitle)
    parts = _of(io, MetakatVolume)
    assert [p.hierarchy for p in parts] == [HierarchyType.MULTIPART] * 2
    assert {p.parent_id for p in parts} == {title.id}
    assert title.title[0].text == 'Dějiny' and io.elements[0] is title


def test_a_stray_part_number_does_not_make_unrelated_monographs_multipart():
    pages = _scan({3, 6}, {1: .99, 4: .99, 7: .99})
    io, _ = _process(pages, _read(1, 'A', part='Díl 1'), _read(4, 'B'), _read(7, 'C'))
    assert [v.hierarchy for v in _of(io, MetakatVolume)] == [HierarchyType.MONOGRAPH] * 3
    assert not _of(io, MetakatTitle)


def test_two_parts_found_in_one_document_are_split_on_the_second_title_page():
    pages = _scan((), {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', part='Díl 2'))
    parts = _of(io, MetakatVolume)
    assert [p.partNumber[0].text for p in parts] == ['Díl 1', 'Díl 2']
    assert _parents(io) == [parts[0].id] * 16 + [parts[1].id] * 14
    assert pages[16].startsDocument.val is False  # the input is untouched
    page_16 = next(p for p in _of(io, MetakatPage) if p.batch_index == 16)
    assert page_16.startsDocument.val is True and page_16.startsDocument.confidence == pytest.approx(.99 * .9)
    [title] = _of(io, MetakatTitle)
    assert {p.parent_id for p in parts} == {title.id}


@pytest.mark.parametrize('second, titles', [
    (dict(part='Díl 1'), {1: .99, 16: .99}),        # the same part twice
    (dict(part='Díl 2'), {1: .99, 8: .99}),         # too close
    (dict(part='Díl 2'), {1: .99, 16: .3}),         # too weak a title page
])
def test_a_document_is_not_split_without_two_clearly_separate_parts(second, titles):
    later = max(titles)
    pages = _scan((), titles, count=30)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(later, 'Dějiny', **second))
    assert len(_of(io, MetakatVolume)) == 1


def test_an_annotated_start_is_not_overridden():
    pages = _scan((), {1: .99, 16: .99}, count=30)
    pages[16].startsDocument = BooleanValue(val=False, confidence=1., annotated=True)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', part='Díl 2'))
    assert len(_of(io, MetakatVolume)) == 1


@pytest.mark.parametrize('later', [
    dict(),                                              # a half-title printing no part
    dict(part='Část 2', kind=TitlePageKind.PART_TITLE),  # a divisional title page
    dict(part='Díl 1', kind=TitlePageKind.HALF_TITLE),   # a half-title printing the part again
])
def test_a_page_describing_the_part_it_stands_in_never_splits_it(later):
    pages = _scan((), {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', **later))
    assert len(_of(io, MetakatVolume)) == 1


@pytest.mark.parametrize('first, volumes', [
    ('Nejnovější národní písně', 2),  # another work bound before the part
    ('Zpěvník slovanský', 1),         # the work's own title page, printing no part
    ('Zpěvník', 1),                   # its title shortened
])
def test_a_title_page_reading_no_part_is_another_work_only_when_its_title_is_another(first, volumes):
    pages = _scan((), {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, first), _read(16, 'ZPĚVNÍK SLOVANSKÝ', part='II'))
    assert len(_of(io, MetakatVolume)) == volumes


def test_a_title_page_printing_another_part_splits_whatever_part_title_pages_stand_between():
    # Not told a divisional title page, the binder reads "Část 2" as another part.
    pages = _scan((), {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', part='Část 2'))
    assert len(_of(io, MetakatVolume)) == 2


def test_the_half_title_of_the_next_part_begins_it():
    pages = _scan((), {1: .99, 14: .99, 16: .99}, count=30)
    pages[15].pageType = (PageType.BLANK, .9)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1', kind=TitlePageKind.TITLE_PAGE),
                     _read(14, 'Dějiny', part='Díl 2', kind=TitlePageKind.HALF_TITLE),
                     _read(16, 'Dějiny', part='Díl 2', kind=TitlePageKind.TITLE_PAGE))
    parts = _of(io, MetakatVolume)
    assert len(parts) == 2 and _parents(io) == [parts[0].id] * 14 + [parts[1].id] * 16


@pytest.mark.parametrize('boundaries, sizes, page_4_starts', [
    # The page-type stage's start inside part 1 stays, and part 2 is then a
    # document's only title page: nothing to add.
    (MultipartBoundaries.PAGE_TYPE, [4, 26], True),
    # The binder decides alone: a start where no title page opens a part is none.
    (MultipartBoundaries.BINDER, [16, 14], False),
])
def test_who_decides_where_the_parts_begin_is_configured(boundaries, sizes, page_4_starts):
    pages = _scan({4}, {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', part='Díl 2'),
                     multipart_boundaries=boundaries)
    parts = _of(io, MetakatVolume)
    assert [_parents(io).count(part.id) for part in parts] == sizes
    page_4 = next(p for p in _of(io, MetakatPage) if p.batch_index == 4)
    assert page_4.startsDocument.val is page_4_starts
    if not page_4_starts:
        assert page_4.startsDocument.confidence == pytest.approx(.99 * .9)


def test_the_binder_deciding_alone_keeps_an_annotated_start():
    pages = _scan((), {1: .99, 16: .99}, count=30)
    pages[4].startsDocument = BooleanValue(val=True, confidence=1., annotated=True)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(16, 'Dějiny', part='Díl 2'),
                     multipart_boundaries=MultipartBoundaries.BINDER)
    assert [_parents(io).count(part.id) for part in _of(io, MetakatVolume)] == [4, 26]


def test_an_unknown_boundary_mode_is_refused(monkeypatch):
    monkeypatch.setattr("metakat.biblio.engines.bind.bilbio_bind_engine.load_biblio_core_engine",
                        lambda config: None)
    with pytest.raises(ValueError, match="multipart_boundaries"):
        BiblioBindEngineMonograph({"name": "biblio_bind_engine_monograph", "multipart_boundaries": "vlm"},
                                  {"name": "biblio_core_engine_yolo_monograph"})


def test_a_monograph_scan_is_never_split():
    pages = _scan((), {1: .99, 16: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Kytice'), _read(16, 'Babička'))
    assert len(_of(io, MetakatVolume)) == 1


# --- supplements -------------------------------------------------------------


def _supplement(*args, number=None, name=None, **kwargs):
    """A supplement's span read on page args[0]; `number` and `name` are the supplement's own."""
    result = _read(*args, **kwargs)
    own = None
    if number or name:
        title = result.reading.title_infos[0].title
        own = BiblioReading(title_infos=(BiblioTitleInfo(
            part_number=dataclasses.replace(title, text=number) if number else None,
            part_name=dataclasses.replace(title, text=name) if name else None),))
    return dataclasses.replace(result, supplement=True, supplement_numbering=own)


def test_a_supplement_has_its_own_number_and_name_not_the_part_it_belongs_to():
    pages = _scan({5}, {1: .99, 5: .99})
    io, _ = _process(pages, _read(1, 'Dějiny české', part='II'),
                     _supplement(5, 'Mapy k Dějinám českým', part='II', number='3', name='Čechy v 15. století'))
    [book] = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    assert supplement.parent_id == book.id and supplement.hierarchy is None
    assert [v.text for v in supplement.partNumber] == ['3']
    assert [v.text for v in supplement.partName] == ['Čechy v 15. století']


def test_a_supplement_without_a_number_of_its_own_has_none():
    pages = _scan({5}, {1: .99, 5: .99})
    io, _ = _process(pages, _read(1, 'Dějiny české'), _supplement(5, 'Atlas k II. dílu', part='II'))
    [supplement] = _of(io, MetakatSupplement)
    assert supplement.partNumber is None and supplement.partName is None


@pytest.mark.parametrize("second, supplements", [('2', 2), ('1', 1), (None, 1)])
def test_two_supplements_with_one_title_are_two_when_their_own_numbers_differ(second, supplements):
    pages = _scan((), {1: .99, 20: .99, 24: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Zeměpis'), _supplement(20, 'Mapa', number='1'),
                     _supplement(24, 'Mapa', number=second))
    assert len(_of(io, MetakatSupplement)) == supplements


def test_a_supplement_stands_under_the_book_before_it_with_pages_of_its_own():
    pages = _scan({5}, {1: .99, 5: .99})
    io, _ = _process(pages, _read(1, 'Dějiny české'), _supplement(5, 'Mapa k Dějinám českým'))
    [book] = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    assert book.hierarchy == HierarchyType.MONOGRAPH and book.title[0].text == 'Dějiny české'
    assert supplement.parent_id == book.id and supplement.title[0].text == 'Mapa k Dějinám českým'
    assert _parents(io) == [book.id] * 5 + [supplement.id] * 3
    assert [p.pageIndex for p in _of(io, MetakatPage)] == [1, 2, 3, 4, 5, 1, 2, 3]


def test_a_supplement_left_in_its_books_document_is_split_off_at_its_opening():
    pages = _scan((), {1: .99, 20: .99}, count=30)
    pages[19].pageType = (PageType.FRONT_COVER, .9)
    io, _ = _process(pages, _read(1, 'Zeměpis'), _supplement(20, 'Atlas k Zeměpisu'))
    [book] = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    assert _parents(io) == [book.id] * 19 + [supplement.id] * 11


def test_two_supplements_with_different_titles_are_two_however_close():
    pages = _scan((), {1: .99, 20: .99, 24: .99}, count=30)
    io, _ = _process(pages, _read(1, 'Zeměpis'), _supplement(20, 'Mapa Čech'), _supplement(24, 'Mapa Moravy'))
    [book] = _of(io, MetakatVolume)
    bohemia, moravia = _of(io, MetakatSupplement)
    assert _parents(io) == [book.id] * 20 + [bohemia.id] * 4 + [moravia.id] * 6
    assert {bohemia.parent_id, moravia.parent_id} == {book.id}


def test_a_supplement_of_a_part_stands_under_the_part_and_is_no_part_of_the_work():
    pages = _scan({4, 6}, {1: .99, 4: .99, 7: .99}, count=10)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _supplement(4, 'Mapy k dílu prvnímu'),
                     _read(7, 'Dějiny', part='Díl 2'))
    [title] = _of(io, MetakatTitle)
    first, second = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    assert [first.hierarchy, second.hierarchy] == [HierarchyType.MULTIPART] * 2
    assert {first.parent_id, second.parent_id} == {title.id} and supplement.parent_id == first.id
    assert title.title[0].text == 'Dějiny'


def test_a_supplement_scanned_before_its_book_stands_under_the_book_after_it():
    pages = _scan({3}, {0: .99, 3: .99})
    io, _ = _process(pages, _supplement(0, 'Obrazová příloha'), _read(3, 'Kytice'))
    [book] = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    assert supplement.parent_id == book.id


def _numbered(pages, numbers, supplied=()):
    """Print `numbers` {batch index: text} on the pages; the `supplied` ones as NDK labels, without geometry."""
    boxes = {}
    for index, text in numbers.items():
        pages[index].pageNumber = _v(text, .9)
        if index not in supplied:
            boxes[pages[index].pageNumber.id] = (1., 1., 10., 10.)
    return boxes


def _bound_in_map(numbers, supplied=()):
    # A book of 30 scans numbered from scan 2, a map bound in at scans 20-23.
    pages = _scan((), {1: .99, 20: .99}, count=30)
    boxes = _numbered(pages, numbers, supplied)
    io, _ = _process(pages, _read(1, 'Dějiny okresu'), _supplement(20, 'Mapa okresu'), detection_to_bbox=boxes)
    [book] = _of(io, MetakatVolume)
    [supplement] = _of(io, MetakatSupplement)
    return io, book, supplement


def test_a_supplement_bound_into_its_book_ends_where_the_books_numbering_resumes():
    io, book, supplement = _bound_in_map({**{i: str(i - 1) for i in range(2, 20)},
                                          **{i: str(i - 5) for i in range(24, 30)}})
    assert _parents(io) == [book.id] * 20 + [supplement.id] * 4 + [book.id] * 6
    assert [p.pageIndex for p in _of(io, MetakatPage)] == [*range(1, 21), 1, 2, 3, 4, *range(21, 27)]


@pytest.mark.parametrize("numbers, supplied", [
    # The supplement's own pagination does not continue the book's.
    ({**{i: str(i - 1) for i in range(2, 20)}, **{i: str(i - 20) for i in range(21, 30)}}, ()),
    # A label the NDK pagination supplied is no number printed.
    ({**{i: str(i - 1) for i in range(2, 20)}, 24: "19"}, (24,)),
    # Beyond reach: more pages than scans since the book's last number.
    ({**{i: str(i - 1) for i in range(2, 20)}, 24: "40"}, ()),
    # In another numeral system.
    ({**{i: str(i - 1) for i in range(2, 20)}, 24: "xix"}, ()),
])
def test_a_supplement_keeps_the_pages_after_it_unless_the_books_printed_numbering_resumes(numbers, supplied):
    io, book, supplement = _bound_in_map(numbers, supplied)
    assert _parents(io) == [book.id] * 20 + [supplement.id] * 10


def test_a_scan_of_only_a_supplement_has_no_book_for_it_and_is_a_volume():
    io, _ = _process(_scan((), {1: .99}), _supplement(1, 'Atlas'))
    [volume] = _of(io, MetakatVolume)
    assert volume.title[0].text == 'Atlas' and not _of(io, MetakatSupplement)


@pytest.mark.parametrize('types, start', [
    # back cover of part 1, then part 2's front cover, end paper, blank, title page
    ({11: PageType.BACK_COVER, 12: PageType.FRONT_COVER, 13: PageType.FRONT_END_PAPER, 14: PageType.BLANK}, 12),
    # a blank before the earliest opening page may close part 1, so stays there
    ({12: PageType.BLANK, 13: PageType.FRONTISPIECE, 14: PageType.BLANK}, 13),
    # no opening page: the title page starts
    ({14: PageType.BLANK}, 15),
    ({}, 15),
])
def test_a_second_part_starts_on_the_first_page_of_its_opening(types, start):
    pages = _scan((), {1: .99, 15: .99}, count=30)
    for index, kind in types.items():
        pages[index].pageType = (kind, .9)
    io, _ = _process(pages, _read(1, 'Dějiny', part='Díl 1'), _read(15, 'Dějiny', part='Díl 2'))
    parts = _of(io, MetakatVolume)
    assert _parents(io) == [parts[0].id] * start + [parts[1].id] * (30 - start)
    starting = sorted((p for p in _of(io, MetakatPage) if p.startsDocument and p.startsDocument.val),
                      key=lambda p: p.batch_index)
    assert [p.batch_index for p in starting] == [0, start]
