# MODS

`export_mods(metakat_io, output_dir)` writes one MODS 3.8 record per title,
volume, issue, supplement, chapter, article and page of a `MetakatIO`, each to
`<uuid>.xml`. It runs inside the pipeline (`process_batch(output_mods_dir=…)`,
which the worker writes to `mods/` next to `metakat.json`) or on its own:

```
python -m metakat.io.mods.writer --metakat-json metakat.json \
    --output-dir mods [--overview metakat.mods.txt] [--no-provenance]
```

`--overview` also writes every record into one text file in the order of the
MetaKat JSON's `elements`, each under a header naming its position, type, title
or page number, and uuid, for reading side by side with the JSON. It is for
inspection only: the worker writes it, as `metakat.mods.txt`, beside
`result.zip` like the interactive PDF - never into the uploaded result - and
only when `STORE_MODS_OVERVIEW` is enabled.

## What a record holds

A record describes one unit. How units nest is not written: that stays in the
MetaKat JSON, and a record names its unit only by
`<identifier type="uuid">`. Every record is valid MODS 3.8; the tests check each
one against the Library of Congress schema.

| MetaKat | MODS |
|---|---|
| element type | `<genre>`; an article's `articleGenre` as `genre@type`; a supplement's `genre@type` is `issue_supplement` under an issue, `volume_supplement` under a periodical volume (periodical DMF), none under a monograph volume (monograph DMF) |
| `title`, `subTitle`, `partNumber`, `partName` | `<titleInfo>`; the parts in the order of their titleInfo group - a `part` group per part, its number before its name, then the `part` groups of its divisions (MODS has no tree of parts, MARC 245 repeats `$n` `$p`, so a tree is written in the printed order); a titleInfo whose `title` or `subTitle` is a `TitleValue` flagged `translated` is `type="translated"` (a parallel title, MARC 246 second indicator 1) |
| agents | `<name><namePart>` whole, with `role/roleTerm` marcrelator code: `aut`, `ill`, `pht`, `trl`, `edt`, `cmp` (composer), `rev` (reviewer), `isb` (issuingBody), `ctb` (contributor), `oth` (other); the name's `type` (personal, corporate, conference, family) as `name@type` when its values agree on one |
| `termsOfAddress`, `nameDate`, `affiliation`, `nameDescription` | `<name><namePart type="termsOfAddress">`, `<name><namePart type="date">` (life dates), `<name><affiliation>` (an institution), `<name><description>` (a position or profession, the statement an affiliation is taken from) of the name they are grouped with |
| `etal`, `etalTocPage` | a `<name>` of its own holding only `<etal>` (DMF); an internal part's TOC reading only when its own page reads none, otherwise backing it in provenance |
| internal part `authorTocPage`, `translatorTocPage`, … (every role), `termsOfAddressTocPage`, `nameDateTocPage`, `nameDescriptionTocPage` and `affiliationTocPage` | `<name>` as the agents, unless the part's own page has a name in the same role; a term of address and an affiliation follow their name |
| internal part `designationTocPage`, the TOC entry's marker as printed ("Kapitola 3.") | not written: MODS has no place for it; the normalization makes from it the title of a part printed with no other |
| internal part `titleTocPage`, `subTitleTocPage` flagged `translated` | parallel versions of the TOC title: a `<titleInfo type="translated">` each, never demoted to provenance |
| `publisher`, `publisherStatement`, `placeTerm`, `dateIssued`, `edition`, `frequency` | `<originInfo eventType="publication">`, publisher as `agent/namePart` with role `publisher`; a `publisherStatement` in the group ("nákladem vlastním") is the agent instead of the publisher it stands for, as the Czech RDA practice transcribes it in MARC 264 $b; that publisher is a `<note>` "Skutečný nakladatel: …" (MARC 500, beside the national field 928), after the statements of responsibility. A printer a `manufacturePublisherStatement` stands for is likewise a `<note>` "Skutečný tiskař: …" after it |
| distribution fields | `<originInfo eventType="distribution">`, distributor as `agent` with role `distributor`, date as `dateOther type="distribution"` |
| `copyrightDate` | `<originInfo eventType="copyright">` |
| manufacture fields | `<originInfo eventType="manufacture">`, printer as `agent` with role `manufacturer` (a `manufacturePublisherStatement` in the group instead of the printer it stands for), date as `dateOther type="manufacture"` |
| series fields | `<relatedItem type="series">`: `<titleInfo>`, `seriesIssn` as `<identifier type="issn">`, `seriesEditor` as `<name>` with role `edt`; `seriesEditorTermsOfAddress`, `seriesEditorDate`, `seriesEditorDescription` and `seriesEditorAffiliation` stay in MetaKat (the DMF maps no more of a series than MARC 490/830 give); one relatedItem per `series` group, a `<titleInfo>` per `seriesTitleInfo` group nested in it (DMF: one titleInfo per field under a common relatedItem), `type="translated"` when its `seriesName` is flagged `translated` (a parallel name) |
| `statementOfResponsibility` | `<note type="statement of responsibility">` |
| `language`, `originalLanguage` | `<language><languageTerm authority="iso639-2b">`; an original language with `objectPart="translation"` (DMF, MARC 041 `$h`) |
| `form`, `illustrativeContent` | one `<physicalDescription>`: `<form authority="marcform">`, each statement of illustrations as `<note type="physical details">` (the LoC note type for MARC 300 details) |
| `isbn`, `issn` | `<identifier type="isbn">`, `<identifier type="issn">` after the uuid |
| internal part `abstract`, else `abstractTocPage` (the TOC synopsis), `keywords` | `<abstract>`, `<subject><topic>` |
| reviewed work | `<relatedItem type="reviewOf">` |
| page runs | `<part type="pageIndex">` and `<part type="pageNumber">` with `extent/start`, `end` ; one `<part>` per `pageRange` group, an ungrouped start alone. A chapter's printed `pageReferenceTocPage` has no MODS element (the DMF's `<extent>` holds only a start and an end) |
| internal part `dateIssued` | provenance only: an internal part has no `<originInfo>` |
| page | `part@type`/`genre@type` = page type; `detail type="pageNumber"`; `detail type="pageIndex"`; side as `<note>`; `genre` is `reprePage` when `MetakatPage.representative` is set, otherwise `page` |

`email` and `hierarchy` have no MODS element and are not written yet.

### Order

A record's elements come in the order its model declares their fields, so a
MetaKat record and its MODS read in the same order, and the schema is the
only place the order is defined. `section_order()` walks the model's fields
and writes each MODS section where its first field sits; values inside a
container follow field order too.

The identity fields - `type`, `id`, `parent_id`, `hierarchy` - lead every
model but not a DMF record, so their elements take the DMF's places: `<genre>`
after `<name>`, `<identifier>` before the `<part>` elements (last if there are
none), then `<recordInfo>` and the provenance extension. Fields without a MODS
element write nothing and take no place.

The tests hold the schema order to the NDK DMF tables - titleInfo, name,
genre, originInfo (publication, manufacture, copyright), language,
physicalDescription, abstract, note, subject, relatedItem, identifier, part
(pageNumber, pageIndex), recordInfo - including the order of the leaves inside
`titleInfo` and `originInfo`. They also require every field of both bases to
name its MODS section or declare it has none, so a new field cannot be added
without deciding where it goes.

### Containers come only from groups

The code that creates values groups what it knows belongs together. A group
becomes one container, a group nested in it (`part`, `seriesTitleInfo`) the
values of one part or one inner `<titleInfo>`; every ungrouped value
gets its own. The exporter never
pairs or merges anything itself: a page run is written with an end only when a
`pageRange` group pairs them, so an ungrouped start stands alone and an
ungrouped end is not written. A container carries `lang` when its values share
one language.

### Two readings of one field

A chapter or article's opening-page title is written as the primary
`<titleInfo>`. Its TOC title, subtitle and part number are written separately
in `<titleInfo type="alternative">`, even when both sources share a JSON
titleInfo group. Each container has its own provenance assertions and source
evidence. Parallel titles retain `type="translated"`; a TOC-only title is
primary when no opening-page title exists. Other fields, such as agents and
abstracts, retain their existing opening-page preference.

See [MODS output format, issue #10](https://github.com/DCGM/MetaKat/issues/10#issuecomment-6039699177).

## Supplied values

A value marked `annotated` is authoritative, as a catalogue's is. Where a
field has annotated values, only those are written to MODS. What was read for
that field is kept in provenance, as readings behind the first annotated
value. A name's details (life dates, terms of address, description,
affiliation) go with their name. A field without an annotated value is
written as read.

## Provenance

`<extension type="metakatProvenance">` holds one `<mkp:provenance
version="1.1">`, in namespace
`https://github.com/DCGM/MetaKat/ns/provenance/1.0`, with one `assertion` per
written value:

- `target` - `#ID` of the MODS container; absent for a value that has no place
  in the record (an internal part's date). `property` - the MODS element
  holding the value; `index` - its position among such elements in the
  container. `selectedEvent` - the event whose value was written.
- `event` - `id` is the MetaKat `Value.id` (for a classification, the unit id,
  field and label); `field` is the MetaKat field. `action` is what the
  value's source did: a MetaKat run reads text (`extract`) or chooses a label
  with a classifier (`classify`), a catalogue's value is imported (`import`),
  and a person's is annotated (`annotate`). Its children
  follow the PREMIS event: when, the outcome, who. The outcome is everything
  the producer gave - the value, how sure it is, and where on the page it
  found it:
  - `eventDateTime` - when the event happened: the value read, imported or
    annotated. It comes first, as PREMIS `eventDateTime` does, and holds an
    `xs:dateTime` in UTC to the second, `2026-09-30T10:12:00Z` - the form of
    `recordCreationDate`, but fixed by this format, so it takes no `encoding`.
    It is defined but not written yet: `MetakatIO` holds no time to fill it
    from. `recordCreationDate` is when the MODS was written, not when a value
    was read;
  - `observedValue`, with `lang` when known;
  - `confidence` - a number from 0 to 1, how confident the producer is in
    the value. How it is computed is the producer's business; the format
    fixes only the range, which the MetaKat schema enforces on every
    confidence it holds. Absent when the producer gives none, as a catalogue
    does;
  - `evidence` - `page` is the page it was read on as a `urn:uuid:` URN
    (RFC 4122), and `xywh` the region as a W3C Media Fragments spatial
    dimension, `pixel:x,y,w,h`: whole pixels of the page image from its
    top-left corner, the space `MetakatIO.bbox_coordinates` declares. Media
    Fragments admits only whole pixels, so a box on half pixels is widened
    to the smallest one enclosing it. Inside it, one `altoRef` per ALTO
    element the value was read from, from `MetakatIO.detection_to_alto`:
    `element` is the ALTO element name (`TextBlock`, `TextLine`, `String`)
    and `id` its `ID` attribute, copied verbatim - producers name IDs as
    they like, so the kind of element is never read from the ID. Blocks come
    first, then lines, then words, each in reading order; a level the ALTO
    gave no IDs is absent, and a value without any has no `altoRef`. The IDs
    are unique only within the page's ALTO file, which is why they sit
    inside the evidence naming the page. `altoRef` is MetaKat's own element,
    but it maps directly onto METS: `id` is what `mets:area/@BEGIN` holds
    with `BETYPE="IDREF"`, and the page's ALTO file is its `FILEID`;
  - `source` - who produced the value; one per agent, since an event can
    have several, as PREMIS links several agents to one event. `type` is
    from the PREMIS agentType vocabulary (`software`, `person`,
    `organization`, `hardware`), `role` says what part the agent played, and
    every `software` source is identified the same way, by `name` and
    `version`. They come from the value's own source in `MetakatIO.sources`
    (see [Sources](../../README.md#sources)); a value with none gets no
    `source`:
    - a MetaKat run is two: `role="application"`, MetaKat itself (its
      version is a fixed `1.0.0` until
      [#38](https://github.com/DCGM/MetaKat/issues/38)), and `role="engine"`,
      the engine it ran, when known;
    - any other source is one, with its role (`catalogue`, `annotator`) and
      `identifier` when it has one - for ProArc, the pid of the record the
      value was imported from.

`--no-provenance` writes plain MODS without the extension.

### Versioning

The format is versioned on two levels, so a reader always knows what it is
reading:

- **Namespace - the major version.** A breaking change - an element or
  attribute renamed or removed, or its meaning changed - gets a new namespace
  (`…/provenance/2.0`). A reader that knows only 1.0 then does not mistake
  the new content for something it understands, and one reader can support
  both by recognising both namespaces.
- **`version` on `<mkp:provenance>` - the minor version.** An additive change,
  such as a new optional element, attribute or `action` value, keeps the
  namespace and raises `version`. Readers that do not know the addition skip
  it. 1.1 added the `import` and `annotate` actions, the `catalogue` and
  `annotator` roles, `identifier` on `source`, and leaving out `confidence`.

The `<mkp:provenance>` wrapper exists for this attribute: `<mods:extension>`
admits no `version` of its own, and `type="metakatProvenance"` is a label, not
a version. `PROVENANCE_NS` is set in `mapping.py`, the `version` written with
the wrapper in `writer.py`; a change to the format updates them, the tests and
this README together.

## Reading MODS

`read_mods_records(records)` in `reader.py` is the reverse of the export: it
reads catalogue records into `MetakatTitle`, `MetakatVolume`, `MetakatIssue`
and `MetakatSupplement` elements. It reads the fields where the export writes
them, through the same tables in `mapping.py`. Every value read has
`annotated: true`, no confidence, and the record's `source`. Each MODS container becomes a group, as
the export writes each group as one container.

A record comes in as a `ModsRecord` (`record.py`): the element's `id`, type,
`hierarchy` and `parent_id`, and the MODS XML. The `id` must come out of
MetaKat unchanged, because the consumer maps the result back to its own
records by it. An input turns its own format into these records:

| Input | Module | Reads |
|---|---|---|
| ProArc package (`packageInfo.json`) | `inputs/proarc.py` | `type` and the `objects` in order; parents from the order (each object under the nearest one before it, one level up) |

What reading adds to the export's mapping:

- **Both publisher forms.** The MODS 3.8 `<originInfo><agent><namePart>` and
  the older `<originInfo><publisher>` are both read. An `<originInfo>` without
  `eventType` is a publication. An agent in it whose `roleTerm` is
  `manufacturer` or `distributor` goes to that event.
- **Names.** A personal name is read as "Family, Given", as Czech catalogues
  write it. Its `date` part goes to `nameDate`. The marcrelator code decides
  the field, with `red` as an editor. An unknown code is `other`. A name with
  no role is the `author` when it is `usage="primary"`, otherwise `other`.
- **Titles.** `nonSort` is prepended to the title. Only the item's own titles
  are read: the untyped and `translated` ones, not `uniform`, `abbreviated`
  or `alternative`.
- **Dates.** A MARC-encoded `dateIssued` repeats the transcribed one, so it
  is read only when there is no other date. A start and an end then become
  one range.
- **Clean-up.** Trailing ISBD punctuation (`:`, `;`, `/`, `=`, `,`) is
  removed. Placeholders such as `[s.n.]` or `neuvedeno` are skipped: kept,
  they would outrank what MetaKat reads.
- **Not read.** Classification, subjects, locations, other identifiers and
  most notes are left out. The archive keeps them, and nothing in the
  pipeline uses them.

A record whose MODS cannot be parsed is still read as an element with its
identity and no fields.
