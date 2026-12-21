"""Tests for splitting document text into passages."""

from devaccess.retrieval.chunking import MAX_CHUNK_CHARS, _is_heading, chunk_document

TEXT = (
    "TANZANIA AGRICULTURE PROJECT\n\n"
    "The project aimed to raise yields.\n\n"
    "LESSONS LEARNED\n\n"
    "Design the M&E system before appraisal.\n\n"
    "Funds were released late."
)


def test_heading_becomes_the_section_of_following_text():
    chunks = chunk_document("27420049", TEXT)
    lessons = next(c for c in chunks if "M&E" in c.text)
    assert lessons.section == "LESSONS LEARNED"
    assert "Funds were released late." in lessons.text


def test_passage_ids_are_unique_and_carry_the_doc_id():
    ids = [c.passage_id for c in chunk_document("27420049", TEXT)]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("27420049:") for i in ids)


def test_long_paragraph_is_split_to_the_size_limit():
    chunks = chunk_document("d", "word " * 1000)
    assert len(chunks) >= 4
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)


def test_numbered_capitalised_and_named_headings_are_recognised():
    for line in ["4. Lessons", "Lessons Learned", "C. OUTCOME", "KEY FACTORS"]:
        assert _is_heading(line), line


def test_sentences_and_page_numbers_are_not_headings():
    for line in ["The project closed in 2016.", "2016", ""]:
        assert not _is_heading(line), line


def test_empty_text_gives_no_chunks():
    assert chunk_document("d", "  \n\n ") == []


def test_heading_followed_by_a_single_newline_sets_the_section():
    chunks = chunk_document("d", "5. LESSONS LEARNED\nDesign the M&E system before appraisal.")
    assert len(chunks) == 1
    assert chunks[0].section == "5. LESSONS LEARNED"
    assert chunks[0].text == "Design the M&E system before appraisal."


def test_table_rows_and_codes_are_not_headings():
    for line in ["TOTAL 25.3 12.1", "N/A", "IDA-12345", "PDO", "ICR"]:
        assert not _is_heading(line), line


def test_unnumbered_sections_trailing_dots_and_annexes_are_headings():
    for line in ["2.1 Design", "Lessons Learned.", "Annex 1. Results Framework"]:
        assert _is_heading(line), line


def test_full_sentence_with_a_year_is_still_not_a_heading():
    assert not _is_heading("The project closed in 2016.")


ICR_EXCERPT = """INTERNATIONAL DEVELOPMENT ASSOCIATION
IMPLEMENTATION COMPLETION AND RESULTS REPORT

3. OUTCOME
The project development objective was substantially achieved.
Yields rose in all districts.

Total 25.3 12.1
Disbursed 24.8 11.9

4. LESSONS LEARNED
Design the M&E system before appraisal, and fund it separately.
Local governments need support to run irrigation schemes.

Annex 1. Results Framework
Indicator values are in the table below.
"""


def test_realistic_icr_excerpt_keeps_lessons_section_and_ignores_table_rows():
    chunks = chunk_document("icr", ICR_EXCERPT)
    lessons = next(c for c in chunks if "M&E" in c.text)
    assert lessons.section == "4. LESSONS LEARNED"
    assert all(not c.section.startswith("Total") for c in chunks)
    assert any("Total 25.3 12.1" in c.text for c in chunks)
