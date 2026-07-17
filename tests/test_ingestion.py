from src.ingestion import chunk_document, load_kb, split_sentences


def test_split_sentences_handles_multiple_sentences():
    text = "Reset links expire after 30 minutes. Support agents cannot view passwords."
    assert split_sentences(text) == [
        "Reset links expire after 30 minutes.",
        "Support agents cannot view passwords.",
    ]


def test_split_sentences_empty_text_returns_empty_list():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_split_sentences_handles_question_and_exclamation_marks():
    text = "Is this on? Yes! It works."
    assert split_sentences(text) == ["Is this on?", "Yes!", "It works."]


def test_chunk_document_skips_heading_lines():
    text = "# Password reset\nUsers can reset their password.\nReset links expire after 30 minutes.\n"
    chunks = chunk_document(text)
    assert chunks == [
        "Users can reset their password.",
        "Reset links expire after 30 minutes.",
    ]


def test_chunk_document_joins_multiline_paragraph_before_splitting():
    text = "# Title\nFirst sentence continues\nonto the next line. Second sentence.\n"
    chunks = chunk_document(text)
    assert chunks == [
        "First sentence continues onto the next line.",
        "Second sentence.",
    ]


def test_chunk_document_empty_body_returns_empty_list():
    assert chunk_document("# Just a heading\n") == []
    assert chunk_document("") == []


def test_load_kb_returns_chunks_with_source_and_position(tmp_path):
    (tmp_path / "doc_a.md").write_text(
        "# Doc A\nFirst sentence here. Second sentence here.\n", encoding="utf-8"
    )
    (tmp_path / "doc_b.md").write_text("# Doc B\nOnly one sentence.\n", encoding="utf-8")

    chunks = load_kb(str(tmp_path))

    assert len(chunks) == 3
    doc_a_chunks = [c for c in chunks if c["doc_id"] == "doc_a"]
    assert doc_a_chunks[0]["text"] == "First sentence here."
    assert doc_a_chunks[0]["position"] == 0
    assert doc_a_chunks[0]["source"] == (tmp_path / "doc_a.md").as_posix()
    assert doc_a_chunks[1]["text"] == "Second sentence here."
    assert doc_a_chunks[1]["position"] == 1


def test_chunk_document_appends_terminal_punctuation_when_missing():
    text = "# Doc\nFirst sentence has a period.\nSecond sentence has none"
    chunks = chunk_document(text)
    assert chunks == [
        "First sentence has a period.",
        "Second sentence has none.",
    ]
    for chunk in chunks:
        assert chunk[-1] in ".!?"


def test_load_kb_ignores_non_markdown_files(tmp_path):
    (tmp_path / "doc.md").write_text("# Doc\nA sentence.\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Should be ignored for this test.\n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    chunks = load_kb(str(tmp_path))

    assert len(chunks) == 1
    assert chunks[0]["text"] == "A sentence."
