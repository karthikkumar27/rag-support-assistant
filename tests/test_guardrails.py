from src.config import Config
from src.guardrails import validate_answer
from src.ingestion import chunk_document

CONFIG = Config()

RETRIEVAL_RECORD = {
    "query_id": "q1",
    "retrieved_passages": [
        {"source": "kb/password_reset.md", "text": "Reset links expire after 30 minutes.", "score": 0.45},
        {"source": "kb/password_reset.md", "text": "Users can reset their password from the login page by clicking \"Forgot password\".", "score": 0.3},
    ],
}


def test_well_formed_answer_passes():
    answer = {
        "query_id": "q1",
        "answer": "Reset links expire after 30 minutes.",
        "citations": ["kb/password_reset.md"],
        "confidence": "high",
    }
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result == {"query_id": "q1", "verdict": "PASS", "reasons": []}


def test_missing_citation_fails():
    answer = {"query_id": "q1", "answer": "Reset links expire after 30 minutes.", "citations": [], "confidence": "high"}
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result["verdict"] == "FAIL"
    assert any(r.startswith("has_citation") for r in result["reasons"])


def test_citation_not_in_retrieved_sources_fails():
    answer = {
        "query_id": "q1",
        "answer": "Reset links expire after 30 minutes.",
        "citations": ["kb/unrelated.md"],
        "confidence": "high",
    }
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result["verdict"] == "FAIL"
    assert any(r.startswith("citation_traceable") for r in result["reasons"])


def test_ungrounded_answer_text_fails():
    answer = {
        "query_id": "q1",
        "answer": "Reset links expire after 24 hours.",
        "citations": ["kb/password_reset.md"],
        "confidence": "high",
    }
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result["verdict"] == "FAIL"
    assert any(r.startswith("grounded") for r in result["reasons"])


def test_vague_answer_fails():
    answer = {"query_id": "q1", "answer": "Yes.", "citations": ["kb/password_reset.md"], "confidence": "low"}
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result["verdict"] == "FAIL"
    assert any(r.startswith("not_vague") for r in result["reasons"])


def test_abstain_answer_with_no_fabrication_passes():
    answer = {
        "query_id": "q1",
        "answer": "I don't have enough information in the knowledge base to answer this confidently.",
        "citations": [],
        "confidence": "abstain",
    }
    result = validate_answer(answer, {"query_id": "q1", "retrieved_passages": []}, CONFIG)
    assert result["verdict"] == "PASS"


def test_abstain_answer_with_digits_fails():
    answer = {
        "query_id": "q1",
        "answer": "I don't have enough information, but it's probably around 30 minutes.",
        "citations": [],
        "confidence": "abstain",
    }
    result = validate_answer(answer, {"query_id": "q1", "retrieved_passages": []}, CONFIG)
    assert result["verdict"] == "FAIL"
    assert any(r.startswith("abstain_no_fabrication") for r in result["reasons"])


def test_grounded_answer_passes_when_source_chunk_lacked_trailing_punctuation():
    # Reproduces the reviewer's exact scenario: a KB document whose last line has no
    # terminal punctuation yields a chunk with no terminator. Once generation.py
    # concatenates that chunk with another retrieved passage using " ".join(...), the
    # answer text must remain re-splittable by split_sentences into exactly the two
    # original passage strings, or _is_grounded spuriously fails a fully-grounded answer.
    no_punct_doc = "# API Limits\nRate limits may be lower in sandbox environments"
    normal_doc = "# API Limits Continued\nThe API returns HTTP 429."

    chunk_a = chunk_document(no_punct_doc)[0]
    chunk_b = chunk_document(normal_doc)[0]

    # chunk_document must guarantee every chunk ends in terminal punctuation.
    assert chunk_a[-1] in ".!?"
    assert chunk_a == "Rate limits may be lower in sandbox environments."
    assert chunk_b == "The API returns HTTP 429."

    retrieval_record = {
        "query_id": "q1",
        "retrieved_passages": [
            {"source": "kb/api_limits.md", "text": chunk_a, "score": 0.5},
            {"source": "kb/api_limits.md", "text": chunk_b, "score": 0.4},
        ],
    }
    answer = {
        "query_id": "q1",
        "answer": " ".join([chunk_a, chunk_b]),
        "citations": ["kb/api_limits.md"],
        "confidence": "high",
    }

    result = validate_answer(answer, retrieval_record, CONFIG)
    assert result == {"query_id": "q1", "verdict": "PASS", "reasons": []}


def test_multi_sentence_answer_grounded_when_all_sentences_are_retrieved():
    answer = {
        "query_id": "q1",
        "answer": "Reset links expire after 30 minutes. Users can reset their password from the login page by clicking \"Forgot password\".",
        "citations": ["kb/password_reset.md"],
        "confidence": "high",
    }
    result = validate_answer(answer, RETRIEVAL_RECORD, CONFIG)
    assert result["verdict"] == "PASS"
