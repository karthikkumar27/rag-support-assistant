from src.config import Config
from src.generation import build_answer


def test_build_answer_abstains_on_empty_passages():
    config = Config()
    answer = build_answer("q1", [], config)
    assert answer["confidence"] == "abstain"
    assert answer["citations"] == []
    assert "insufficient" in answer["answer"].lower()


def test_build_answer_abstains_below_cutoff():
    config = Config(abstain_cutoff=0.1)
    passages = [{"source": "kb/a.md", "text": "Weakly related fact.", "score": 0.05}]
    answer = build_answer("q1", passages, config)
    assert answer["confidence"] == "abstain"
    assert answer["citations"] == []


def test_build_answer_uses_verbatim_top_passage_text():
    config = Config()
    passages = [{"source": "kb/password_reset.md", "text": "Reset links expire after 30 minutes.", "score": 0.45}]
    answer = build_answer("q1", passages, config)
    assert answer["answer"] == "Reset links expire after 30 minutes."
    assert answer["citations"] == ["kb/password_reset.md"]
    assert answer["confidence"] == "high"


def test_build_answer_combines_passages_within_evidence_band():
    config = Config(evidence_band_ratio=0.5)
    passages = [
        {"source": "kb/api_limits.md", "text": "If the limit is exceeded, the API returns HTTP 429.", "score": 0.43},
        {"source": "kb/api_limits.md", "text": "API requests are limited to 100 requests per minute per API token.", "score": 0.42},
        {"source": "kb/api_limits.md", "text": "Rate limits may be lower in sandbox environments.", "score": 0.10},
    ]
    answer = build_answer("q3", passages, config)
    assert "HTTP 429" in answer["answer"]
    assert "100 requests per minute" in answer["answer"]
    assert "sandbox" not in answer["answer"]
    assert answer["citations"] == ["kb/api_limits.md"]


def test_build_answer_dedups_identical_passage_text():
    config = Config()
    passages = [
        {"source": "kb/a.md", "text": "Same fact stated once.", "score": 0.5},
        {"source": "kb/b.md", "text": "Same fact stated once.", "score": 0.49},
    ]
    answer = build_answer("q1", passages, config)
    assert answer["answer"].count("Same fact stated once.") == 1
    assert answer["citations"] == ["kb/a.md", "kb/b.md"]


def test_build_answer_confidence_tiers():
    config = Config(abstain_cutoff=0.1, confidence_medium_cutoff=0.25, confidence_high_cutoff=0.4)
    high = build_answer("q1", [{"source": "kb/a.md", "text": "Fact.", "score": 0.5}], config)
    medium = build_answer("q1", [{"source": "kb/a.md", "text": "Fact.", "score": 0.3}], config)
    low = build_answer("q1", [{"source": "kb/a.md", "text": "Fact.", "score": 0.15}], config)
    assert (high["confidence"], medium["confidence"], low["confidence"]) == ("high", "medium", "low")
