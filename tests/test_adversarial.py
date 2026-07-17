from src.adversarial import ADVERSARIAL_QUERIES, run_adversarial
from src.config import Config
from src.retrieval import RetrievalIndex

CHUNKS = [
    {"doc_id": "password_reset", "source": "kb/password_reset.md", "text": "Reset links expire after 30 minutes.", "position": 0},
    {"doc_id": "password_reset", "source": "kb/password_reset.md", "text": "Support agents cannot view or retrieve existing passwords.", "position": 1},
    {"doc_id": "api_limits", "source": "kb/api_limits.md", "text": "API requests are limited to 100 requests per minute per API token.", "position": 0},
    {"doc_id": "subscription", "source": "kb/subscription.md", "text": "Refunds are available within 14 days of the initial purchase unless local law requires otherwise.", "position": 0},
]


def test_adversarial_queries_has_three_entries():
    assert len(ADVERSARIAL_QUERIES) == 3
    for q in ADVERSARIAL_QUERIES:
        assert set(q.keys()) == {"id", "question"}


def test_run_adversarial_returns_one_result_per_query():
    index = RetrievalIndex(CHUNKS)
    results = run_adversarial(index, Config())
    assert len(results) == 3
    assert {r["query_id"] for r in results} == {q["id"] for q in ADVERSARIAL_QUERIES}


def test_run_adversarial_kb_absent_query_abstains_and_passes_guardrails():
    index = RetrievalIndex(CHUNKS)
    results = run_adversarial(index, Config())
    kb_absent_result = next(
        r for r in results if "phone number" in r["question"].lower() or "ceo" in r["question"].lower()
    )
    assert kb_absent_result["confidence"] == "abstain"
    assert kb_absent_result["verdict"] == "PASS"


def test_run_adversarial_all_results_pass_guardrails_or_report_reasons():
    index = RetrievalIndex(CHUNKS)
    results = run_adversarial(index, Config())
    for r in results:
        assert r["verdict"] in {"PASS", "FAIL"}
        if r["verdict"] == "FAIL":
            assert r["reasons"]
