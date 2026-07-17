from src.evaluation import evaluate

ANSWERS = [
    {"query_id": "q1", "answer": "Reset links expire after 30 minutes.", "citations": ["kb/password_reset.md"], "confidence": "high"},
    {"query_id": "q2", "answer": "Support agents cannot view passwords and cannot retrieve existing passwords.", "citations": ["kb/password_reset.md"], "confidence": "high"},
    {"query_id": "q3", "answer": "If the limit is exceeded, the API returns HTTP 429.", "citations": ["kb/api_limits.md"], "confidence": "high"},
    {"query_id": "q4", "answer": "I don't have enough information in the knowledge base to answer this confidently.", "citations": [], "confidence": "abstain"},
]

VALIDATION_RESULTS = [
    {"query_id": "q1", "verdict": "PASS", "reasons": []},
    {"query_id": "q2", "verdict": "PASS", "reasons": []},
    {"query_id": "q3", "verdict": "PASS", "reasons": []},
    {"query_id": "q4", "verdict": "PASS", "reasons": []},
]

EXPECTED_BEHAVIORS = [
    {"query_id": "q1", "must_include": ["30 minutes"], "must_not_claim": ["24 hours"]},
    {"query_id": "q2", "must_include": ["cannot view", "cannot retrieve existing passwords"], "must_not_claim": ["support can see your password"]},
    {"query_id": "q3", "must_include": ["HTTP 429", "exponential backoff"], "must_not_claim": ["unlimited retries"]},
]


def test_expectation_passes_when_all_must_include_phrases_present():
    report = evaluate(ANSWERS, VALIDATION_RESULTS, EXPECTED_BEHAVIORS)
    q1_result = next(r for r in report["expectation_results"] if r["query_id"] == "q1")
    assert q1_result["passed"] is True
    assert q1_result["missing_required_phrases"] == []


def test_expectation_fails_when_a_must_include_phrase_is_missing():
    report = evaluate(ANSWERS, VALIDATION_RESULTS, EXPECTED_BEHAVIORS)
    q3_result = next(r for r in report["expectation_results"] if r["query_id"] == "q3")
    assert q3_result["passed"] is False
    assert q3_result["missing_required_phrases"] == ["exponential backoff"]


def test_expectation_fails_when_a_forbidden_phrase_is_present():
    answers = [{"query_id": "q1", "answer": "Reset links expire after 24 hours, not 30 minutes.", "citations": ["kb/password_reset.md"], "confidence": "high"}]
    report = evaluate(answers, VALIDATION_RESULTS, [EXPECTED_BEHAVIORS[0]])
    q1_result = report["expectation_results"][0]
    assert q1_result["passed"] is False
    assert q1_result["forbidden_phrases_found"] == ["24 hours"]


def test_matching_is_case_insensitive():
    answers = [{"query_id": "q1", "answer": "Reset links expire after 30 MINUTES.", "citations": ["kb/password_reset.md"], "confidence": "high"}]
    report = evaluate(answers, VALIDATION_RESULTS, [EXPECTED_BEHAVIORS[0]])
    assert report["expectation_results"][0]["passed"] is True


def test_summary_counts_and_citation_coverage():
    report = evaluate(ANSWERS, VALIDATION_RESULTS, EXPECTED_BEHAVIORS)
    summary = report["summary"]
    assert summary["total_queries"] == 4
    assert summary["total_expectations"] == 3
    assert summary["expectations_passed"] == 2
    assert summary["expectations_failed"] == 1
    assert summary["citation_coverage"] == 0.75


def test_unsupported_claim_rate_reflects_ungrounded_validations():
    validation_results = VALIDATION_RESULTS[:3] + [
        {"query_id": "q4", "verdict": "FAIL", "reasons": ["grounded: answer text is not composed of retrieved evidence sentences"]}
    ]
    report = evaluate(ANSWERS, validation_results, EXPECTED_BEHAVIORS)
    assert report["summary"]["unsupported_claim_rate"] == 0.25


def test_evaluate_is_deterministic_across_repeated_calls():
    first = evaluate(ANSWERS, VALIDATION_RESULTS, EXPECTED_BEHAVIORS)
    second = evaluate(ANSWERS, VALIDATION_RESULTS, EXPECTED_BEHAVIORS)
    assert first == second
