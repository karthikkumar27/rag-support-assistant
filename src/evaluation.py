def evaluate(answers: list[dict], validation_results: list[dict], expected_behaviors: list[dict]) -> dict:
    answers_by_id = {a["query_id"]: a for a in answers}

    expectation_results = []
    for expectation in expected_behaviors:
        answer = answers_by_id.get(expectation["query_id"])
        answer_text = (answer["answer"] if answer else "").lower()

        missing = [
            phrase for phrase in expectation.get("must_include", [])
            if phrase.lower() not in answer_text
        ]
        forbidden_found = [
            phrase for phrase in expectation.get("must_not_claim", [])
            if phrase.lower() in answer_text
        ]

        expectation_results.append(
            {
                "query_id": expectation["query_id"],
                "passed": not missing and not forbidden_found,
                "missing_required_phrases": missing,
                "forbidden_phrases_found": forbidden_found,
            }
        )

    total_answers = len(answers)
    cited_count = sum(1 for a in answers if a.get("citations"))
    citation_coverage = cited_count / total_answers if total_answers else 0.0

    ungrounded_count = sum(
        1 for v in validation_results if any(r.startswith("grounded:") for r in v["reasons"])
    )
    unsupported_claim_rate = ungrounded_count / total_answers if total_answers else 0.0

    passed_count = sum(1 for r in expectation_results if r["passed"])

    return {
        "expectation_results": expectation_results,
        "summary": {
            "total_queries": total_answers,
            "total_expectations": len(expected_behaviors),
            "expectations_passed": passed_count,
            "expectations_failed": len(expectation_results) - passed_count,
            "citation_coverage": round(citation_coverage, 4),
            "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        },
    }
