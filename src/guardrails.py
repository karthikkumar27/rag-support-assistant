from src.config import Config
from src.ingestion import split_sentences


def validate_answer(answer: dict, retrieval_record: dict, config: Config) -> dict:
    reasons = []
    is_abstain = answer["confidence"] == "abstain"
    retrieved_sources = {p["source"] for p in retrieval_record["retrieved_passages"]}
    retrieved_texts = {p["text"] for p in retrieval_record["retrieved_passages"]}

    if not is_abstain and not answer["citations"]:
        reasons.append("has_citation: no citations on a non-abstain answer")

    for source in answer["citations"]:
        if source not in retrieved_sources:
            reasons.append(f"citation_traceable: '{source}' was not retrieved for this query")

    if not is_abstain and not _is_grounded(answer["answer"], retrieved_texts):
        reasons.append("grounded: answer text is not composed of retrieved evidence sentences")

    if not is_abstain and len(answer["answer"].split()) < config.vague_min_words:
        reasons.append("not_vague: answer is too short to be meaningful")

    if is_abstain and (answer["citations"] or any(ch.isdigit() for ch in answer["answer"])):
        reasons.append("abstain_no_fabrication: abstain answer contains citations or digits")

    return {
        "query_id": answer["query_id"],
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
    }


def _is_grounded(answer_text: str, retrieved_texts: set[str]) -> bool:
    for sentence in split_sentences(answer_text):
        if sentence not in retrieved_texts:
            return False
    return True
