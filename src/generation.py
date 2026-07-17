from src.config import Config

ABSTAIN_MESSAGE = "I have insufficient information in the knowledge base to answer this question."


def build_answer(query_id: str, retrieved_passages: list[dict], config: Config) -> dict:
    if not retrieved_passages:
        return _abstain(query_id)

    top_score = retrieved_passages[0]["score"]
    if top_score < config.abstain_cutoff:
        return _abstain(query_id)

    threshold = config.evidence_band_ratio * top_score
    kept = [p for p in retrieved_passages if p["score"] >= threshold]

    # Collect citations from all kept passages before deduping text
    citations = sorted({p["source"] for p in kept})

    # Dedup text for answer
    deduped = _dedup(kept)
    answer_text = " ".join(p["text"] for p in deduped)
    confidence = _confidence_tier(top_score, config)

    return {
        "query_id": query_id,
        "answer": answer_text,
        "citations": citations,
        "confidence": confidence,
    }


def _abstain(query_id: str) -> dict:
    return {
        "query_id": query_id,
        "answer": ABSTAIN_MESSAGE,
        "citations": [],
        "confidence": "abstain",
    }


def _dedup(passages: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for passage in passages:
        key = " ".join(passage["text"].split()).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(passage)
    return result


def _confidence_tier(top_score: float, config: Config) -> str:
    if top_score >= config.confidence_high_cutoff:
        return "high"
    if top_score >= config.confidence_medium_cutoff:
        return "medium"
    return "low"
