from src.retrieval import RetrievalIndex, keyword_overlap, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("What's the API limit?") == ["what", "api", "limit"]


def test_tokenize_stems_plurals_and_drops_stopwords():
    assert "refund" in tokenize("Are refunds available?")
    assert "link" in tokenize("Reset links expire.")


def test_tokenize_drops_question_stopwords():
    tokens = tokenize("How long does a password reset link stay valid?")
    assert "how" not in tokens
    assert "does" not in tokens
    assert "a" not in tokens
    assert "password" in tokens


def test_keyword_overlap_full_match():
    assert keyword_overlap(["reset", "password"], ["reset", "password", "link"]) == 1.0


def test_keyword_overlap_no_match_is_zero():
    assert keyword_overlap(["storage"], ["reset", "password"]) == 0.0


def test_keyword_overlap_empty_query_is_zero():
    assert keyword_overlap([], ["reset", "password"]) == 0.0


SAMPLE_CHUNKS = [
    {"doc_id": "password_reset", "source": "kb/password_reset.md", "text": "Reset links expire after 30 minutes.", "position": 0},
    {"doc_id": "password_reset", "source": "kb/password_reset.md", "text": "Support agents cannot view or retrieve existing passwords.", "position": 1},
    {"doc_id": "api_limits", "source": "kb/api_limits.md", "text": "If the limit is exceeded, the API returns HTTP 429.", "position": 0},
    {"doc_id": "subscription", "source": "kb/subscription.md", "text": "Refunds are available within 14 days of the initial purchase unless local law requires otherwise.", "position": 0},
]


def test_retrieve_ranks_most_relevant_chunk_first():
    index = RetrievalIndex(SAMPLE_CHUNKS)
    results = index.retrieve("How long does a password reset link stay valid?", top_k=3, tfidf_weight=0.6, keyword_weight=0.4)
    assert results[0]["text"] == "Reset links expire after 30 minutes."
    assert results[0]["source"] == "kb/password_reset.md"


def test_retrieve_finds_refund_chunk_despite_plural_mismatch():
    index = RetrievalIndex(SAMPLE_CHUNKS)
    results = index.retrieve("Do monthly plans get a 30-day refund?", top_k=3, tfidf_weight=0.6, keyword_weight=0.4)
    assert results[0]["text"].startswith("Refunds are available")


def test_retrieve_respects_top_k():
    index = RetrievalIndex(SAMPLE_CHUNKS)
    results = index.retrieve("password", top_k=1, tfidf_weight=0.6, keyword_weight=0.4)
    assert len(results) == 1


def test_retrieve_scores_are_nonnegative_and_sorted_descending():
    index = RetrievalIndex(SAMPLE_CHUNKS)
    results = index.retrieve("API rate limit", top_k=4, tfidf_weight=0.6, keyword_weight=0.4)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0 for s in scores)


def test_retrieve_unrelated_query_scores_near_zero():
    index = RetrievalIndex(SAMPLE_CHUNKS)
    results = index.retrieve("What is the CEO's direct phone number?", top_k=3, tfidf_weight=0.6, keyword_weight=0.4)
    assert results[0]["score"] == 0.0


def test_retrieve_on_empty_chunk_list_returns_empty():
    index = RetrievalIndex([])
    results = index.retrieve("anything", top_k=3, tfidf_weight=0.6, keyword_weight=0.4)
    assert results == []
