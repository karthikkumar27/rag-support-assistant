import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-z0-9']+")
SUFFIXES = ("ing", "ed", "es", "s")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "has", "have", "he", "how", "i", "if", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
}


def _stem(token: str) -> str:
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    raw_tokens = TOKEN_RE.findall(text.lower())
    raw_tokens = [t.replace("'", "") for t in raw_tokens]
    return [_stem(t) for t in raw_tokens if t not in STOPWORDS]


def keyword_overlap(query_tokens: list[str], chunk_tokens: list[str]) -> float:
    query_terms = set(query_tokens)
    if not query_terms:
        return 0.0
    chunk_terms = set(chunk_tokens)
    return len(query_terms & chunk_terms) / len(query_terms)


class RetrievalIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._chunk_tokens = [tokenize(c["text"]) for c in chunks]
        if chunks:
            self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
            self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])
        else:
            self.vectorizer = None
            self.matrix = None

    def retrieve(self, query: str, top_k: int, tfidf_weight: float, keyword_weight: float) -> list[dict]:
        if not self.chunks:
            return []

        query_vec = self.vectorizer.transform([query])
        cosine_scores = cosine_similarity(query_vec, self.matrix)[0]
        query_tokens = tokenize(query)

        scored = []
        for idx, chunk in enumerate(self.chunks):
            overlap = keyword_overlap(query_tokens, self._chunk_tokens[idx])
            hybrid_score = tfidf_weight * float(cosine_scores[idx]) + keyword_weight * overlap
            scored.append((hybrid_score, idx, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))

        return [
            {"source": chunk["source"], "text": chunk["text"], "score": round(score, 4)}
            for score, idx, chunk in scored[:top_k]
        ]
