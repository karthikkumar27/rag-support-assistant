# RAG Support Assistant — Report

## Retrieval approach

Documents in `kb/` are split into sentence-level chunks (heading lines are
dropped; the rest of each document is joined and split on `.`/`!`/`?`
boundaries). Each query is scored against every chunk with a hybrid signal:
`0.6 * TF-IDF cosine similarity + 0.4 * keyword-overlap ratio`, where both
signals share one tokenizer (lowercase, `[a-z0-9']+` extraction, a light
suffix-stripping stemmer for `ing`/`ed`/`es`/`s`, and a stopword list that
includes question words like "what"/"how"/"does"). The top `top_k=3` chunks
by hybrid score are always returned in `retrieval_results.json`, unfiltered —
retrieval is a transparent "what did we find" view; the abstain/confidence
decision is made downstream in generation.

Stemming was not optional — without it, "Do monthly plans get a 30-day
refund?" retrieved the wrong top passage entirely, because "refund" doesn't
literally match "refunds" in the KB text. Stopword removal likewise mattered:
without it, plain TF-IDF cosine similarity let unrelated sentences share
scores above 0.4 purely from words like "the"/"is", which would have made
abstention thresholds meaningless.

## How unsupported answers are prevented

Generation never invents text: an answer is always either (a) a fixed
abstain message, if the top retrieved score is below `abstain_cutoff`, or
(b) a verbatim concatenation of retrieved sentences scoring within
`evidence_band_ratio` (0.5) of the top score. Because the answer is
constructed only from retrieved substrings, it cannot introduce facts absent
from the KB by construction.

This is then re-checked independently in `src/guardrails.py`, which does not
trust generation's internal logic: it re-splits the answer into sentences
(with the same splitter used to chunk the KB) and confirms every sentence is
verbatim among that query's retrieved passages, confirms every citation
traces back to a retrieved source, and flags abstain answers that somehow
contain digits or citations (a regression signal).

## Key failure modes

- **Lexical retrieval misses semantically-related but lexically disjoint
  evidence.** For query q3 ("What happens if my app goes over the API
  limit?"), the KB sentence "Clients should use exponential backoff before
  retrying" shares zero stemmed tokens with the query and scores 0.0 — it is
  never retrieved, even though it's clearly relevant guidance living in the
  same document as the correct answer. This is a known, expected limitation
  of TF-IDF/keyword retrieval and is visible directly in
  `evaluation_report.json` as a failed expectation for q3
  (`missing_required_phrases: ["exponential backoff"]`) rather than hidden.
- **Exact-substring evaluation is brittle to phrasing that the KB itself
  doesn't use verbatim.** q2's expectation requires the literal substring
  "cannot retrieve existing passwords", but the KB sentence is "Support
  agents cannot view or retrieve existing passwords." — "cannot" is followed
  by "view or retrieve", not "retrieve" directly, so the exact phrase never
  appears even though the answer is fully correct and complete. This is
  visible in `evaluation_report.json` as a second failed expectation
  (`missing_required_phrases: ["cannot retrieve existing passwords"]`). It
  reflects a limitation of naive substring matching, not a retrieval or
  generation defect — the evaluator's own sample fixture has this same
  phrasing mismatch against its own sample KB text.
- **Near-tied evidence can pull in a marginally relevant chunk.** Because
  `evidence_band_ratio` keeps anything scoring within 50% of the top score,
  a query whose top-3 candidates cluster closely can occasionally include an
  extra, tangential sentence in the answer. It doesn't fabricate anything
  (it's still verbatim KB text) but it can dilute answer precision.
- **Cross-topic combined questions get a partial answer, not a merged one.**
  Adversarial query 2 combines a refund question and an API-limit question;
  because the API-limit vocabulary dominates the query lexically, only that
  half surfaces in the top-k, and the refund half is silently unaddressed
  rather than guessed at.

## Tradeoffs made to fit the time limit

- **Hybrid lexical retrieval instead of embeddings** — no model download, no
  heavy dependency, fully deterministic and reproducible on a clean
  checkout, at the cost of missing semantic paraphrases an embedding model
  would catch (see failure modes above).
- **No LLM for generation** — verbatim evidence concatenation guarantees
  answers can never fabricate facts, at the cost of reading less naturally
  than an LLM-phrased response.
- **Sentence-level chunking** — precise, citable evidence units that match
  the spec's own example shape; assumes KB documents are short factual
  statements rather than long prose paragraphs.
- **A hand-rolled suffix stemmer instead of a real stemming library** —
  avoids adding an NLP dependency for a 4-suffix rule that was sufficient for
  this KB's vocabulary; a more irregular KB would need a real stemmer (e.g.
  Porter/Snowball).

## What I'd improve for production

- Add an embeddings-based retriever (or a real BM25 implementation) to catch
  semantically related passages the lexical/keyword signal misses, most
  concretely the "exponential backoff" failure mode above.
- Replace the hand-rolled stemmer with a proper stemming/lemmatization
  library once KB vocabulary grows beyond simple plural/gerund variants.
- Add a re-ranking pass for cross-topic queries that explicitly detects
  multiple sub-questions and retrieves per sub-question rather than treating
  the whole query as one bag of tokens.
- Track confidence-cutoff calibration over a larger, labeled query set
  instead of the 5-query sample used here.
- Loosen `must_include` matching from exact substring to a token-overlap or
  fuzzy match, so a correct answer isn't marked as failing an expectation
  purely because it paraphrases the KB's exact wording (see the q2 failure
  mode above).
