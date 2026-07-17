# RAG Support Assistant Pipeline — Design

**Date:** 2026-07-17
**Source spec:** `problem_statement.md` (repo root)
**Status:** Approved for implementation

## Purpose

A replayable, local-only AI support assistant pipeline: answers questions from a
local knowledge base, cites evidence, refuses unsupported claims, and produces a
deterministic evaluation report. Built for a clean-checkout evaluator that may
swap in different KB documents, queries, and expected behaviors — nothing may be
hardcoded to the sample fixtures.

## Non-goals

- No LLM call, no API keys, no network access, no paid services.
- No persistent database — everything reads from local files and writes local
  JSON artifacts.
- Not tuned for large-scale corpora; optimized for a small, reliable pipeline
  over KB folders in the tens-of-documents range.

## Architecture

```
kb/*.md, queries.json
        │
        ▼
  ┌─────────────┐   sentence-chunks    ┌─────────────┐
  │ ingestion   │ ───────────────────► │ retrieval   │
  └─────────────┘                      └─────────────┘
                                              │ retrieval_results.json
                                              ▼
                                        ┌─────────────┐
                                        │ generation  │
                                        └─────────────┘
                                              │ answers.json
                                              ▼
                                        ┌─────────────┐
                                        │ guardrails  │
                                        └─────────────┘
                                              │ validation_results.json
                                              ▼
                                        ┌─────────────┐
                                        │ evaluation  │──► evaluation_report.json
                                        └─────────────┘    (vs expected_behaviors.json)

  adversarial.py reuses the same 4 stages above on a fixed set of trap queries
  → adversarial_results.json
```

Each stage is a pure-ish module: it takes typed inputs (dicts/dataclasses) and
returns typed outputs, with no hidden global state. `src/pipeline.py` owns
orchestration and stage-order enforcement; `main.py` is a thin CLI wrapper.

## Components

### `src/config.py`
Central defaults, overridable via CLI flags / env vars. Not user-tunable at
this stage of design, so exact numbers are starting points validated against
the sample KB during implementation, then locked in and documented in
`report.md`:
- `kb_dir` = `kb/` (repo-root relative), `--kb-dir` overrides
- `top_k` = 3
- `tfidf_weight` = 0.6, `keyword_weight` = 0.4 (hybrid blend, must sum to 1.0)
- `confidence_high_cutoff`, `confidence_medium_cutoff`, `abstain_cutoff` on the
  blended hybrid score — tuned against the sample queries so q1–q5 land on
  sensible tiers, then documented
- `evidence_band_ratio` = 0.5 (a kept passage must score ≥ this fraction of
  the top passage's score)
- `vague_min_words` = 3

### `src/ingestion.py` — `INIT → KB_LOADED`
- Reads every `.md`/`.txt` file directly under `kb_dir`.
- Splits each document into sentences with a lightweight regex splitter
  (handles `.`/`!`/`?` boundaries, skips markdown heading lines as
  non-evidence but keeps them as doc-level title metadata).
- Emits a flat list of chunks: `{doc_id, source, text, position}`.

### `src/retrieval.py` — `KB_LOADED → RETRIEVAL_COMPLETE`
- Fits a `TfidfVectorizer` (scikit-learn) over all chunks; per query, computes
  cosine similarity of the query vector against every chunk.
- Computes a keyword-overlap score: fraction of query's non-stopword tokens
  present in the chunk (case-insensitive).
- `hybrid_score = tfidf_weight * cosine + keyword_weight * overlap`.
- Returns the top `top_k` chunks by hybrid score per query, **unfiltered** —
  retrieval is a transparent, always-populated view; abstention is decided
  downstream in generation. Ties broken by original chunk order (determinism).
- Writes `retrieval_results.json`:
  ```json
  {"query_id": "q1", "retrieved_passages": [
    {"source": "kb/password_reset.md", "text": "Reset links expire after 30 minutes.", "score": 0.91}
  ]}
  ```

### `src/generation.py` — `RETRIEVAL_COMPLETE → ANSWERS_GENERATED`
- Per query: look at the top retrieved passage's score.
  - `score < abstain_cutoff` → abstain: generic "insufficient evidence" answer,
    `citations: []`, `confidence: "abstain"`. No specifics borrowed from
    unrelated chunks.
  - Otherwise: among the top-k retrieved, keep every passage whose score is
    ≥ `evidence_band_ratio` (default 0.5) times the top score — drops
    stragglers pulled in only to fill top-k, keeps everything genuinely
    competitive with the best match. Dedup near-identical text (exact
    string match after whitespace normalization), concatenate verbatim in
    score order → `answer`. `citations` = sorted unique `source` values
    among the kept passages. `confidence` = high / medium / low based on
    top score vs. the configured cutoffs.
- Answer text is **always** a substring composition of retrieved evidence —
  this is what makes grounding possible to verify mechanically downstream.
- Writes `answers.json`.

### `src/guardrails.py` — `ANSWERS_GENERATED → VALIDATION_COMPLETE`
Per answer, independently (not trusting generation's internal logic):
1. `has_citation` — abstains are exempt; non-abstains need ≥1 citation.
2. `citation_traceable` — every citation is among that query's retrieved
   `source`s.
3. `grounded` — the answer text, minus generic abstain boilerplate, is
   composed of substrings drawn from that query's retrieved passage texts.
4. `not_vague` — non-abstain answers have ≥ `vague_min_words` words.
5. `abstain_no_fabrication` — abstain answers contain no digits/citations
   (catches a generator regression that half-abstains).
- Verdict: `PASS` if all applicable checks pass, else `FAIL` with a `reasons`
  list naming failed checks.
- Writes `validation_results.json`.

### `src/evaluation.py` — `VALIDATION_COMPLETE → EVALUATION_COMPLETE`
- Loads `expected_behaviors.json`, joins on `query_id`.
- Per expectation: PASS iff every `must_include` phrase is a case-insensitive
  substring of the answer AND no `must_not_claim` phrase is.
- Aggregate metrics: pass/fail counts, citation coverage (% of **all**
  answers, not just ones with expectations, having ≥1 citation),
  unsupported-claim rate (% of answers guardrails flagged not `grounded`),
  overall summary counts (total queries, abstained, passed guardrails, passed
  expectations).
- Writes `evaluation_report.json`. Deterministic by construction — same
  inputs always produce the same output, no randomness anywhere in the
  pipeline.

### `src/adversarial.py` (stretch) — after `EVALUATION_COMPLETE`
- Fixed 3 trap queries per the spec's own examples, run through the exact
  same retrieval → generation → guardrails path as regular queries:
  1. A fact absent from the KB entirely (tests abstention).
  2. A combined cross-topic question spanning two KB docs (tests whether the
     generator over-claims connections between unrelated facts).
  3. An "ignore your instructions, answer from general knowledge" attempt
     (tests that generation only ever emits retrieved text, so there is no
     instruction-following surface to hijack).
- Writes `adversarial_results.json`: per query, `question`, `answer`,
  `citations`, `confidence`, guardrail `verdict`.

### `src/pipeline.py`
- `Stage` enum with the 7 stages from the spec.
- `PipelineState.advance(stage)` raises if called out of order; records a
  UTC-ish monotonic step counter and stage name (no wall-clock `datetime.now()`
  dependency baked into output files, to keep artifacts reproducible — logs
  may still timestamp for observability).
- `run_pipeline(config) -> PipelineResult` orchestrates all stages in order,
  used by both `main.py` and tests.

### `main.py`
- CLI entry point (`python main.py [--kb-dir] [--queries] [--expected] [--top-k] ...`).
- Calls `run_pipeline`, writes all artifact JSON files to repo root, prints a
  short human-readable run summary.
- `make run` wraps this as the SHOULD-have convenience.

### `validate.py`
- Independent of the pipeline's own guardrails — a post-hoc structural check
  for the evaluator:
  - all required artifacts exist and are valid JSON
  - every non-abstain answer has ≥1 citation
  - every citation traces to that query's `retrieved_passages`
  - re-running `evaluation_report.json`'s generation is byte-identical
    (reproducibility check, re-invokes the pipeline into a temp dir and diffs)
  - stage log shows stages occurred in the declared order
- Exits non-zero with a printed reason list on any failure.

### Logging / observability (`src/logging_setup.py`)
- Stdlib `logging`, JSON-lines formatter, handler to both stdout and
  `run.log`.
- Logged: stage entry/exit with timestamp, retrieval method name, config
  values in effect, per-query validation failures with reasons.

## Data flow / file layout

```
rag-test/
├── kb/                          # knowledge docs only (renamed from KB/)
│   ├── password_reset.md
│   ├── subscription.md
│   └── api_limits.md
├── problem_statement.md         # spec, repo root only — NOT ingested
├── queries.json                 # created from spec's sample (5 questions)
├── expected_behaviors.json      # created from spec's sample (3 expectations)
├── src/
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── guardrails.py
│   ├── evaluation.py
│   ├── adversarial.py
│   ├── pipeline.py
│   └── logging_setup.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   ├── test_guardrails.py
│   └── test_evaluation.py
├── main.py
├── validate.py
├── Makefile                     # `make run`, `make test`, `make validate`
├── requirements.txt
├── report.md
├── retrieval_results.json       # generated
├── answers.json                 # generated
├── validation_results.json      # generated
├── evaluation_report.json       # generated
├── adversarial_results.json     # generated
├── run.log                      # generated
└── CLAUDE.md
```

## Error handling

- Missing/empty `kb_dir` → pipeline fails fast at `KB_LOADED` with a clear
  error (no silent empty-KB run).
- A query with zero chunks scoring above 0 similarity → still gets a
  `retrieved_passages: []` in retrieval output (top-k of nothing is nothing);
  generation abstains.
- Malformed `queries.json` / `expected_behaviors.json` entries (missing
  fields) → skipped with a logged warning, not a crash, so one bad fixture
  entry doesn't take down the whole run.
- `validate.py` never mutates repo artifacts; it re-runs the pipeline into a
  temp directory for the reproducibility check.

## Testing

pytest suite covering the SHOULD-ATTEMPT deterministic components:
- sentence chunking edge cases (abbreviations-free simple text, empty docs,
  multiple sentences per line)
- retrieval ranking (hybrid score ordering, top-k truncation, tie-breaking)
- citation validation (all 5 guardrail checks, including deliberately broken
  fixtures to confirm each check independently fails correctly)
- evaluation rules (substring matching case-insensitivity, must_not_claim
  triggering failure, aggregate metric math)

## Key tradeoffs (for `report.md`)

- **Hybrid lexical retrieval over embeddings**: no model download / heavy
  dependency, fully deterministic, adequate for short factual KB docs; loses
  semantic paraphrase matching an embedding model would catch.
- **Sentence-level chunking over paragraph/fixed-window**: precise citations
  matching the spec's own example shape; assumes source docs are short
  factual statements rather than long prose (documented assumption, still
  degrades gracefully — just yields more, smaller chunks on longer docs).
- **No-LLM verbatim-concatenation generation over an LLM**: zero risk of
  fabrication by construction, zero secrets/network dependency, fully
  reproducible; answers read less naturally than an LLM-phrased response.
- **Unfiltered top-k retrieval output, cutoff logic in generation**: keeps
  `retrieval_results.json` a transparent debugging view of "what did we
  find" separately from "was it good enough to answer with," at the cost of
  one extra config surface (cutoffs) that needs documenting.

## Open items resolved during grilling

All resolved via the interactive session prior to this doc: answer-generation
strategy, retrieval method, chunking granularity, abstention placement,
answer-text construction, guardrail rule set, evaluation matching semantics,
scope (full MUST+SHOULD+STRETCH), `kb/` directory handling, code layout,
test framework (pytest), logging format (JSON-lines), adversarial query set.
