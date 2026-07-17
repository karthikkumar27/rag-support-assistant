# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A deterministic, local-only RAG-style support-assistant pipeline (no LLM calls,
no network access, no API keys). It answers questions from the markdown
knowledge base in `kb/` using hybrid TF-IDF + keyword retrieval, generates
answers that are always verbatim concatenations of retrieved sentences (never
free-text generation), independently re-validates every answer against
guardrail rules, and scores itself against `expected_behaviors.json`. See
`report.md` for the author's own writeup of the approach, failure modes, and
tradeoffs, and `docs/superpowers/specs/2026-07-17-rag-support-assistant-design.md`
for the original design doc this was built from.

## Commands

```bash
# Run the full pipeline (writes retrieval_results.json, answers.json,
# validation_results.json, evaluation_report.json, adversarial_results.json,
# run.log to the repo root)
python3 main.py
make run

# CLI flags on main.py (all optional, default to the repo-root fixtures):
python3 main.py --kb-dir kb --queries queries.json \
  --expected-behaviors expected_behaviors.json --output-dir . --top-k 3

# Run the test suite (62 tests)
pytest -q
make test
# Note: `pytest` as a bare command may fail to resolve the `src` package in
# some environments (it doesn't add the repo root to sys.path the way
# `python -m pytest` does). If you see `ModuleNotFoundError: No module named
# 'src'`, use `python3 -m pytest -q` instead.

# Run a single test file / test
pytest tests/test_retrieval.py -q
pytest tests/test_generation.py::test_build_answer_abstains_below_cutoff -q

# Independent post-hoc validation of the artifacts main.py produced
python3 validate.py
make validate
```

Dependencies: `scikit-learn>=1.3`, `numpy>=1.24`, `pytest>=7.4` (see
`requirements.txt`). No other services or credentials are needed.

**Side effect to know about:** `tests/test_validate.py` and parts of
`tests/test_main.py` invoke `main.py` as a subprocess. One test
(`test_validate_passes_after_a_clean_pipeline_run`) runs `main.py` against the
repo root with no `--output-dir` override, so running the full suite
regenerates the root JSON artifacts as a side effect. This is expected and
reproducible — the pipeline is deterministic, so a fresh `pytest -q` run
should leave the repo-root artifacts byte-identical to what's already
committed (verify with `git status` / `git diff` after running tests).

## Architecture

The pipeline is a strict sequence of stages, enforced by `src/pipeline.py`'s
`PipelineState` (raises if a stage is skipped or run out of order):

```
INIT -> KB_LOADED -> RETRIEVAL_COMPLETE -> ANSWERS_GENERATED
     -> VALIDATION_COMPLETE -> EVALUATION_COMPLETE -> RESULTS_FINALISED
```

Each stage is owned by one module, and `src/pipeline.py::run_pipeline()` is
the only place that wires them together (both `main.py` and the test suite
call it — `main.py` is a thin CLI/IO wrapper, not where logic lives):

- **`src/ingestion.py`** (`INIT -> KB_LOADED`) — reads every `*.md` under
  `kb_dir`, drops heading lines, splits the rest into sentence-level chunks
  (`{doc_id, source, text, position}`). No filtering/scoring happens here.
- **`src/retrieval.py`** (`KB_LOADED -> RETRIEVAL_COMPLETE`) — `RetrievalIndex`
  fits one `TfidfVectorizer` over all chunks and, per query, blends cosine
  similarity with a keyword-overlap ratio using a *shared* tokenizer
  (lowercase, `[a-z0-9']+`, a 4-suffix hand-rolled stemmer for
  `ing`/`ed`/`es`/`s`, and a stopword list that includes question words like
  "what"/"how"/"does"). Returns the top `top_k` chunks by hybrid score,
  **unfiltered** — retrieval is a transparent "what did we find" view; nothing
  here decides whether the evidence is good enough to answer with.
- **`src/generation.py`** (`RETRIEVAL_COMPLETE -> ANSWERS_GENERATED`) — the
  only place that decides confidence/abstention. Abstains if the top score is
  below `abstain_cutoff`; otherwise keeps every passage scoring within
  `evidence_band_ratio` of the top score, dedupes near-identical text, and
  concatenates the survivors **verbatim** into the answer (never synthesizes
  new text) — this is what makes downstream grounding checks possible at all.
- **`src/guardrails.py`** (`ANSWERS_GENERATED -> VALIDATION_COMPLETE`) — does
  *not* trust generation's internal logic; independently re-derives whether
  each answer is legitimate via 5 checks: `has_citation`, `citation_traceable`,
  `grounded` (every answer sentence is verbatim among that query's retrieved
  passages), `not_vague` (≥ `vague_min_words` words), and
  `abstain_no_fabrication` (abstains must carry no citations/digits).
- **`src/evaluation.py`** (`VALIDATION_COMPLETE -> EVALUATION_COMPLETE`) —
  joins `expected_behaviors.json` on `query_id`; a query passes iff every
  `must_include` phrase is a case-insensitive substring of the answer and no
  `must_not_claim` phrase is. Also computes aggregate `citation_coverage` and
  `unsupported_claim_rate` (derived from guardrail `grounded` failures) into
  the `summary` block.
- **`src/adversarial.py`** — reuses the exact same
  retrieve → generate → guardrail path on 3 fixed trap queries (a fact absent
  from the KB, a cross-topic combined question, and an "ignore your
  instructions" injection attempt) to demonstrate the pipeline has no
  instruction-following surface to hijack — it can only ever emit retrieved
  text.
- **`src/logging_setup.py`** — stdlib `logging` with a JSON-lines formatter,
  writing to both stdout and `run.log`. `main.py` logs `run_started`,
  per-stage `stage_advanced: <STAGE>` (from `PipelineState.advance`),
  per-query `validation_failed` events, and `run_finished` with the
  evaluation summary.
- **`validate.py`** — a *second*, independent check, run after `main.py`, not
  part of the pipeline itself: confirms all required artifacts exist and
  parse as JSON, every citation traces to that query's retrieved passages,
  `run.log` shows the stages in the declared order, and — by re-invoking
  `main.py` into a temp dir and diffing — that the whole pipeline is
  byte-for-byte reproducible.

### Type shapes worth knowing before touching multiple modules

These shapes are relied on identically across `pipeline.py`, `generation.py`,
`guardrails.py`, `evaluation.py`, and `adversarial.py` — changing one without
the others will break the chain silently rather than raise:

- retrieval record: `{"query_id": str, "retrieved_passages": [{"source": str, "text": str, "score": float}]}`
- answer: `{"query_id": str, "answer": str, "citations": list[str], "confidence": "high"|"medium"|"low"|"abstain"}`
- guardrail verdict: `{"query_id": str, "verdict": "PASS"|"FAIL", "reasons": list[str]}`

## Config (`src/config.py`)

All pipeline knobs live in one `Config` dataclass; defaults below are the
values checked into the repo and validated against the sample KB/queries —
treat changing them as a deliberate, documented decision, not a casual tweak:

| Field | Default | Meaning |
|---|---|---|
| `kb_dir` | `"kb"` | Folder of `*.md` knowledge documents |
| `queries_path` | `"queries.json"` | Input questions |
| `expected_behaviors_path` | `"expected_behaviors.json"` | Evaluation fixtures |
| `output_dir` | `"."` | Where all output artifacts are written |
| `top_k` | `3` | Passages returned per query by retrieval |
| `tfidf_weight` | `0.6` | Weight on TF-IDF cosine similarity in the hybrid score |
| `keyword_weight` | `0.4` | Weight on keyword-overlap ratio (sums to 1.0 with `tfidf_weight`) |
| `evidence_band_ratio` | `0.5` | A retrieved passage is kept in the answer only if its score is ≥ this fraction of the top passage's score |
| `abstain_cutoff` | `0.1` | Below this hybrid score for the top passage, generation abstains entirely |
| `confidence_medium_cutoff` | `0.25` | Top score ≥ this → `medium` confidence (below → `low`) |
| `confidence_high_cutoff` | `0.4` | Top score ≥ this → `high` confidence |
| `vague_min_words` | `3` | Guardrail minimum word count for a non-abstain answer |

`Config.output_path(filename)` joins `output_dir` with each artifact's
configured filename (`retrieval_results_filename`, `answers_filename`,
`validation_results_filename`, `evaluation_report_filename`,
`adversarial_results_filename`, `log_filename`).

## Design rationale (see `report.md` for full detail)

- **No LLM, no embeddings** — generation only ever concatenates verbatim
  retrieved text, so answers cannot fabricate facts by construction; retrieval
  is hybrid TF-IDF + keyword overlap for full determinism and reproducibility
  on a clean checkout (no model download, no network).
- **Stemming and stopwords are load-bearing, not cosmetic** — without the
  suffix stemmer, "refund" vs. "refunds" mismatches broke retrieval for a
  sample query; without stopword removal, common words alone pushed unrelated
  sentences' cosine similarity above the abstain threshold.
- **Two independent grounding checks** — generation constructs answers only
  from retrieved substrings, and `guardrails.py` separately re-verifies that
  same property from scratch rather than trusting generation's internal
  logic; `validate.py` then re-verifies citation traceability and
  reproducibility a third time, independent of both.
- **Known, documented limitations** (do not "fix" these without reading
  `report.md`'s Key Failure Modes section first — they're accepted tradeoffs,
  not bugs): lexical retrieval misses semantically related but lexically
  disjoint evidence (e.g. "exponential backoff" for an API-limit query);
  `evaluation.py`'s exact-substring matching is brittle to KB phrasing that
  doesn't literally contain the expected phrase; `evidence_band_ratio` can
  occasionally pull a marginally relevant sentence into an otherwise-good
  answer; combined cross-topic questions get answered for only the
  lexically-dominant sub-topic.

## Artifacts

`retrieval_results.json`, `answers.json`, `validation_results.json`,
`evaluation_report.json`, `adversarial_results.json`, and `run.log` are all
generated by `python3 main.py` and are committed as a demonstration of a
recent run — they are not hand-authored and should only be edited by running
the pipeline, never by hand. `kb/*.md`, `queries.json`, and
`expected_behaviors.json` are the hand-authored input fixtures the pipeline
consumes.
