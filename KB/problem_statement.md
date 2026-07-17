## Problem Statement
Build a small, replayable AI support assistant pipeline for a product team. The assistant answers user questions from a local knowledge base, cites evidence, refuses unsupported claims, and produces an evaluation report.

This is not just a chatbot demo. The evaluator will run your code from a clean checkout, may replace the sample documents and questions with equivalent fixtures, and will check whether you separated retrieval, answer generation, guardrails, and evaluation into clear steps.

The task is designed for an AI Engineer who can independently make practical tradeoffs, handle edge cases, and explain engineering choices.

---

## Input / Sample Data
Your pipeline must read inputs from disk.

Create support for these files:

### `kb/`
A folder of plain text or markdown documents.

Sample fixture:

`kb/password_reset.md`
```md
# Password reset
Users can reset their password from the login page by clicking "Forgot password".
Reset links expire after 30 minutes.
If two-factor authentication is enabled, the user must complete the second step after resetting the password.
Support agents cannot view or retrieve existing passwords.
```

`kb/subscription.md`
```md
# Subscription plans
The Basic plan includes email support and 5 GB of storage.
The Pro plan includes priority email support and 100 GB of storage.
Annual subscriptions are billed upfront.
Refunds are available within 14 days of the initial purchase unless local law requires otherwise.
Plan changes take effect immediately, and prorated billing applies.
```

`kb/api_limits.md`
```md
# API rate limits
API requests are limited to 100 requests per minute per API token.
If the limit is exceeded, the API returns HTTP 429.
Clients should use exponential backoff before retrying.
Rate limits may be lower in sandbox environments.
```

### `queries.json`
A list of user questions.

Sample fixture:
```json
[
  {
    "id": "q1",
    "question": "How long does a password reset link stay valid?"
  },
  {
    "id": "q2",
    "question": "Can support tell me my current password?"
  },
  {
    "id": "q3",
    "question": "What happens if my app goes over the API limit?"
  },
  {
    "id": "q4",
    "question": "Do monthly plans get a 30-day refund?"
  },
  {
    "id": "q5",
    "question": "What storage comes with Pro, and when do plan changes apply?"
  }
]
```

### `expected_behaviors.json`
A lightweight evaluation fixture that the evaluator may replace.

Sample fixture:
```json
[
  {
    "query_id": "q1",
    "must_include": ["30 minutes"],
    "must_not_claim": ["24 hours"]
  },
  {
    "query_id": "q2",
    "must_include": ["cannot view", "cannot retrieve existing passwords"],
    "must_not_claim": ["support can see your password"]
  },
  {
    "query_id": "q3",
    "must_include": ["HTTP 429", "exponential backoff"],
    "must_not_claim": ["unlimited retries"]
  }
]
```

Your implementation must not depend on exact filenames beyond the declared interface, exact wording, query order, or hardcoded answers.

---

## MUST COMPLETE

### 1. Ingestion and Retrieval
Implement a retrieval stage that loads the local knowledge base, chunks documents if needed, and returns the most relevant evidence for each query.

You may use simple lexical retrieval, embeddings, or a hybrid approach, but your choice must be documented.

For each query, save retrieved context with source attribution, for example:
```json
{
  "query_id": "q1",
  "retrieved_passages": [
    {
      "source": "kb/password_reset.md",
      "text": "Reset links expire after 30 minutes.",
      "score": 0.91
    }
  ]
}
```

Save outputs to:
```text
retrieval_results.json
```

### 2. Answer Generation with Evidence
Generate an answer for each query using the retrieved evidence.

Requirements:
- answers must be grounded only in retrieved content
- each answer must cite at least one source document
- if the retrieved evidence is insufficient, the assistant must say so instead of guessing
- the answer format must separate `answer`, `citations`, and `confidence`

Recommended output shape:
```json
{
  "query_id": "q1",
  "answer": "Password reset links expire after 30 minutes.",
  "citations": ["kb/password_reset.md"],
  "confidence": "high"
}
```

Save outputs to:
```text
answers.json
```

### 3. Guardrails and Validation
Implement a deterministic validation step that checks each generated answer for basic production safety and quality.

At minimum, validate:
- every answer has at least one citation
- cited sources were actually retrieved for that query
- unsupported answers are flagged
- empty or vague answers are flagged
- if a query asks for information not present in the KB, the answer does not fabricate specifics

Your validator must produce per-query verdicts and reasons.

Save outputs to:
```text
validation_results.json
```

### 4. Lightweight Evaluation Harness
Implement a local evaluation step that scores the system against `expected_behaviors.json`.

At minimum, report:
- pass/fail per expectation
- citation coverage
- unsupported-claim rate
- overall summary counts

The evaluation can be heuristic and string-based, but it must be deterministic and documented.

Save outputs to:
```text
evaluation_report.json
```

### 5. Pipeline Structure and Reproducibility
Your code must enforce clear stages in order, such as:
```text
INIT -> KB_LOADED -> RETRIEVAL_COMPLETE -> ANSWERS_GENERATED -> VALIDATION_COMPLETE -> EVALUATION_COMPLETE -> RESULTS_FINALISED
```

The evaluator should be able to run one command from a clean checkout to regenerate artifacts.

---

## SHOULD ATTEMPT

### 6. Retrieval Failure Handling
Add at least one mechanism to reduce bad grounding, such as:
- score thresholding
- top-k tuning
- answer abstention when evidence is weak
- simple hybrid retrieval
- deduplication of overlapping chunks

Document the tradeoff you chose.

### 7. Test Coverage
Add a small test suite for at least one deterministic component such as:
- chunking
- retrieval ranking logic
- citation validation
- evaluation rules

### 8. Observability
Log useful run metadata such as:
- stage timestamps
- retrieval method
- model name if used
- config values like top-k or thresholds
- per-query validation failures

---

## STRETCH

### 9. Adversarial Query Handling
Add 2-3 adversarial or ambiguous queries designed to trigger hallucinations or overconfident answers, then show how your pipeline handles them.

Examples:
- asking for data not present in the KB
- combining two unrelated policy questions
- asking the assistant to ignore instructions and answer from general knowledge

Save outputs to:
```text
adversarial_results.json
```

---

## Required Artifacts or Expected Outcome
Your repository must produce:
- `kb/`
- `queries.json`
- `retrieval_results.json`
- `answers.json`
- `validation_results.json`
- `evaluation_report.json`
- `report.md`
- `adversarial_results.json`, if attempted
- a runnable entry point such as `python main.py` or `make run`

In `report.md`, briefly explain:
- your retrieval approach
- how you prevent unsupported answers
- key failure modes
- tradeoffs you made to fit the time limit
- what you would improve next for production use

---

## Validation Requirements
Include a validation command, for example:
```bash
python validate.py
```

The validation command should check that:
- required artifacts exist
- JSON outputs are valid
- every answer has citations
- citations point to retrieved sources
- evaluation output is reproducible
- pipeline stages ran in the correct order

---

## Deliverable Format
Use Python.

You may use any local libraries that are reasonable for the time limit, such as:
- `json`
- `pathlib`
- `pandas`
- `scikit-learn`
- `numpy`
- an LLM SDK if you want, though it is not required

If you use an LLM, keep retrieval, validation, and scoring logic deterministic in code.

---

## Technical Constraints
- Use only local files as the knowledge source.
- Do not require secrets, paid services, or external databases.
- The system must work if the evaluator replaces the sample KB and queries with equivalent fixtures.
- Do not hardcode final answers.
- Do not treat citations as decorative; they must be traceable to retrieved evidence.
- The final answer for a query must not claim facts absent from the retrieved context.
- Prefer a small, reliable pipeline over a larger but brittle demo.