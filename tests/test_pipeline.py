import pytest

from src.config import Config
from src.pipeline import PipelineState, Stage, StageOrderError, run_pipeline


def test_pipeline_state_starts_at_init():
    state = PipelineState()
    assert state.current == Stage.INIT


def test_pipeline_state_advances_in_order():
    state = PipelineState()
    assert state.advance() == Stage.KB_LOADED
    assert state.advance() == Stage.RETRIEVAL_COMPLETE
    assert state.advance() == Stage.ANSWERS_GENERATED
    assert state.advance() == Stage.VALIDATION_COMPLETE
    assert state.advance() == Stage.EVALUATION_COMPLETE
    assert state.advance() == Stage.RESULTS_FINALISED


def test_pipeline_state_raises_past_final_stage():
    state = PipelineState()
    for _ in range(6):
        state.advance()
    with pytest.raises(StageOrderError):
        state.advance()


QUERIES = [
    {"id": "q1", "question": "How long does a password reset link stay valid?"},
    {"id": "q2", "question": "What is the CEO's direct phone number?"},
]

EXPECTED_BEHAVIORS = [
    {"query_id": "q1", "must_include": ["30 minutes"], "must_not_claim": ["24 hours"]},
]


@pytest.fixture
def kb_dir(tmp_path):
    (tmp_path / "password_reset.md").write_text(
        "# Password reset\nReset links expire after 30 minutes.\n", encoding="utf-8"
    )
    return str(tmp_path)


def test_run_pipeline_produces_all_artifacts_in_order(kb_dir):
    config = Config(kb_dir=kb_dir)
    result = run_pipeline(config, QUERIES, EXPECTED_BEHAVIORS)

    assert result["stage_history"] == [
        "INIT", "KB_LOADED", "RETRIEVAL_COMPLETE", "ANSWERS_GENERATED",
        "VALIDATION_COMPLETE", "EVALUATION_COMPLETE", "RESULTS_FINALISED",
    ]
    assert len(result["retrieval_results"]) == 2
    assert len(result["answers"]) == 2
    assert len(result["validation_results"]) == 2
    assert result["evaluation_report"]["summary"]["total_queries"] == 2


def test_run_pipeline_grounds_answer_and_abstains_on_unrelated_query(kb_dir):
    config = Config(kb_dir=kb_dir)
    result = run_pipeline(config, QUERIES, EXPECTED_BEHAVIORS)

    answers_by_id = {a["query_id"]: a for a in result["answers"]}
    assert "30 minutes" in answers_by_id["q1"]["answer"]
    assert answers_by_id["q2"]["confidence"] == "abstain"

    validations_by_id = {v["query_id"]: v for v in result["validation_results"]}
    assert validations_by_id["q1"]["verdict"] == "PASS"
    assert validations_by_id["q2"]["verdict"] == "PASS"


def test_run_pipeline_is_deterministic(kb_dir):
    config = Config(kb_dir=kb_dir)
    first = run_pipeline(config, QUERIES, EXPECTED_BEHAVIORS)
    second = run_pipeline(config, QUERIES, EXPECTED_BEHAVIORS)
    assert first == second
