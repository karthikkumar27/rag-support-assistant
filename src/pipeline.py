from enum import Enum

from src.config import Config
from src.evaluation import evaluate
from src.generation import build_answer
from src.guardrails import validate_answer
from src.ingestion import load_kb
from src.retrieval import RetrievalIndex


class Stage(Enum):
    INIT = "INIT"
    KB_LOADED = "KB_LOADED"
    RETRIEVAL_COMPLETE = "RETRIEVAL_COMPLETE"
    ANSWERS_GENERATED = "ANSWERS_GENERATED"
    VALIDATION_COMPLETE = "VALIDATION_COMPLETE"
    EVALUATION_COMPLETE = "EVALUATION_COMPLETE"
    RESULTS_FINALISED = "RESULTS_FINALISED"


STAGE_ORDER = list(Stage)


class StageOrderError(Exception):
    pass


class PipelineState:
    def __init__(self, logger=None):
        self._index = 0
        self.logger = logger
        self.history = [Stage.INIT]

    @property
    def current(self) -> Stage:
        return STAGE_ORDER[self._index]

    def advance(self) -> Stage:
        if self._index >= len(STAGE_ORDER) - 1:
            raise StageOrderError("Pipeline is already at its final stage")
        self._index += 1
        stage = STAGE_ORDER[self._index]
        self.history.append(stage)
        if self.logger:
            self.logger.info(f"stage_advanced: {stage.value}")
        return stage


def run_pipeline(config: Config, queries: list[dict], expected_behaviors: list[dict], logger=None) -> dict:
    state = PipelineState(logger=logger)

    chunks = load_kb(config.kb_dir)
    state.advance()  # KB_LOADED

    index = RetrievalIndex(chunks)
    retrieval_results = []
    for query in queries:
        passages = index.retrieve(query["question"], config.top_k, config.tfidf_weight, config.keyword_weight)
        retrieval_results.append({"query_id": query["id"], "retrieved_passages": passages})
    state.advance()  # RETRIEVAL_COMPLETE

    answers = [
        build_answer(record["query_id"], record["retrieved_passages"], config)
        for record in retrieval_results
    ]
    state.advance()  # ANSWERS_GENERATED

    retrieval_by_id = {r["query_id"]: r for r in retrieval_results}
    validation_results = [
        validate_answer(answer, retrieval_by_id[answer["query_id"]], config)
        for answer in answers
    ]
    state.advance()  # VALIDATION_COMPLETE

    evaluation_report = evaluate(answers, validation_results, expected_behaviors)
    state.advance()  # EVALUATION_COMPLETE

    state.advance()  # RESULTS_FINALISED

    return {
        "retrieval_results": retrieval_results,
        "answers": answers,
        "validation_results": validation_results,
        "evaluation_report": evaluation_report,
        "stage_history": [s.value for s in state.history],
    }
