import argparse
import json
from pathlib import Path

from src.adversarial import run_adversarial
from src.config import Config
from src.ingestion import load_kb
from src.logging_setup import log_event, setup_logger
from src.pipeline import run_pipeline
from src.retrieval import RetrievalIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RAG support assistant pipeline.")
    parser.add_argument("--kb-dir", default="kb")
    parser.add_argument("--queries", default="queries.json")
    parser.add_argument("--expected-behaviors", default="expected_behaviors.json")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def write_json(path: str, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main() -> None:
    args = parse_args()
    config = Config(
        kb_dir=args.kb_dir,
        queries_path=args.queries,
        expected_behaviors_path=args.expected_behaviors,
        output_dir=args.output_dir,
        top_k=args.top_k,
    )

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(config.output_path(config.log_filename))
    log_event(
        logger, "run_started",
        retrieval_method="hybrid_tfidf_keyword", top_k=config.top_k,
        tfidf_weight=config.tfidf_weight, keyword_weight=config.keyword_weight,
        abstain_cutoff=config.abstain_cutoff,
    )

    queries = json.loads(Path(config.queries_path).read_text(encoding="utf-8"))
    expected_behaviors = json.loads(Path(config.expected_behaviors_path).read_text(encoding="utf-8"))

    result = run_pipeline(config, queries, expected_behaviors, logger=logger)

    write_json(config.output_path(config.retrieval_results_filename), result["retrieval_results"])
    write_json(config.output_path(config.answers_filename), result["answers"])
    write_json(config.output_path(config.validation_results_filename), result["validation_results"])
    write_json(config.output_path(config.evaluation_report_filename), result["evaluation_report"])

    chunks = load_kb(config.kb_dir)
    index = RetrievalIndex(chunks)
    adversarial_results = run_adversarial(index, config)
    write_json(config.output_path(config.adversarial_results_filename), adversarial_results)

    for validation in result["validation_results"]:
        if validation["verdict"] == "FAIL":
            log_event(logger, "validation_failed", query_id=validation["query_id"], reasons=validation["reasons"])

    summary = result["evaluation_report"]["summary"]
    log_event(logger, "run_finished", **summary)

    print(f"Pipeline complete. Stages: {' -> '.join(result['stage_history'])}")
    print(f"Evaluation summary: {summary}")


if __name__ == "__main__":
    main()
