from dataclasses import dataclass


@dataclass
class Config:
    kb_dir: str = "kb"
    queries_path: str = "queries.json"
    expected_behaviors_path: str = "expected_behaviors.json"
    output_dir: str = "."

    top_k: int = 3
    tfidf_weight: float = 0.6
    keyword_weight: float = 0.4
    evidence_band_ratio: float = 0.5
    abstain_cutoff: float = 0.1
    confidence_medium_cutoff: float = 0.25
    confidence_high_cutoff: float = 0.4
    vague_min_words: int = 3

    log_filename: str = "run.log"
    retrieval_results_filename: str = "retrieval_results.json"
    answers_filename: str = "answers.json"
    validation_results_filename: str = "validation_results.json"
    evaluation_report_filename: str = "evaluation_report.json"
    adversarial_results_filename: str = "adversarial_results.json"

    def output_path(self, filename: str) -> str:
        return f"{self.output_dir.rstrip('/')}/{filename}" if self.output_dir != "." else f"./{filename}"
