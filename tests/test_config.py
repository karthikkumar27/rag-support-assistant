from src.config import Config


def test_config_defaults():
    config = Config()
    assert config.kb_dir == "kb"
    assert config.queries_path == "queries.json"
    assert config.expected_behaviors_path == "expected_behaviors.json"
    assert config.output_dir == "."
    assert config.top_k == 3
    assert config.tfidf_weight == 0.6
    assert config.keyword_weight == 0.4
    assert config.evidence_band_ratio == 0.5
    assert config.abstain_cutoff == 0.1
    assert config.confidence_medium_cutoff == 0.25
    assert config.confidence_high_cutoff == 0.4
    assert config.vague_min_words == 3


def test_config_output_path_joins_output_dir():
    config = Config(output_dir="build")
    assert config.output_path("answers.json") == "build/answers.json"


def test_config_output_path_with_default_output_dir():
    config = Config()
    assert config.output_path("answers.json") == "./answers.json"
