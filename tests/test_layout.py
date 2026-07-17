import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_kb_dir_has_only_the_three_fixture_docs():
    kb_dir = REPO_ROOT / "kb"
    md_files = sorted(p.name for p in kb_dir.glob("*.md"))
    assert md_files == ["api_limits.md", "password_reset.md", "subscription.md"]


def test_kb_files_have_no_trailing_contamination():
    kb_dir = REPO_ROOT / "kb"
    for path in kb_dir.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert "kb/" not in text.lower(), f"{path} contains a stray kb/ path reference"


def test_queries_json_is_valid_and_has_five_sample_queries():
    data = json.loads((REPO_ROOT / "queries.json").read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 5
    for item in data:
        assert set(item.keys()) == {"id", "question"}


def test_expected_behaviors_json_is_valid():
    data = json.loads((REPO_ROOT / "expected_behaviors.json").read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 3
    for item in data:
        assert "query_id" in item
        assert "must_include" in item
        assert "must_not_claim" in item
