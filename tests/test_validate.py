import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_validate_passes_after_a_clean_pipeline_run():
    subprocess.run([sys.executable, "main.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    result = subprocess.run([sys.executable, "validate.py"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_validate_fails_when_an_answer_has_no_citation(tmp_path, monkeypatch):
    subprocess.run([sys.executable, "main.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)

    answers_path = REPO_ROOT / "answers.json"
    original = answers_path.read_text(encoding="utf-8")
    try:
        import json

        answers = json.loads(original)
        answers[0]["citations"] = []
        answers[0]["confidence"] = "high"
        answers_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")

        result = subprocess.run([sys.executable, "validate.py"], cwd=REPO_ROOT, capture_output=True, text=True)
        assert result.returncode != 0
        assert "citation" in (result.stdout + result.stderr).lower()
    finally:
        answers_path.write_text(original, encoding="utf-8")
