import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_main_end_to_end_writes_all_artifacts(tmp_path):
    output_dir = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "main.py", "--output-dir", str(output_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    for filename in [
        "retrieval_results.json",
        "answers.json",
        "validation_results.json",
        "evaluation_report.json",
        "adversarial_results.json",
        "run.log",
    ]:
        assert (output_dir / filename).exists(), f"missing {filename}"

    answers = json.loads((output_dir / "answers.json").read_text(encoding="utf-8"))
    assert len(answers) == 5
    for answer in answers:
        assert answer["confidence"] != "abstain" or answer["citations"] == []


def test_main_is_reproducible(tmp_path):
    output_dir_a = tmp_path / "run_a"
    output_dir_b = tmp_path / "run_b"
    for output_dir in (output_dir_a, output_dir_b):
        subprocess.run(
            [sys.executable, "main.py", "--output-dir", str(output_dir)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

    for filename in ["retrieval_results.json", "answers.json", "evaluation_report.json"]:
        content_a = (output_dir_a / filename).read_text(encoding="utf-8")
        content_b = (output_dir_b / filename).read_text(encoding="utf-8")
        assert content_a == content_b, f"{filename} differs between runs"
