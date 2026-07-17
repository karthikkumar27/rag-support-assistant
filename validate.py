import json
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_ARTIFACTS = [
    "kb",
    "queries.json",
    "retrieval_results.json",
    "answers.json",
    "validation_results.json",
    "evaluation_report.json",
    "report.md",
    "adversarial_results.json",
    "main.py",
]

REQUIRED_STAGE_ORDER = [
    "INIT", "KB_LOADED", "RETRIEVAL_COMPLETE", "ANSWERS_GENERATED",
    "VALIDATION_COMPLETE", "EVALUATION_COMPLETE", "RESULTS_FINALISED",
]


def check_required_artifacts_exist(repo_root: Path) -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if not (repo_root / name).exists()]


def load_json_or_none(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError):
        return None


def check_citations(repo_root: Path) -> list[str]:
    failures = []
    answers = load_json_or_none(repo_root / "answers.json")
    retrieval_results = load_json_or_none(repo_root / "retrieval_results.json")
    if answers is None or retrieval_results is None:
        return ["answers.json or retrieval_results.json is missing/invalid JSON"]

    retrieved_sources_by_query = {
        r["query_id"]: {p["source"] for p in r["retrieved_passages"]} for r in retrieval_results
    }

    for answer in answers:
        if answer["confidence"] != "abstain" and not answer["citations"]:
            failures.append(f"{answer['query_id']}: non-abstain answer has no citation")
        for source in answer["citations"]:
            if source not in retrieved_sources_by_query.get(answer["query_id"], set()):
                failures.append(f"{answer['query_id']}: citation '{source}' does not trace to retrieved passages")

    return failures


def check_stage_order(repo_root: Path) -> list[str]:
    log_path = repo_root / "run.log"
    if not log_path.exists():
        return ["run.log is missing, cannot verify stage order"]

    stages_seen = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = record.get("message", "")
        if message.startswith("stage_advanced:"):
            stages_seen.append(message.split(":", 1)[1].strip())

    expected_tail = REQUIRED_STAGE_ORDER[1:]
    if stages_seen != expected_tail:
        return [f"stage order in run.log was {stages_seen}, expected {expected_tail}"]
    return []


def check_reproducibility(repo_root: Path) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        result = subprocess.run(
            [sys.executable, "main.py", "--output-dir", tmp_dir],
            cwd=repo_root, capture_output=True, text=True,
        )
        if result.returncode != 0:
            return [f"re-run of main.py failed: {result.stderr}"]

        failures = []
        for filename in ["retrieval_results.json", "answers.json", "evaluation_report.json"]:
            original = (repo_root / filename).read_text(encoding="utf-8")
            rerun = (Path(tmp_dir) / filename).read_text(encoding="utf-8")
            if original != rerun:
                failures.append(f"{filename} is not reproducible across runs")
        return failures


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    failures = []

    failures += [f"missing required artifact: {name}" for name in check_required_artifacts_exist(repo_root)]

    json_failures = []
    for filename in ["retrieval_results.json", "answers.json", "validation_results.json", "evaluation_report.json", "adversarial_results.json"]:
        if load_json_or_none(repo_root / filename) is None:
            json_failures.append(f"{filename} is missing or not valid JSON")
    failures += json_failures

    # Citation and stage-order checks only depend on the JSON/log files they
    # read and already degrade gracefully (via load_json_or_none / a run.log
    # existence check) when their inputs are missing, so they run
    # independently of unrelated artifact gaps (e.g. a missing report.md).
    # Reproducibility re-invokes main.py as a subprocess and diffs JSON files
    # by reading them directly, which would raise on a missing/invalid file,
    # so it only runs once the JSON artifacts it depends on are confirmed valid.
    failures += check_citations(repo_root)
    failures += check_stage_order(repo_root)
    if not json_failures:
        failures += check_reproducibility(repo_root)

    if failures:
        print("VALIDATION FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("VALIDATION PASSED: all artifacts present, valid, cited, ordered, and reproducible.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
