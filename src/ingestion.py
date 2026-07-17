import re
from pathlib import Path

HEADING_RE = re.compile(r"^\s*#")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]


def chunk_document(text: str) -> list[str]:
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not HEADING_RE.match(line)
    ]
    body = " ".join(lines)
    sentences = split_sentences(body)
    # Guarantee every KB-derived chunk ends in terminal punctuation so that generation's
    # " ".join(...) of retrieved passages remains re-splittable by split_sentences when
    # guardrails re-verifies groundedness (see src/guardrails.py::_is_grounded). Without
    # this, a chunk without a trailing terminator merges with the next passage's text
    # during re-splitting and matches neither original passage.
    return [s if s[-1] in ".!?" else s + "." for s in sentences]


def load_kb(kb_dir: str) -> list[dict]:
    kb_path = Path(kb_dir)
    chunks = []
    for file_path in sorted(kb_path.glob("*.md")):
        text = file_path.read_text(encoding="utf-8")
        sentences = chunk_document(text)
        for position, sentence in enumerate(sentences):
            chunks.append(
                {
                    "doc_id": file_path.stem,
                    "source": file_path.as_posix(),
                    "text": sentence,
                    "position": position,
                }
            )
    return chunks
