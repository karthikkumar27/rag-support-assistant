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
    return split_sentences(body)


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
