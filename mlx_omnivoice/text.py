from __future__ import annotations

SPLIT_PUNCTUATION = set(".,;:!?。，；：！？")
CLOSING_MARKS = set("\"'）]》>」】")


def add_punctuation(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[-1] not in SPLIT_PUNCTUATION and text[-1] not in CLOSING_MARKS:
        text += "。" if any("\u4e00" <= char <= "\u9fff" for char in text) else "."
    return text


def chunk_text_punctuation(
    text: str, chunk_len: int, min_chunk_len: int | None = None
) -> list[str]:
    if not text.strip():
        return []
    sentences: list[list[str]] = []
    current: list[str] = []
    for token in list(text):
        if not current and sentences and (token in SPLIT_PUNCTUATION or token in CLOSING_MARKS):
            sentences[-1].append(token)
            continue
        current.append(token)
        if token in SPLIT_PUNCTUATION:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    chunks: list[list[str]] = []
    current_chunk: list[str] = []
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= chunk_len:
            current_chunk.extend(sentence)
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence
    if current_chunk:
        chunks.append(current_chunk)

    if min_chunk_len is None:
        return ["".join(chunk).strip() for chunk in chunks if "".join(chunk).strip()]

    merged: list[list[str]] = []
    for chunk in chunks:
        if merged and len(chunk) < min_chunk_len:
            merged[-1].extend(chunk)
        else:
            merged.append(chunk)
    return ["".join(chunk).strip() for chunk in merged if "".join(chunk).strip()]


def contains_vietnamese_tones(text: str) -> bool:
    return any(
        char in "ăâđêôơưĂÂĐÊÔƠƯ" or ord(char) > 0x00C0 and ord(char) < 0x01F0 for char in text
    )
