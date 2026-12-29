import re

# Preferred break points, strongest first: paragraph, line, sentence, word.
_BOUNDARIES = [r"\n\s*\n", r"\n", r"(?<=[.!?。！？])\s+", r"\s+"]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split into chunks of at most `size` characters, breaking at natural boundaries."""
    if not 0 <= overlap < size:
        raise ValueError("require 0 <= overlap < size")
    chunks: list[str] = []
    start, length = 0, len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            end = _best_break(text, start + size // 2, end)
        if piece := text[start:end].strip():
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        # begin the overlap on a word boundary rather than mid-word
        if match := re.compile(r"\s+").search(text, next_start, end):
            next_start = match.end()
        start = next_start
    return chunks


def _best_break(text: str, low: int, high: int) -> int:
    for pattern in _BOUNDARIES:
        matches = list(re.finditer(pattern, text[low:high]))
        if matches:
            return low + matches[-1].end()
    return high
