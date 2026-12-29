import re
import json
from hashlib import sha256
from collections import Counter

from .records import Chunk, Section
from collections.abc import Callable, Iterator


def units(text: str, fits: Callable[[str], bool], level: int = 0) -> Iterator[str]:
    """Retain separators so joining adjacent units reconstructs the clause."""
    if not text:
        return
    if fits(text):
        yield text
        return
    boundaries = (r"(?<=\n)\s*\n", r"\n", r"(?<=[.!?;])\s+", r"\s+")
    if level < len(boundaries):
        start = 0
        for match in re.finditer(boundaries[level], text):
            yield from units(text[start:match.end()], fits, level + 1)
            start = match.end()
        yield from units(text[start:], fits, level + 1)
    elif len(text) > 1:
        mid = len(text) // 2
        yield from units(text[:mid], fits, level)
        yield from units(text[mid:], fits, level)
    else:
        raise ValueError("A single character exceeds the model token budget")


def windows(text: str, count: Callable[[str], int], size: int, overlap: int) -> Iterator[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Expected size > overlap >= 0")
    current: list[str] = []
    for part in units(text, lambda value: count(value) <= size):
        if current and count("".join(current) + part) > size:
            yield "".join(current).strip()
            while current and (count("".join(current)) > overlap or
                               count("".join(current) + part) > size):
                current.pop(0)
        current.append(part)
    if current:
        yield "".join(current).strip()

def make_chunks(sections: list[Section], count: Callable[[str], int],
                size: int, overlap: int) -> list[Chunk]:
    chunks = []
    seen = set()
    positions: Counter[str] = Counter()
    for section in sections:
        metadata = section.model_dump(exclude={"text"})
        for passage in windows(section.text, count, size, overlap):
            identity = json.dumps([metadata, passage], sort_keys=True).encode()
            if not passage or identity in seen:
                continue
            seen.add(identity)
            chunks.append(Chunk(**metadata, text=passage, position=positions[section.document_id],
                                chunk_id=sha256(identity).hexdigest()[:24]))
            positions[section.document_id] += 1
    return chunks
