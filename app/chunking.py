import re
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
