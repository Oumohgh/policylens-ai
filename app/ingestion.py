from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from .records import Section, Source


def read_sections(path: Path, meta: Source) -> Iterator[Section]:
    if meta.file_type == "pdf":
        from pypdf import PdfReader

        with path.open("rb") as stream:
            for number, page in enumerate(PdfReader(stream).pages, 1):
                data = meta.model_dump(exclude={"page_number"})
                yield Section(**data, page_number=number, text=page.extract_text() or "")
        return
    yield Section(**meta.model_dump(), text=path.read_text(encoding="utf-8-sig"))


def load_documents(folder: Path) -> list[Section]:
    sections = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix not in {".txt", ".pdf"} or not path.is_file():
            continue
        source = path.relative_to(folder).as_posix()
        meta = Source(document_id=sha256(source.encode()).hexdigest(), source=source,
                      filename=path.name, file_type=suffix[1:])
        sections.extend(read_sections(path, meta))
    return sections
