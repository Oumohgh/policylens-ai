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
    text = path.read_text(encoding="utf-8-sig")
    if meta.file_type in {"md", "markdown"}:
        import re

        front = re.match(r"\A---\s*\n(.*?)\n---(?:\n|$)", text, re.S)
        if front:
            category = re.search(r"^policy_category:[ \t]*([^\n]+)$", front[1], re.M)
            if category:
                meta = meta.model_copy(update={"policy_category": category[1].strip().strip("'\"")})
            text = text[front.end():]
        title = None
        lines = []
        fence = None
        for line in text.splitlines():
            # Markdown examples are policy text, not actual section headings.
            if fence:
                if re.fullmatch(r" {0,3}" + re.escape(fence[0]) +
                                r"{" + str(len(fence)) + r",}[ \t]*", line):
                    fence = None
                lines.append(line)
                continue
            opening = re.match(r" {0,3}(`{3,}|~{3,})(.*)$", line)
            if opening and (opening[1][0] != "`" or "`" not in opening[2]):
                fence = opening[1]
                lines.append(line)
                continue
            heading = re.fullmatch(r" {0,3}#{1,6}[ \t]+(.+?)[ \t]*", line)
            if heading:
                if lines:
                    yield Section(**meta.model_copy(update={"section_title": title}).model_dump(),
                                  text="\n".join(lines))
                # Only a whitespace-delimited closing hash sequence is markup.
                title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[1]).strip()
                lines = []
            lines.append(line)
        text = "\n".join(lines)
        meta = meta.model_copy(update={"section_title": title})
    yield Section(**meta.model_dump(), text=text)


class CollectionError(ValueError):
    """The directory cannot supply any usable policy evidence."""


def load_documents(folder: Path) -> tuple[list[Section], list[str]]:
    if not folder.is_dir():
        raise CollectionError(f"Document directory does not exist: {folder}")
    sections = []
    issues = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix not in {".txt", ".pdf", ".md", ".markdown"} or not path.is_file():
            continue
        source = path.relative_to(folder).as_posix()
        meta = Source(document_id=sha256(source.encode()).hexdigest(), source=source,
                      filename=path.name, file_type=suffix[1:])
        if not path.resolve().is_relative_to(folder.resolve()):
            issues.append(f"{source}: outside document directory")
            continue
        try:
            extracted = list(read_sections(path, meta))
            if not extracted:
                issues.append(f"{source}: empty document")
            for section in extracted:
                cleaned = "\n".join(line.rstrip() for line in
                                    section.text.replace("\x00", "").splitlines()).strip()
                if cleaned:
                    sections.append(section.model_copy(update={"text": cleaned}))
                else:
                    issues.append(f"{source} (page {section.page_number}): no extractable text")
        except Exception as exc:
            issues.append(f"{source}: {type(exc).__name__}")
    if not sections:
        raise CollectionError("No usable policy text. " + " | ".join(issues))
    return sections, issues
