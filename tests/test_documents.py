from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.chunking import make_chunks, windows
from app.ingestion import CollectionError, load_documents
from app.records import Section
from app.vector_store import StoreError, VectorStore


def test_empty_and_missing(tmp_path):
    with pytest.raises(CollectionError, match="does not exist"):
        load_documents(tmp_path / "absent")
    with pytest.raises(CollectionError, match="No usable"):
        load_documents(tmp_path)


def test_text_markdown_and_errors(tmp_path):
    (tmp_path / "a.txt").write_text("One\n\nTwo", encoding="utf-8")
    (tmp_path / "b.md").write_text("---\npolicy_category: expenses\n---\n# Meals\nUse receipts.\n## Limit\n24 euros.", encoding="utf-8")
    (tmp_path / "c.txt").write_bytes(b"\xff")
    (tmp_path / "blank.txt").touch()
    sections, errors = load_documents(tmp_path)
    assert len(errors) == 2
    assert sections[0].text == "One\n\nTwo"
    assert [s.section_title for s in sections[1:]] == ["Meals", "Limit"]
    assert sections[-1].policy_category == "expenses"
    assert sections[0].policy_category is None
    assert sections[1].document_id == sections[2].document_id


def test_pdf_page_references(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    page = writer.add_blank_page(100, 100)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 10 Tf 10 40 Td (Policy clause) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(tmp_path / "policy.pdf")
    sections, issues = load_documents(tmp_path)
    assert len(issues) == 1 and "page 1" in issues[0]
    assert sections[0].text == "Policy clause"
    assert sections[0].page_number == 2


@pytest.mark.parametrize("size,overlap", [(0, 0), (2, -1), (2, 2), (2, 3)])
def test_invalid_window(size, overlap):
    with pytest.raises(ValueError):
        list(windows("policy", len, size, overlap))


def chunks():
    section = Section(document_id="doc", source="a.txt", filename="a.txt", file_type="txt",
                      text="Rule one.\n\nException two.")
    return make_chunks([section, section], len, 16, 3)


def test_chunk_stability_and_bounds():
    result = chunks()
    assert [c.chunk_id for c in result] == [c.chunk_id for c in chunks()]
    assert len(result) == len({c.chunk_id for c in result}) == 2
    assert all(len(c.text) <= 16 and c.source == "a.txt" for c in result)
    assert "Exception two." in [c.text for c in result]
    assert list(windows("", len, 2, 0)) == []


def test_snapshot_roundtrip(tmp_path):
    index = VectorStore(chunks(), np.eye(2))
    path = tmp_path / "index.npz"
    index.save(path, "signature")
    restored = VectorStore.load(path, "signature")
    assert restored.chunks == index.chunks
    assert restored.search(np.array([[0, 1]]), 5) == [(1, 1.0), (0, 0.0)]
    with pytest.raises(StoreError, match="Stale"):
        VectorStore.load(path, "different-model")
    with pytest.raises(StoreError):
        restored.search(np.ones((1, 3)), 1)
    with pytest.raises(StoreError):
        VectorStore([], np.zeros((0, 2)))


@pytest.mark.parametrize("fence", ["````", "~~~~"])
def test_markdown_fenced_examples_preserve_section_metadata(tmp_path, fence):
    text = (
        "# Setup for C#\n"
        f"{fence}python\n"
        "# Not a policy heading\n"
        f"{fence[:3]}\n"
        "## Still not a heading\n"
        f"{fence}\n"
        "## Actual heading ###\n"
        "Use verified settings."
    )
    (tmp_path / "policy.md").write_text(text, encoding="utf-8")
    sections, issues = load_documents(tmp_path)
    assert not issues
    assert [section.section_title for section in sections] == ["Setup for C#", "Actual heading"]
    assert "## Still not a heading" in sections[0].text
    assert sections[1].text.endswith("Use verified settings.")

@pytest.mark.parametrize("malformed", [None, [], {"version": 1, "chunks": None}])
def test_invalid_archive_metadata_is_rejected(tmp_path, malformed):
    path = tmp_path / "index.npz"
    np.savez(path, metadata=np.frombuffer(json.dumps(malformed).encode(), dtype=np.uint8),
             vectors=np.eye(2))
    with pytest.raises(StoreError, match="Invalid index metadata"):
        VectorStore.load(path, "signature")


def test_wrong_archive_type_is_rejected(tmp_path):
    path = tmp_path / "index.npz"
    with path.open("wb") as handle:
        np.save(handle, np.eye(2))
    with pytest.raises(StoreError, match="Invalid index archive"):
        VectorStore.load(path, "signature")


def test_index_rebuilt_after_metadata_corruption(tmp_path):
    from app.config import Settings
    from app.indexing import prepare_index

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text("Meals require a receipt.", encoding="utf-8")
    storage = tmp_path / "index"
    storage.mkdir()
    np.savez(storage / "index.npz", metadata=np.frombuffer(b"null", dtype=np.uint8),
             vectors=np.eye(2))
    encoder = SimpleNamespace(name="fixture", dimension=2, max_length=100,
                              passage_tokens=len,
                              passages=lambda texts: np.array([[1., 0.]] * len(texts)))
    store, issues = prepare_index(Settings(documents=docs, storage=storage), encoder)
    assert not issues
    assert len(store.chunks) == 1
    assert store.chunks[0].text == "Meals require a receipt."
