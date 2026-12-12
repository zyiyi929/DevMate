# tests/test_rag_offline.py
# RAG 链路的离线测试：文档加载 + 文本切分。不触发 Embedding 接口。

import pytest

from rag.document_loader import load_documents_from_dir, load_markdown
from rag.text_splitter import split_documents


@pytest.fixture
def doc_dir(tmp_path):
    (tmp_path / "a.md").write_text("# 标题 A\n\n" + "内容A。" * 60, encoding="utf-8")
    (tmp_path / "b.txt").write_text("内容B。" * 80, encoding="utf-8")
    (tmp_path / "skip.pdf").write_bytes(b"%PDF-1.4 fake")
    return tmp_path


def test_load_markdown_returns_document(tmp_path):
    path = tmp_path / "x.md"
    path.write_text("# 标题\n\n正文", encoding="utf-8")

    docs = load_markdown(path)

    assert len(docs) == 1
    assert "正文" in docs[0].page_content


def test_load_markdown_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_markdown(tmp_path / "missing.md")


def test_load_dir_only_reads_supported_suffixes(doc_dir):
    docs = load_documents_from_dir(doc_dir)

    assert len(docs) == 2
    sources = {doc.metadata["source"] for doc in docs}
    assert all(name.endswith((".md", ".txt")) for name in sources)
    assert not any(name.endswith(".pdf") for name in sources)


def test_split_respects_chunk_size(doc_dir):
    docs = load_documents_from_dir(doc_dir)

    chunks = split_documents(docs, chunk_size=100, chunk_overlap=10)

    assert len(chunks) > len(docs)
    assert max(len(chunk.page_content) for chunk in chunks) <= 100


def test_smaller_chunk_size_gives_more_chunks(doc_dir):
    docs = load_documents_from_dir(doc_dir)

    coarse = split_documents(docs, chunk_size=400, chunk_overlap=50)
    fine = split_documents(docs, chunk_size=100, chunk_overlap=10)

    assert len(fine) > len(coarse)


def test_split_keeps_source_metadata(doc_dir):
    docs = load_documents_from_dir(doc_dir)

    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)

    assert all("source" in chunk.metadata for chunk in chunks)
