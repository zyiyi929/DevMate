# tests/test_ingest.py
# 知识库增量入库的离线测试：假 Embedding + 临时向量库，不联网、不花额度。

import pytest

from rag import ingest

TEXT = "# 自定义异常\n\n" + "在 Python 中用 class 继承 Exception 定义异常。" * 40


# ==========================================
# 1. 入库
# ==========================================

def test_ingest_adds_chunks(vector_store):
    result = ingest.ingest_text(vector_store, "errors.md", TEXT)

    assert result["chunks"] > 1
    assert result["replaced"] == 0
    assert result["source"] == "upload://errors.md"
    assert result["total_chunks"] == ingest.count_chunks(vector_store)


def test_reupload_same_name_replaces_instead_of_duplicating(vector_store):
    first = ingest.ingest_text(vector_store, "errors.md", TEXT)
    second = ingest.ingest_text(vector_store, "errors.md", "# 新版本\n\n" + TEXT)

    # 覆盖语义：旧的被删掉，总数不应该是两份之和
    assert second["replaced"] == first["chunks"]
    assert ingest.count_chunks(vector_store) == second["chunks"]
    assert ingest.list_documents(vector_store)["total_documents"] == 1


def test_different_files_accumulate(vector_store):
    first = ingest.ingest_text(vector_store, "a.md", "内容A。" * 200)
    second = ingest.ingest_text(vector_store, "b.txt", "内容B。" * 200)

    assert second["total_chunks"] == first["chunks"] + second["chunks"]


def test_ingest_keeps_source_metadata(vector_store):
    ingest.ingest_text(vector_store, "meta.md", "内容。" * 200)

    metadatas = vector_store.get(include=["metadatas"])["metadatas"]

    assert metadatas
    assert all(meta["source"] == "upload://meta.md" for meta in metadatas)
    assert all(meta["title"] == "meta.md" for meta in metadatas)
    assert all(meta["origin"] == "upload" for meta in metadatas)


def test_ingest_rejects_blank_text(vector_store):
    with pytest.raises(ValueError):
        ingest.ingest_text(vector_store, "empty.md", "   \n  ")


# ==========================================
# 2. 列出与删除
# ==========================================

def test_list_marks_builtin_documents(vector_store):
    from langchain_core.documents import Document

    vector_store.add_documents([
        Document(
            page_content="内置文档内容",
            metadata={"source": r"D:\project\data\documents\python_basics.md"},
        )
    ])

    doc = ingest.list_documents(vector_store)["documents"][0]

    assert doc["origin"] == "builtin"
    assert doc["title"] == "python_basics.md"


def test_delete_removes_only_that_document(vector_store):
    ingest.ingest_text(vector_store, "a.md", "内容A。" * 200)
    ingest.ingest_text(vector_store, "b.md", "内容B。" * 200)

    removed = ingest.delete_document(vector_store, "upload://a.md")

    assert removed > 0
    assert [doc["title"] for doc in ingest.list_documents(vector_store)["documents"]] == ["b.md"]


def test_delete_missing_returns_zero(vector_store):
    assert ingest.delete_document(vector_store, "upload://nope.md") == 0


# ==========================================
# 3. 文件名收敛（上传接口拿到的是客户端给的名字，不能直接信）
# ==========================================

def test_sanitize_strips_path_traversal():
    assert ingest.sanitize_filename("../../etc/notes.md") == "notes.md"
    assert ingest.sanitize_filename(r"C:\tmp\notes.txt") == "notes.txt"


def test_sanitize_rejects_unsupported_suffix():
    with pytest.raises(ValueError):
        ingest.sanitize_filename("manual.pdf")


def test_sanitize_rejects_empty_name():
    with pytest.raises(ValueError):
        ingest.sanitize_filename("   ")


def test_sanitize_keeps_suffix_when_truncating():
    name = ingest.sanitize_filename("长" * 200 + ".md")

    assert len(name) <= ingest.MAX_NAME_LENGTH
    assert name.endswith(".md")
