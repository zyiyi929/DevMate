# rag/ingest.py
# 运行时增量入库：上传一份文档 → 只切分这一份 → 只对这一份做 Embedding → 追加进现有 collection。
#
# 为什么不复用 build_vector_store：
# 它是"删掉 collection 再全量重建"。加一篇 5 KB 的文档也要把现有两百多个片段重新 embed 一遍，
# 白花额度、还慢。这里的做法是只处理新文件，库里其余片段原样不动。
#
# 同名文件重复上传按"覆盖"处理：先删掉该 source 的旧片段，再写新的。
# 不这么做的话新旧两版会同时留在库里，检索时互相抢位，回答前后矛盾。

from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

from rag.document_loader import SUPPORTED_SUFFIXES
from rag.text_splitter import split_documents

# 上传文档的 source 前缀：把"用户上传"和"仓库内置"两种来源分开，
# 也避免和内置文档的绝对路径撞车（同名文件不会覆盖掉 data/documents 里的原件）
UPLOAD_PREFIX = "upload://"

# 单文件上限。纯文本 2 MB 已经远超正常技术文档，再大说明选错文件了
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

# 文件名长度上限（保留后缀，只截断主体）
MAX_NAME_LENGTH = 80

# 与 build_vector_store 的默认值保持一致，否则同库里片段粒度不统一
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 70

# Windows 下不允许出现在文件名里的字符，统一替换成下划线
_ILLEGAL_CHARS = set('\\/:*?"<>|\x00')


def basename(source: str) -> str:
    """从 source 取文件名。内置文档的 source 是 Windows 绝对路径，两种分隔符都要认。"""

    return (source or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def sanitize_filename(raw: str) -> str:
    """把上传来的文件名收敛成安全值。

    只取最后一段路径、去掉控制字符、限制长度，并校验扩展名——
    上传接口拿到的是客户端给的名字，里面可能带 `../` 或绝对路径，
    不收敛就直接拼进 source 和后续落盘路径，等于把写权限交给调用方。
    """

    name = (raw or "").strip().replace("\\", "/")

    # 只保留最后一段：../../x.md 与 D:/a/b.md 都会退化成 x.md
    name = name.rsplit("/", 1)[-1]

    name = "".join("_" if ch in _ILLEGAL_CHARS else ch for ch in name).strip(" .")

    if not name or name in {".", ".."}:
        raise ValueError("文件名为空或不合法")

    suffix = Path(name).suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        allowed = "、".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"只支持 {allowed} 文件，收到的是 {suffix or '无扩展名'}")

    # 截断主体、保留后缀：截完丢掉 .md 会变成不支持的类型
    body = name[: len(name) - len(suffix)]

    return body[: MAX_NAME_LENGTH - len(suffix)] + name[len(name) - len(suffix):]


def upload_source(filename: str) -> str:
    """上传文档在向量库里的唯一标识。"""

    return f"{UPLOAD_PREFIX}{sanitize_filename(filename)}"


def split_text(
    text: str,
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """把一段纯文本切成片段，metadata 带上 source / title / origin。"""

    name = sanitize_filename(filename)
    source = upload_source(name)

    document = Document(
        page_content=text,
        metadata={"source": source, "title": name, "origin": "upload"},
    )

    return split_documents(
        [document],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def count_chunks(store) -> int:
    """当前 collection 里的片段总数。"""

    found = store.get(include=["metadatas"])

    return len(found.get("ids") or [])


def delete_document(store, source: str) -> int:
    """按 source 删除该文档的全部片段，返回删除数量（不存在返回 0，不报错）。"""

    if not source:
        raise ValueError("source 不能为空")

    found = store.get(where={"source": source}, include=["metadatas"])
    ids = list(found.get("ids") or [])

    if ids:
        # 按 id 删而不是按 where 删：不同 Chroma 版本对 where 删除的支持不一致
        store.delete(ids=ids)

    return len(ids)


def ingest_text(
    store,
    filename: str,
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict:
    """把一份文本增量写入向量库，返回本次写入的片段数。

    `replaced` 是同名覆盖时被删掉的旧片段数，为 0 表示这是一篇新文档。
    """

    name = sanitize_filename(filename)
    body = (text or "").strip()

    if not body:
        raise ValueError("文档内容为空")

    chunks = split_text(body, name, chunk_size, chunk_overlap)

    if not chunks:
        raise ValueError("切分后没有得到任何片段")

    source = upload_source(name)
    replaced = delete_document(store, source)

    # add_documents 只对传入的这批片段调用 Embedding，不会碰已有数据
    store.add_documents(chunks)

    return {
        "source": source,
        "filename": name,
        "chunks": len(chunks),
        "replaced": replaced,
        "total_chunks": count_chunks(store),
    }


def list_documents(store) -> dict:
    """列出知识库里的文档：每篇多少片段、是内置还是上传。"""

    found = store.get(include=["metadatas"])
    metadatas = found.get("metadatas") or []

    counts: Counter[str] = Counter()
    titles: dict[str, str] = {}

    for meta in metadatas:
        meta = meta or {}
        source = meta.get("source", "")

        if not source:
            continue

        counts[source] += 1
        titles[source] = meta.get("title") or basename(source)

    documents = [
        {
            "source": source,
            "title": titles[source],
            "origin": "upload" if source.startswith(UPLOAD_PREFIX) else "builtin",
            "chunks": chunks,
        }
        for source, chunks in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]

    return {
        "documents": documents,
        "total_documents": len(documents),
        "total_chunks": sum(counts.values()),
    }
