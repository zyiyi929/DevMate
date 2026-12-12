
from pathlib import Path

from langchain_community.document_loaders import TextLoader

from rag import DOCUMENTS_DIR


def load_markdown(file_path):
    """
    加载 Markdown 文档。

    参数：
        file_path：Markdown 文件路径

    返回：
        LangChain Document 文档对象列表
    """
    #处理文件路径
    path = Path(file_path)

    #检查文件是否存在
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path}")
    
    loader = TextLoader(
        str(path),
        encoding="utf-8"
    )

    documents = loader.load()

    return documents


# 知识库支持的文件类型
SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents_from_dir(directory=None):
    """
    加载目录下全部支持类型的文档（不再是单篇硬编码）。

    参数：
        directory：文档目录，默认 data/documents

    返回：
        合并后的 Document 列表，每篇文档的 metadata 保留各自来源路径
    """

    target = Path(directory) if directory else DOCUMENTS_DIR

    if not target.exists():
        raise FileNotFoundError(f"文档目录不存在：{target}")

    files = sorted(
        item for item in target.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES
    )

    if not files:
        raise FileNotFoundError(f"目录内没有可加载的文档：{target}")

    documents = []

    for file_path in files:
        documents.extend(load_markdown(file_path))

    return documents


if __name__ == "__main__":
    docs = load_documents_from_dir()

    print(f"成功加载 {len(docs)} 份文档！")

    for doc in docs:
        print(f" - {Path(doc.metadata.get('source', '')).name}：{len(doc.page_content)} 字符")
