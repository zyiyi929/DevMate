
from pathlib import Path
from langchain_community.document_loaders import TextLoader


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


if __name__ == "__main__":
    file_path = "data/documents/python_basics.md"

    docs = load_markdown(file_path)

    print(f"成功加载 {len(docs)} 份文档！")
    print("\n文档内容：")
    print(docs[0].page_content)

    print("\n文档来源：")
    print(docs[0].metadata)
