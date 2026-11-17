
from pathlib import Path

# 导入前面完成的文档加载模块
from document_loader import load_markdown

# 导入前面完成的文本切分模块
from text_splitter import split_documents

# 导入 Embedding 模型创建函数
from embedding import create_embeddings

# 导入 LangChain 的 Chroma 向量数据库接口
from langchain_chroma import Chroma


def build_vector_store():
    """
    加载文档、切分文本、生成向量，
    最后将文本和向量保存到 Chroma 数据库。
    """

    # 第一步：读取原始 Markdown 文档
    file_path = "data/documents/python_basics.md"
    documents = load_markdown(file_path)

    print(f"成功加载文档数量：{len(documents)}")

    # 第二步：将文档切分成较小的文本块
    chunks = split_documents(documents)

    print(f"文本切分完成，文本块数量：{len(chunks)}")

    # 第三步：创建 Embedding 模型对象
    embedding_model = create_embeddings()

    print("Embedding 模型创建成功！")

    # 第四步：指定 Chroma 数据库的本地保存目录
    persist_directory = "data/chroma_db"

    # 确保数据库保存目录存在
    Path(persist_directory).mkdir(
        parents=True,
        exist_ok=True
    )

    # 第五步：创建 Chroma 向量数据库
    # from_documents 会调用 Embedding 接口，
    # 将文本块转换为向量并保存到本地数据库
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="devmate_documents",
        persist_directory=persist_directory
    )

    print("\nChroma 向量数据库创建成功！")
    print(f"数据库保存位置：{persist_directory}")

    return vector_store


if __name__ == "__main__":

    # 执行完整的文档向量化与数据库存储流程
    vector_store = build_vector_store()

    print("\n向量数据库构建完成！")
