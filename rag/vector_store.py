
from pathlib import Path

# 统一使用基于项目根目录的包路径
from rag import CHROMA_DIR

# 导入前面完成的文档加载模块（现在支持整目录加载）
from rag.document_loader import load_documents_from_dir

# 导入前面完成的文本切分模块
from rag.text_splitter import split_documents

# 导入 Embedding 模型创建函数
from rag.embedding import create_embeddings

# 导入 LangChain 的 Chroma 向量数据库接口
from langchain_chroma import Chroma

# 默认 collection 名称
DEFAULT_COLLECTION = "devmate_documents"


def build_vector_store(
    chunk_size: int = 500,
    chunk_overlap: int = 70,
    collection_name: str = DEFAULT_COLLECTION,
    persist_directory=None,
    documents=None
):
    """
    加载文档、切分文本、生成向量，最后保存到 Chroma 数据库。

    参数：
        chunk_size / chunk_overlap：切分参数，默认 500 / 70（依据 reports/ablation.md 的消融结论）
        collection_name：collection 名称，消融实验用不同名字互不干扰
        persist_directory：数据库目录，默认 data/chroma_db
        documents：已加载的文档，默认从 data/documents 读取全部支持的文档
    """

    # 第一步：读取原始文档（默认整目录，不再只读单篇）
    if documents is None:
        documents = load_documents_from_dir()

    print(f"成功加载文档数量：{len(documents)}")

    # 第二步：将文档切分成较小的文本块
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    print(f"文本切分完成，文本块数量：{len(chunks)}（chunk_size={chunk_size}, overlap={chunk_overlap}）")

    # 第三步：创建 Embedding 模型对象
    embedding_model = create_embeddings()

    print("Embedding 模型创建成功！")

    # 第四步：指定 Chroma 数据库的本地保存目录（绝对路径，与运行目录无关）
    persist_directory = str(persist_directory or CHROMA_DIR)

    # 确保数据库保存目录存在
    Path(persist_directory).mkdir(
        parents=True,
        exist_ok=True
    )

    # 第五步：如果已经存在同名 collection，先删除再重建
    # 否则 from_documents 会把同样的文本块重复写入，检索时出现重复片段
    if Path(persist_directory).exists():
        try:
            existing_store = Chroma(
                collection_name=collection_name,
                embedding_function=embedding_model,
                persist_directory=persist_directory
            )
            existing_store.delete_collection()
            print(f"已清空旧的 {collection_name} collection，开始重建。")
        except Exception:
            # 首次构建时 collection 不存在，删除会报错，忽略即可
            pass

    # 第六步：创建 Chroma 向量数据库
    # from_documents 会调用 Embedding 接口，
    # 将文本块转换为向量并保存到本地数据库
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

    print("\nChroma 向量数据库创建成功！")
    print(f"数据库保存位置：{persist_directory}")

    return vector_store


if __name__ == "__main__":

    # 执行完整的文档向量化与数据库存储流程
    vector_store = build_vector_store()

    print("\n向量数据库构建完成！")
