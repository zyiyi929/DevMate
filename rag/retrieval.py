
from rag.embedding import create_embeddings
from langchain_chroma import Chroma


def load_vector_store():
    """
    加载已经保存到本地的 Chroma 向量数据库。
    这里不重新处理原始文档，只连接已有数据库。
    """

    # 创建与建库时相同的 Embedding 模型
    embedding_model = create_embeddings()

    # 连接本地 Chroma 向量数据库
    vector_store = Chroma(
        collection_name="devmate_documents",
        embedding_function=embedding_model,
        persist_directory="data/chroma_db"
    )

    return vector_store


def search_documents(query, k=2):
    """
    根据用户问题检索最相关的文档片段。

    参数：
        query：用户输入的问题
        k：返回最相关的文本块数量

    返回：
        检索到的 Document 文档对象列表
    """

    # 加载本地向量数据库
    vector_store = load_vector_store()

    # 根据问题进行相似度检索
    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results


if __name__ == "__main__":

    # 设置一个测试问题
    question = "Python 有哪些常见的数据类型？"

    print("用户问题：", question)
    print("\n开始检索相关文档……")

    # 执行向量检索
    documents = search_documents(question, k=2)

    # 输出检索结果
    print(f"\n检索到 {len(documents)} 个相关文本块：")

    for index, doc in enumerate(documents, start=1):

        print("\n" + "=" * 50)
        print(f"检索结果 {index}")
        print("=" * 50)

        # 输出匹配到的文本内容
        print("文本内容：")
        print(doc.page_content)

        # 输出文本块对应的原始文件来源
        print("\n文档来源：")
        print(doc.metadata)
