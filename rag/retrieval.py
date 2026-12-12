
import re

from langchain_chroma import Chroma

from rag import CHROMA_DIR
from rag.embedding import create_embeddings
from rag.vector_store import DEFAULT_COLLECTION


def load_vector_store(collection_name: str = DEFAULT_COLLECTION):
    """
    加载已经保存到本地的 Chroma 向量数据库。
    这里不重新处理原始文档，只连接已有数据库。
    """

    # 创建与建库时相同的 Embedding 模型
    embedding_model = create_embeddings()

    # 连接本地 Chroma 向量数据库（绝对路径，与运行目录无关）
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store


# ==========================================
# 关键词重叠打分（用于轻量重排，不依赖额外模型）
# ==========================================

def _tokens(text: str):
    """把文本切成用于重叠计算的最小单元：英文/数字按词，中文按二元组。"""

    text = text.lower()

    words = re.findall(r"[a-z0-9_]{2,}", text)
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)

    bigrams = [
        chunk[index:index + 2]
        for chunk in cjk
        for index in range(max(1, len(chunk) - 1))
    ]

    return set(words) | set(bigrams)


def _overlap_score(query: str, text: str) -> float:
    """计算查询词在文档片段中的覆盖率，取值 0~1。"""

    query_tokens = _tokens(query)

    if not query_tokens:
        return 0.0

    text_tokens = _tokens(text)

    return len(query_tokens & text_tokens) / len(query_tokens)


def search_documents(query, k=2, collection_name: str = DEFAULT_COLLECTION, rerank: bool = False):
    """
    根据用户问题检索最相关的文档片段。

    参数：
        query：用户输入的问题
        k：返回最相关的文本块数量
        collection_name：检索目标 collection（消融实验用）
        rerank：是否启用“向量相似度 + 关键词覆盖率”的轻量重排

    返回：
        检索到的 Document 文档对象列表
    """

    vector_store = load_vector_store(collection_name=collection_name)

    # 不重排：直接取 top-k
    if not rerank:
        return vector_store.similarity_search(query, k=k)

    # 重排：先多召回 4 倍候选，再按融合分数排序
    candidates = vector_store.similarity_search_with_relevance_scores(
        query,
        k=max(k * 4, 8)
    )

    scored = [
        (0.7 * float(score) + 0.3 * _overlap_score(query, doc.page_content), doc)
        for doc, score in candidates
    ]

    scored.sort(key=lambda item: item[0], reverse=True)

    return [doc for _, doc in scored[:k]]


if __name__ == "__main__":

    # 设置一个测试问题
    question = "Python 有哪些常见的数据类型？"

    print("用户问题：", question)
    print("\n开始检索相关文档……")

    # 执行向量检索
    documents = search_documents(question, k=2)

    print(f"\n检索到 {len(documents)} 个相关文本块：")

    for index, doc in enumerate(documents, start=1):

        print("\n" + "=" * 50)
        print(f"检索结果 {index}")
        print("=" * 50)

        # 输出匹配到的文本内容
        print("文本内容：")
        print(doc.page_content[:300])

        # 输出文本块对应的原始文件来源
        print("\n文档来源：")
        print(doc.metadata)
