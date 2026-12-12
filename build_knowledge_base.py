# build_knowledge_base.py
# DevMate 知识库首次构建 / 重建入口
#
# 用法（在项目根目录执行）：
#   python build_knowledge_base.py
#
# 做了什么：
#   读取 data/documents 下的技术文档 → 文本切分 → 向量化 → 写入 data/chroma_db
# 注意：data/chroma_db 已被 .gitignore 排除，克隆仓库后必须执行一次本脚本，
#       否则 search_knowledge_base 工具检索不到任何内容。

from rag.vector_store import build_vector_store


def main():

    print("=" * 50)
    print("DevMate 知识库构建")
    print("=" * 50)

    vector_store = build_vector_store()

    # 用一个固定问题做一次自检，确认库是真的可检索
    results = vector_store.similarity_search("Python 中如何定义函数？", k=1)

    print("\n自检检索结果数量：", len(results))

    if results:
        print("首条命中来源：", results[0].metadata.get("source", "未知"))
        print("\n知识库构建完成，可以运行 python main.py 了。")
    else:
        print("\n警告：向量库已创建，但自检未检索到内容，请检查 data/documents 下是否有文档。")


if __name__ == "__main__":
    main()
