
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 统一使用基于项目根目录的包路径，避免依赖当前工作目录
from rag import DOCUMENTS_DIR
from rag.document_loader import load_markdown


def split_documents(documents, chunk_size=200, chunk_overlap=30):
    """
    将加载好的文档切分成多个较小的文本块。

    参数：
        documents：由文档加载器读取的 Document 对象列表
        chunk_size：每个文本块的最大字符数（消融实验可传入不同值）
        chunk_overlap：相邻文本块之间的重叠字符数

    返回：
        chunks：切分后的 Document 对象列表
    """

    # 创建文本切分器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,     # 每个文本块最多包含约 chunk_size 个字符
        chunk_overlap=chunk_overlap,  # 相邻文本块之间保留重叠，减少语义被切断
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
        # 按照优先级尝试切分：
        # 先按空行，再按换行，再按中文句号等标点，最后才按字符切分
    )

    # 对文档进行切分
    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    # 指定测试文档的路径
    file_path = DOCUMENTS_DIR / "python_basics.md"

    # 第一步：读取原始文档
    documents = load_markdown(file_path)

    # 第二步：将原始文档切分成多个文本块
    chunks = split_documents(documents)

    # 输出原始文档数量和切分后的文本块数量
    print(f"原始文档数量：{len(documents)}")
    print(f"切分后文本块数量：{len(chunks)}")

    # 逐个查看切分结果
    for index, chunk in enumerate(chunks, start=1):
        print("\n" + "=" * 50)
        print(f"文本块 {index}")
        print("=" * 50)

        # 输出当前文本块的字符数量
        print(f"字符数量：{len(chunk.page_content)}")

        # 输出当前文本块的实际内容
        print("文本内容：")
        print(chunk.page_content)

        # 输出当前文本块的来源信息
        print("文档来源：")
        print(chunk.metadata)
