
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings


def create_embeddings():
    """
    创建 Embedding 模型对象。

    使用阿里云百炼提供的 Embedding 接口，
    将普通文本转换成向量。
    """

    # 读取项目根目录下的 .env 配置
    load_dotenv()

    # 获取百炼 API Key 和接口地址
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")

    # 检查必要配置是否存在
    if not api_key or not base_url:
        raise ValueError("请检查 .env 中的 API Key 和 Base URL 配置！")

    # 创建 Embedding 模型对象
    embeddings = OpenAIEmbeddings(
       model="qwen3.7-text-embedding",  # 指定向量模型
        api_key=api_key,            # 使用百炼 API Key
        base_url=base_url,           # 使用百炼兼容接口地址
        check_embedding_ctx_length=False,
        # 百炼 embedding 接口单次最多接受 20 条文本，
        # 超过会返回 400 InvalidParameter: batch size is invalid
        chunk_size=10,
        max_retries=3
    )

    return embeddings


if __name__ == "__main__":

    # 第一步：创建 Embedding 模型对象
    embedding_model = create_embeddings()

    print("Embedding 模型对象创建成功！")
    print("当前模型：qwen3.7-text-embedding")

    # 第二步：准备一段简短的测试文本
    test_text = "Python 是一种高级编程语言。"

    print("\n准备进行文本向量化...")
    print("原始文本：", test_text)

    # 第三步：调用 Embedding 接口，将文本转换为向量
    vector = embedding_model.embed_query(test_text)

    # 第四步：输出向量信息
    print("\n文本向量化成功！")

    # 输出向量的维度（即向量包含多少个数字）
    print("向量维度：", len(vector))

    # 只展示前 5 个数字，避免输出过长
    print("向量前 5 个数值：", vector[:5])