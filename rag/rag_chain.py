
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 导入已经完成的向量数据库加载函数
from rag.retrieval import load_vector_store


def create_chat_model():
    """
    创建 Qwen 大语言模型对象。
    """

    # 加载项目根目录下的 .env 配置
    load_dotenv()

    # 获取百炼 API 配置
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    model_name = os.getenv("DASHSCOPE_MODEL")

    # 检查必要配置是否存在
    if not api_key or not base_url or not model_name:
        raise ValueError("请检查 .env 中的 API Key、Base URL 和模型名称！")

    # 创建聊天模型
    chat_model = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0
    )

    return chat_model


def rag_answer(question, k=2):
    """
    根据用户问题执行 RAG 检索和回答生成。

    参数：
        question：用户提出的问题
        k：检索返回的相关文本块数量

    返回：
        answer：大模型生成的回答
        sources：回答所参考的文档来源
    """

    # 第一步：加载已经建立的向量数据库
    vector_store = load_vector_store()

    # 第二步：根据用户问题检索相关文档
    documents = vector_store.similarity_search(
        question,
        k=k
    )

    # 如果没有检索到资料，则不直接让模型编造答案
    if not documents:
        return "知识库中没有检索到相关资料。", []

    # 第三步：整理检索到的文本内容
    context_parts = []

    for index, doc in enumerate(documents, start=1):

        # 获取当前文本块对应的来源
        source = doc.metadata.get("source", "未知来源")

        # 将文本内容和来源组合起来
        context_parts.append(
            f"资料片段 {index}：\n"
            f"来源：{source}\n"
            f"内容：{doc.page_content}"
        )

    # 将多个文本块合并成一个上下文
    context = "\n\n".join(context_parts)

    # 第四步：创建发送给大模型的提示词
    prompt = f"""
你是 DevMate，一个智能技术文档助手。

请根据下面提供的参考资料回答用户的问题。

回答要求：
1. 优先依据参考资料回答。
2. 不要编造参考资料中没有的信息。
3. 如果参考资料不足以回答问题，请明确说明。
4. 回答尽量清晰、准确，适当分点说明。

参考资料：
{context}

用户问题：
{question}

请给出回答：
"""

    # 第五步：创建 Qwen 模型并生成回答
    chat_model = create_chat_model()

    response = chat_model.invoke(prompt)

    # 获取模型返回的文本内容
    answer = response.content

    # 第六步：整理本次检索涉及的文档来源
    sources = list(dict.fromkeys(
        doc.metadata.get("source", "未知来源")
        for doc in documents
    ))

    return answer, sources


if __name__ == "__main__":

    # 测试一个不同的问题
    question = "Python 中如何定义函数？"

    print("DevMate RAG 问答系统")
    print("=" * 50)

    # 输出用户问题
    print("用户问题：", question)

    # 执行 RAG 问答流程
    print("\n正在检索知识库并生成回答，请稍候……")

    answer, sources = rag_answer(question)

    # 输出大模型生成的回答
    print("\n" + "=" * 50)
    print("DevMate 回答")
    print("=" * 50)
    print(answer)

    # 输出参考资料来源
    print("\n" + "=" * 50)
    print("参考资料来源")
    print("=" * 50)

    for source in sources:
        print(source)
