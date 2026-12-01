# langgraph_demo.py
# 学习：将 DevMate 的 RAG 知识库接入 LangGraph

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import START, END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# 导入 DevMate 已有的知识库检索函数
from rag.retrieval import search_documents


# ==========================================
# 1. 加载环境变量
# ==========================================

load_dotenv()


# ==========================================
# 2. 定义 RAG 检索工具
# ==========================================

@tool
def search_knowledge_base(query: str) -> str:
    """检索 DevMate 本地技术知识库，查找与问题相关的文档内容。"""

    # 调用已有的知识库检索函数
    documents = search_documents(query, k=2)

    # 将检索到的文档整理成文本
    if not documents:
        return "知识库中没有检索到相关内容。"

    # 兼容 Document 对象和文本形式的检索结果
    if isinstance(documents, str):
        return documents

    results = []

    for doc in documents:

        # 如果检索结果是 LangChain Document 对象
        if hasattr(doc, "page_content"):

            # 获取文档正文
            content = doc.page_content

            # 获取文档来源
            source = doc.metadata.get("source", "未知来源")

            results.append(
                f"文档来源：{source}\n"
                f"文档内容：{content}"
            )

        else:
            # 如果结果本身是字符串
            results.append(str(doc))

    # 合并多个检索结果
    return "\n\n".join(results)


# ==========================================
# 3. 初始化 Qwen
# ==========================================

# 将知识库工具绑定到模型
tools = [search_knowledge_base]

llm = ChatOpenAI(
    model=os.getenv("DASHSCOPE_MODEL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    temperature=0.3
).bind_tools(tools)


# ==========================================
# 4. 定义 LLM Node
# ==========================================

def llm_node(state: MessagesState):

    print("\n===== LLM Node 执行 =====")

    # 获取当前消息列表
    messages = state["messages"]

    # 调用 Qwen
    response = llm.invoke(messages)

    # 返回模型消息并更新 State
    return {"messages": [response]}


# ==========================================
# 5. 构建 Graph
# ==========================================

builder = StateGraph(MessagesState)

# 注册 LLM 节点
builder.add_node("llm_node", llm_node)

# 注册工具执行节点
builder.add_node("tools", ToolNode(tools))

# 设置入口
builder.add_edge(START, "llm_node")

# 判断模型是否需要调用工具
builder.add_conditional_edges(
    "llm_node",
    tools_condition
)

# 工具执行后返回模型
builder.add_edge("tools", "llm_node")


# ==========================================
# 6. 编译 Graph
# ==========================================

graph = builder.compile()


# ==========================================
# 7. 执行工作流
# ==========================================

if __name__ == "__main__":

    # 设置测试问题
    initial_state = {
        "messages": [
            {
                "role": "user",
                "content": "Python 中如何定义函数？请优先根据我的本地知识库回答。"
            }
        ]
    }

    # 执行工作流
    result = graph.invoke(initial_state)

    # 输出最终回答
    print("\n===== 最终回答 =====")
    print(result["messages"][-1].content)