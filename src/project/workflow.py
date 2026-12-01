# src/project/workflow.py
# DevMate 正式工作流：LangGraph + Qwen + Tools + 对话记忆

import os
import platform

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from rag.retrieval import search_documents


# ==========================================
# 1. 加载环境变量
# ==========================================

load_dotenv()


# ==========================================
# 2. 定义工具
# ==========================================

@tool
def get_python_environment() -> str:
    """查询当前 Python 版本和操作系统信息。"""

    python_version = platform.python_version()
    system_info = platform.platform()

    return (
        f"Python 版本：{python_version}\n"
        f"操作系统：{system_info}"
    )


@tool
def search_knowledge_base(query: str) -> str:
    """检索 DevMate 本地技术知识库，查找与技术问题相关的文档。"""

    documents = search_documents(query, k=2)

    if not documents:
        return "知识库没有检索到相关内容。"

    if isinstance(documents, str):
        return documents

    results = []

    for doc in documents:

        if hasattr(doc, "page_content"):
            content = doc.page_content
            source = doc.metadata.get("source", "未知来源")

            results.append(
                f"来源：{source}\n内容：{content}"
            )

        else:
            results.append(str(doc))

    return "\n\n".join(results)


# 注册工具
tools = [
    get_python_environment,
    search_knowledge_base
]


# ==========================================
# 3. 初始化 Qwen
# ==========================================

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
    """读取历史消息并调用 Qwen。"""

    # 获取当前消息历史
    messages = state["messages"]

    # 系统提示词
    system_prompt = SystemMessage(
        content=(
            "你是 DevMate，一个智能开发助手。"
            "可以通过 Python 环境工具查询环境信息，"
            "也可以通过本地知识库工具查询技术文档。"
            "涉及本地知识库内容的问题，优先使用知识库工具。"
            "请结合当前会话历史理解用户的问题。"
            "回答应清晰、准确，不要虚构检索结果。"
        )
    )

    # 在发送给模型的消息中加入系统提示词
    model_messages = [system_prompt] + messages

    # 调用模型
    response = llm.invoke(model_messages)

    # 返回模型消息
    return {"messages": [response]}


# ==========================================
# 5. 构建工作流
# ==========================================

builder = StateGraph(MessagesState)

builder.add_node("llm_node", llm_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "llm_node")

builder.add_conditional_edges(
    "llm_node",
    tools_condition
)

builder.add_edge("tools", "llm_node")


# ==========================================
# 6. 添加记忆机制并编译
# ==========================================

# 使用内存保存工作流状态
memory = MemorySaver()

# 编译时加入 Checkpointer
devmate_graph = builder.compile(
    checkpointer=memory
)


# ==========================================
# 7. 提供统一调用接口
# ==========================================

def invoke_devmate(
    question: str,
    thread_id: str = "default"
) -> str:
    """接收问题并在指定会话中执行工作流。"""

    # 只传入本轮新问题
    input_state = {
        "messages": [
            HumanMessage(content=question)
        ]
    }

    # 指定会话 ID
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # 执行工作流，自动读取并保存历史状态
    result = devmate_graph.invoke(
        input_state,
        config=config
    )

    # 返回最后一条模型消息
    return result["messages"][-1].content