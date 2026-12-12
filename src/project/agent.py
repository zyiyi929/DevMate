# src/project/agent.py
# 兼容层（deprecated）
#
# 第三、四阶段这里用 langchain 的 create_agent 构建过一次 Agent，
# 第五阶段改用 LangGraph 工作流后，工具与编排逻辑统一合并到：
#   - src/project/tools.py    （工具定义，唯一来源）
#   - src/project/workflow.py （StateGraph 编排，唯一主流程）
#
# 本文件只保留旧的导入入口，避免之前的脚本/命令失效，不再包含任何实现。

from src.project.tools import (
    get_python_environment,
    list_project_structure,
    read_file,
    search_code,
    search_knowledge_base,
    tools,
)
from src.project.workflow import devmate_graph, invoke_devmate


def build_agent():
    """返回编译好的 LangGraph 工作流。

    调用方式与旧版 create_agent 保持一致：
        agent = build_agent()
        result = agent.invoke({"messages": [HumanMessage(content="...")]})
        result["messages"][-1].content

    注意：这个图不带记忆（`checkpointer=False`），只适合单轮调用。
    需要多轮上下文请用 `api/service.py` 的 `ChatService`，历史由 SQLite 提供。
    """

    return devmate_graph


__all__ = [
    "build_agent",
    "devmate_graph",
    "invoke_devmate",
    "tools",
    "get_python_environment",
    "search_knowledge_base",
    "list_project_structure",
    "search_code",
    "read_file",
]
