# src/project/workflow.py
# DevMate 正式工作流：LangGraph + Qwen + Tools + 对话记忆
# 工具统一定义在 src/project/tools.py，本文件只负责编排执行流程。

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from src.project.tools import build_system_prompt, tools


# ==========================================
# 1. 加载环境变量
# ==========================================

load_dotenv()


# ==========================================
# 2. 初始化 Qwen
# ==========================================

# qwen3.x 系列默认开启思考（reasoning）。实测同一问题：
#   开思考 2.4s / 987 token，关思考 0.5s / 807 token，延迟差 5 倍。
# 本项目的工具调用意图都很明确，默认关闭思考，可用环境变量 QWEN_ENABLE_THINKING=true 打开做对比。
ENABLE_THINKING = os.getenv("QWEN_ENABLE_THINKING", "false").strip().lower() in ("1", "true", "yes")

# 未绑定工具的原始模型；绑定在 build_graph 里做，方便测试时注入假模型
chat_model = ChatOpenAI(
    model=os.getenv("DASHSCOPE_MODEL", "qwen3.7-flash"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    temperature=0.3,
    timeout=60,
    max_retries=2,
    extra_body={"enable_thinking": ENABLE_THINKING}
)

# 兼容旧引用：需要“已绑定工具的模型”时用这个
llm = chat_model.bind_tools(tools)


# ==========================================
# 3. 定义 LLM Node
# ==========================================

def make_llm_node(model):
    """生成 llm 节点。把模型作为参数传入，测试时可以换成假模型，不产生真实调用。"""

    bound_model = model.bind_tools(tools)

    def llm_node(state: MessagesState):
        """读取历史消息并调用模型，把回答追加到 State。"""

        # 每轮现拼：前端换过仓库后，提示词里的分析目标要跟着变
        system_message = SystemMessage(content=build_system_prompt())

        # 系统提示词只在本轮请求中拼接，不写入历史，避免重复累积
        model_messages = [system_message] + state["messages"]

        try:
            response = bound_model.invoke(model_messages)
        except Exception as error:
            # 模型调用失败时返回可读的错误消息，不让整个工作流崩溃
            response = AIMessage(content=f"模型调用失败：{error}")

        return {"messages": [response]}

    return llm_node


# ==========================================
# 4. 构建工作流
# ==========================================

def build_graph(model=None, checkpointer=None):
    """构建 DevMate 工作流图。

    参数：
        model：对话模型，默认用模块级 chat_model；测试时可注入假模型（不会产生真实调用）
        checkpointer：会话记忆。默认新建 MemorySaver；传 False 表示不要记忆
                     （历史由外部存储提供时用，例如 FastAPI 的 SQLite 会话表）

    返回：编译好的 StateGraph
    """

    builder = StateGraph(MessagesState)

    builder.add_node("llm_node", make_llm_node(model or chat_model))
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "llm_node")

    # 模型要调用工具就走 tools 节点，否则直接结束
    builder.add_conditional_edges("llm_node", tools_condition)

    # 工具执行完回到模型，继续判断是否还需要调用工具
    builder.add_edge("tools", "llm_node")

    if checkpointer is False:
        return builder.compile()
    return builder.compile(checkpointer=checkpointer or MemorySaver())


# ==========================================
# 5. 编译一个无记忆的图（冒烟测试 / 评测 / 结构可视化用）
# ==========================================

# 全项目的"记忆"只有一份来源：api/store.py 的 SQLite。
# 这里不再挂 MemorySaver——原来的终端入口用它，进程一退历史就没了，
# 和 HTTP 入口行为不一致。要带记忆请用 api/service.py 的 ChatService。
devmate_graph = build_graph(checkpointer=False)


# ==========================================
# 6. 提供统一调用接口
# ==========================================

def invoke_devmate(question: str, thread_id: str = "default") -> str:
    """单轮执行一次"提问 → 工具 → 回答"，不带历史。

    `thread_id` 仅为兼容旧调用保留：图已无 checkpointer，传了也不起作用。
    需要多轮上下文请走 `ChatService`（历史由 SQLite 拼进每轮 messages）。
    """

    # 只传本轮问题：这个接口不做多轮，历史由 ChatService 负责拼接
    input_state = {
        "messages": [HumanMessage(content=question)]
    }

    result = devmate_graph.invoke(input_state)

    return result["messages"][-1].content
