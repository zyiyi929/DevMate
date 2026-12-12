# api/service.py
# 把「LangGraph 工作流 + SQLite 会话存储」粘在一起，供 HTTP 层调用。
# 关键点：历史由 SQLite 提供，因此图用无 checkpointer 模式，进程重启也不会失忆。

import time

from langchain_core.messages import AIMessage, HumanMessage

from src.project.workflow import build_graph

SYSTEM_ERROR_PREFIX = "模型调用失败"


def history_to_messages(history: list[dict]) -> list:
    """把存储里的 human/ai 行转成 LangChain 消息对象。"""

    messages = []

    for item in history:
        if item["role"] == "human":
            messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "ai":
            messages.append(AIMessage(content=item["content"]))

    return messages


def collect_tool_names(messages) -> list[str]:
    names = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            name = call.get("name")
            if name and name not in names:
                names.append(name)
    return names


def collect_tokens(messages) -> int:
    total = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if usage:
            total += int(usage.get("total_tokens", 0))
    return total


class ChatService:
    """一次请求的生命周期：读历史 → 跑图 → 落库 → 返回。"""

    def __init__(self, store, graph=None):
        self.store = store
        self.graph = graph or build_graph(checkpointer=False)

    def _prepare(self, thread_id: str, message: str) -> list:
        self.store.append(thread_id, "human", message)
        history = self.store.history(thread_id)
        return history_to_messages(history)

    def ask(self, thread_id: str, message: str) -> dict:
        started = time.perf_counter()
        messages = self._prepare(thread_id, message)

        result = self.graph.invoke({"messages": messages})
        output = result["messages"]

        answer = str(output[-1].content)
        tools_used = collect_tool_names(output)

        self.store.append(thread_id, "ai", answer)

        return {
            "thread_id": thread_id,
            "answer": answer,
            "tools_used": tools_used,
            "tokens": collect_tokens(output),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def stream(self, thread_id: str, message: str):
        """逐块产出事件，供 SSE 使用。

        产出三种事件：
          ("step", str)  —— 某个工具开始执行（让用户知道这 2~5 秒在干什么）
          ("token", str) —— 最终答案的增量文本
          ("final", dict)—— 落库后的汇总信息

        只流"最终答案"是不够的：Agent 调工具那几秒仍是黑盒，
        所以把 tools 节点的执行也作为 step 推出去。
        """

        started = time.perf_counter()
        messages = self._prepare(thread_id, message)

        final_state = None

        for mode, payload in self.graph.stream(
            {"messages": messages},
            stream_mode=["messages", "values"],
        ):
            if mode == "messages":
                chunk, metadata = payload
                node = metadata.get("langgraph_node")
                text = getattr(chunk, "content", "")

                if node == "tools":
                    name = getattr(chunk, "name", "") or ""
                    if name:
                        yield "step", name

                elif node == "llm_node" and isinstance(text, str) and text:
                    yield "token", text

            elif mode == "values":
                final_state = payload

        output = (final_state or {}).get("messages", messages)
        answer = str(output[-1].content) if output else ""

        self.store.append(thread_id, "ai", answer)

        yield "final", {
            "thread_id": thread_id,
            "answer": answer,
            "tools_used": collect_tool_names(output),
            "tokens": collect_tokens(output),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
