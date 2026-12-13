# tests/test_workflow_graph.py
# 工作流编排测试：用脚本化假模型驱动，不产生任何真实 API 调用（零费用）。

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver

from src.project.tools import SYSTEM_PROMPT
from src.project.workflow import build_graph


class ScriptedModel(BaseChatModel):
    """按脚本依次返回预设消息，并记录每次收到的完整上下文。"""

    script: list = []
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Any, **kwargs: Any):
        # 真实模型会把工具 schema 绑上去；假模型不需要，直接返回自己
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        message = self.script.pop(0) if self.script else AIMessage(content="（脚本已空）")
        return ChatResult(generations=[ChatGeneration(message=message)])


class ExplodingModel(ScriptedModel):
    """每次调用都抛异常，用来验证工作流的容错分支。"""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError("模拟模型服务不可用")


def make_graph(script, thread_id="t"):
    model = ScriptedModel(script=list(script), calls=[])
    graph = build_graph(model=model, checkpointer=MemorySaver())
    return graph, model, {"configurable": {"thread_id": thread_id}}


# ==========================================
# 1. 不需要工具的直接回答
# ==========================================

def test_direct_answer_has_no_tool_message():
    graph, model, config = make_graph([AIMessage(content="你好，我是 DevMate")])

    result = graph.invoke({"messages": [HumanMessage(content="你好")]}, config=config)

    assert result["messages"][-1].content == "你好，我是 DevMate"
    assert not any(isinstance(m, ToolMessage) for m in result["messages"])
    assert len(model.calls) == 1


def test_system_prompt_is_prepended_every_turn():
    graph, model, config = make_graph(
        [AIMessage(content="第一次"), AIMessage(content="第二次")]
    )

    graph.invoke({"messages": [HumanMessage(content="问题一")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="问题二")]}, config=config)

    for recorded in model.calls:
        # 固定提示词之后会再补一句"当前分析的代码库"，所以只断言前缀
        assert recorded[0].content.startswith(SYSTEM_PROMPT)
        assert "当前分析的代码库根目录：" in recorded[0].content


# ==========================================
# 2. 调用工具后再回答（核心链路）
# ==========================================

def test_tool_call_goes_through_tools_node():
    tool_call = {"name": "get_python_environment", "args": {}, "id": "call_1"}
    graph, model, config = make_graph(
        [
            AIMessage(content="", tool_calls=[tool_call]),
            AIMessage(content="环境已查询完毕"),
        ]
    )

    result = graph.invoke({"messages": [HumanMessage(content="Python 版本？")]}, config=config)

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "Python 版本" in tool_messages[0].content
    assert result["messages"][-1].content == "环境已查询完毕"
    # 两轮模型调用：判断要调工具 → 读工具结果后生成答案
    assert len(model.calls) == 2


def test_read_file_tool_is_actually_executed(sandbox):
    """真实执行工具（读的是 fixture 造的假项目），验证 ToolNode 接线正确。"""

    tool_call = {
        "name": "read_file",
        "args": {"relative_path": "pkg/core.py"},
        "id": "call_read",
    }
    graph, _, config = make_graph(
        [AIMessage(content="", tool_calls=[tool_call]), AIMessage(content="读到了")]
    )

    result = graph.invoke({"messages": [HumanMessage(content="读 core.py")]}, config=config)

    tool_output = next(m.content for m in result["messages"] if isinstance(m, ToolMessage))
    assert "def compute(value):" in tool_output


def test_tool_output_is_fed_back_to_model():
    tool_call = {"name": "get_python_environment", "args": {}, "id": "call_2"}
    graph, model, config = make_graph(
        [AIMessage(content="", tool_calls=[tool_call]), AIMessage(content="完成")]
    )

    graph.invoke({"messages": [HumanMessage(content="环境？")]}, config=config)

    second_round = model.calls[1]
    assert any(isinstance(m, ToolMessage) for m in second_round)


# ==========================================
# 3. 会话记忆
# ==========================================

def test_memory_carries_history_across_turns():
    graph, model, config = make_graph(
        [AIMessage(content="记住了：一"), AIMessage(content="记住了：二")]
    )

    graph.invoke({"messages": [HumanMessage(content="第一句")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="第二句")]}, config=config)

    second_round_text = " ".join(str(m.content) for m in model.calls[-1])
    assert "第一句" in second_round_text
    assert "记住了：一" in second_round_text


def test_different_threads_do_not_share_history():
    graph, model, _ = make_graph(
        [AIMessage(content="回答一"), AIMessage(content="回答二")]
    )

    graph.invoke(
        {"messages": [HumanMessage(content="会话A的问题")]},
        config={"configurable": {"thread_id": "A"}},
    )
    graph.invoke(
        {"messages": [HumanMessage(content="会话B的问题")]},
        config={"configurable": {"thread_id": "B"}},
    )

    second_round_text = " ".join(str(m.content) for m in model.calls[-1])
    assert "会话A的问题" not in second_round_text


# ==========================================
# 4. 容错
# ==========================================

def test_model_failure_is_returned_as_text_not_exception():
    model = ExplodingModel(script=[], calls=[])
    graph = build_graph(model=model, checkpointer=MemorySaver())

    result = graph.invoke(
        {"messages": [HumanMessage(content="随便问问")]},
        config={"configurable": {"thread_id": "boom"}},
    )

    answer = result["messages"][-1].content
    assert "模型调用失败" in answer
    assert "模拟模型服务不可用" in answer


def test_graph_structure_is_stable():
    """守住图结构：多了节点、少了边，评测口径就变了。"""

    graph, _, _ = make_graph([])
    nodes = set(graph.get_graph().nodes)
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}

    assert {"llm_node", "tools"} <= nodes
    assert ("llm_node", "tools") in edges
    assert ("tools", "llm_node") in edges
