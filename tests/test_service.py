# tests/test_service.py
# ChatService 的离线测试：两个入口（终端 / HTTP）共用的就是它。
# 用假模型驱动，验证"历史落库 → 换进程仍能读到"，不产生任何真实调用。

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from api.service import ChatService
from api.store import MessageStore
from src.project.workflow import build_graph


class EchoModel(BaseChatModel):
    """把最后一条 human 消息回显，并记录每轮收到的完整上下文。"""

    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "echo-fake"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        last = next(
            (message.content for message in reversed(messages) if isinstance(message, HumanMessage)),
            "",
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"回显：{last}"))])


class ScriptedModel(EchoModel):
    """按脚本依次返回预设消息，用来触发一次真实的工具节点执行。"""

    script: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        message = self.script.pop(0) if self.script else AIMessage(content="（脚本已空）")
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def make_service(tmp_path):
    """按需造服务：同一个 db 文件可以造出多个实例，用来模拟进程重启。"""

    def _make(model=None):
        store = MessageStore(tmp_path / "sessions.db")
        graph = build_graph(model=model or EchoModel(calls=[]), checkpointer=False)
        return ChatService(store, graph=graph)

    return _make


# ==========================================
# 1. 落库
# ==========================================

def test_ask_persists_both_turns(make_service):
    service = make_service()

    result = service.ask("cli", "第一句")

    history = service.store.history("cli")

    assert [item["role"] for item in history] == ["human", "ai"]
    assert history[0]["content"] == "第一句"
    assert history[1]["content"] == result["answer"]


def test_stream_persists_answer(make_service):
    service = make_service()

    final = None
    for kind, data in service.stream("t1", "流式问一句"):
        if kind == "final":
            final = data

    assert final is not None
    assert service.store.history("t1")[-1]["content"] == final["answer"]


# ==========================================
# 2. 重启后仍在（终端退出再进来、HTTP 换进程，都靠这条）
# ==========================================

def test_history_survives_new_service_instance(make_service):
    make_service().ask("cli", "第一句")

    # 新的 store 实例 = 新进程打开同一个 SQLite 文件
    model = EchoModel(calls=[])
    service = make_service(model)
    service.ask("cli", "第二句")

    context = [message.content for message in model.calls[-1]]
    assert "第一句" in context
    assert "回显：第一句" in context


def test_different_threads_are_isolated(make_service):
    make_service().ask("cli", "终端里的问题")

    model = EchoModel(calls=[])
    service = make_service(model)
    service.ask("t9", "网页里的问题")

    assert all("终端里的问题" not in message.content for message in model.calls[-1])


# ==========================================
# 3. 流式事件：工具执行要能被看见
# ==========================================

def test_stream_emits_step_for_tool_call(tmp_path):
    model = ScriptedModel(
        calls=[],
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "get_python_environment", "args": {}, "id": "call_1"}],
            ),
            AIMessage(content="已经查到环境信息"),
        ],
    )
    service = ChatService(
        MessageStore(tmp_path / "s.db"),
        graph=build_graph(model=model, checkpointer=False),
    )

    events = list(service.stream("t", "当前 Python 版本是多少"))

    kinds = [kind for kind, _ in events]
    assert "step" in kinds
    assert kinds[-1] == "final"
    assert events[-1][1]["tools_used"] == ["get_python_environment"]
