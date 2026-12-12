# tests/test_store.py
# SQLite 会话存储单测：会话隔离、级联删除、历史截断。

import pytest

from api.store import MessageStore


@pytest.fixture
def store(tmp_path):
    return MessageStore(tmp_path / "test.db")


def test_append_creates_session_automatically(store):
    store.append("t1", "human", "你好")

    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["thread_id"] == "t1"
    assert sessions[0]["message_count"] == 1


def test_history_is_ordered_by_time(store):
    store.append("t1", "human", "第一句")
    store.append("t1", "ai", "第一答")
    store.append("t1", "human", "第二句")

    history = store.history("t1")

    assert [item["role"] for item in history] == ["human", "ai", "human"]
    assert history[0]["content"] == "第一句"


def test_sessions_are_isolated(store):
    store.append("a", "human", "A 的问题")
    store.append("b", "human", "B 的问题")

    assert len(store.history("a")) == 1
    assert store.history("a")[0]["content"] == "A 的问题"


def test_history_limit_keeps_latest_messages(store):
    for index in range(10):
        store.append("t1", "human", f"问题{index}")

    history = store.history("t1", limit=3)

    assert [item["content"] for item in history] == ["问题7", "问题8", "问题9"]


def test_delete_session_removes_messages(store):
    store.append("t1", "human", "要删掉")
    store.append("t1", "ai", "回答")

    assert store.delete_session("t1") is True
    assert store.history("t1") == []
    assert store.list_sessions() == []
    assert store.count() == 0


def test_delete_missing_session_returns_false(store):
    assert store.delete_session("nope") is False


def test_invalid_role_is_rejected(store):
    with pytest.raises(ValueError):
        store.append("t1", "system", "非法角色")


def test_data_survives_reopen(tmp_path):
    path = tmp_path / "persist.db"
    MessageStore(path).append("t1", "human", "重启前的话")

    reopened = MessageStore(path)

    assert reopened.history("t1")[0]["content"] == "重启前的话"
