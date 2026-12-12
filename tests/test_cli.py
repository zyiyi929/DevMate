# tests/test_cli.py
# 终端入口的会话选择逻辑：只依赖 store.list_sessions()，不导入模型，零网络。

from src.project.cli import (
    CLI_PREFIX,
    format_sessions,
    local_stamp,
    new_thread_id,
    resolve_thread_id,
)


class FakeStore:
    def __init__(self, sessions=None):
        self._sessions = sessions or []

    def list_sessions(self):
        return self._sessions


# ==========================================
# 1. 该续哪次会话
# ==========================================

def test_empty_store_falls_back_to_cli():
    assert resolve_thread_id(FakeStore()) == CLI_PREFIX


def test_resumes_latest_cli_session():
    store = FakeStore([{"thread_id": "cli-abc12345", "message_count": 6}])

    assert resolve_thread_id(store) == "cli-abc12345"


def test_does_not_hijack_web_sessions():
    """网页入口的会话也在同一张表里，终端不该默认续到别人那次对话上。"""

    store = FakeStore([
        {"thread_id": "t1", "message_count": 8},
        {"thread_id": "3f2a1b9c", "message_count": 4},
    ])

    assert resolve_thread_id(store) == CLI_PREFIX


def test_explicit_session_wins():
    store = FakeStore([{"thread_id": "cli-abc12345"}])

    assert resolve_thread_id(store, session="t9") == "t9"


def test_force_new_ignores_existing():
    store = FakeStore([{"thread_id": "cli-abc12345"}])

    thread_id = resolve_thread_id(store, force_new=True)

    assert thread_id.startswith(f"{CLI_PREFIX}-")
    assert thread_id != "cli-abc12345"
    assert len(thread_id) == len(CLI_PREFIX) + 1 + 8


def test_new_thread_ids_do_not_collide():
    assert new_thread_id() != new_thread_id()


# ==========================================
# 2. 会话列表怎么显示
# ==========================================

def test_format_sessions_empty():
    assert format_sessions([]) == "还没有任何会话。"


def test_format_sessions_marks_current():
    text = format_sessions(
        [
            {"thread_id": "cli-abc12345", "message_count": 6, "updated_at": "2026-12-12T19:20:31"},
            {"thread_id": "t1", "message_count": 2, "updated_at": "2026-12-12T18:00:00"},
        ],
        current="cli-abc12345",
    )

    lines = text.splitlines()

    assert lines[0].startswith("* cli-abc12345")
    assert lines[1].startswith("  t1")
    # 时间要变成人看得懂的形态，不能留 T
    assert "2026-12-12 19:20" in lines[0]
    assert "T" not in text


def test_format_sessions_reports_hidden_ones():
    sessions = [{"thread_id": f"cli-{index}", "message_count": 1} for index in range(12)]

    text = format_sessions(sessions, limit=10)

    assert len(text.splitlines()) == 11
    assert "另有 2 个会话" in text


# ==========================================
# 3. 时间展示
# ==========================================

def test_local_stamp_formats_and_drops_utc_marker():
    # 库里存 +00:00，展示必须是本地时间；这里不写死具体钟点，避免测试绑死时区
    stamp = local_stamp("2026-12-12T11:46:06+00:00")

    assert len(stamp) == 16
    assert stamp.startswith("2026-12-12")
    assert "T" not in stamp and "+" not in stamp


def test_local_stamp_tolerates_bad_input():
    assert local_stamp("not-a-time") == "not-a-time"
