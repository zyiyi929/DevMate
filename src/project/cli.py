# src/project/cli.py
# 终端入口的会话选择与展示逻辑。
#
# 刻意不导入 workflow：这里只需要 store 的 list_sessions()，
# 不碰模型，就能离线测试"该续哪次会话"这种容易写错的判断。

import uuid
from datetime import datetime

# 终端会话的前缀。只认自己开头的，避免把网页那边开的会话抢过来续聊
CLI_PREFIX = "cli"


def local_stamp(raw: str) -> str:
    """把库里存的 UTC 时间转成本地时间。

    `store._now()` 用 UTC 存（跨时区不会错），但直接显示会比本地慢 8 小时，
    看起来像是"昨天"的记录。展示层统一在这里转。
    """

    try:
        moment = datetime.fromisoformat(str(raw))
    except ValueError:
        return str(raw)[:16].replace("T", " ")

    if moment.tzinfo is not None:
        moment = moment.astimezone()

    return moment.strftime("%Y-%m-%d %H:%M")


def new_thread_id() -> str:
    """新会话 ID：cli- 加 8 位随机串，够用且不会和已有会话撞。"""

    return f"{CLI_PREFIX}-{uuid.uuid4().hex[:8]}"


def resolve_thread_id(store, session: str | None = None, force_new: bool = False) -> str:
    """决定这次终端会话用哪个 thread_id。

    优先级：显式指定 > 强制新开 > 续用最近一次终端会话 > 兜底 "cli"。
    续用时只挑 `cli` 开头的：网页入口的会话也在同一张表里，
    默认续到网页那次会话上会显得莫名其妙。
    """

    if session:
        return session

    if force_new:
        return new_thread_id()

    for item in store.list_sessions():
        thread_id = str(item.get("thread_id", ""))
        if thread_id.startswith(CLI_PREFIX):
            return thread_id

    return CLI_PREFIX


def format_sessions(sessions, current: str | None = None, limit: int = 10) -> str:
    """把会话列表排成终端里看得懂的几行，当前会话用 * 标出来。"""

    if not sessions:
        return "还没有任何会话。"

    lines = []

    for item in sessions[:limit]:
        thread_id = str(item.get("thread_id", ""))
        mark = "*" if thread_id == current else " "
        count = int(item.get("message_count", 0))
        updated = local_stamp(item.get("updated_at", ""))
        lines.append(f"{mark} {thread_id:<18} {count:>3} 条  {updated}")

    if len(sessions) > limit:
        lines.append(f"  …另有 {len(sessions) - limit} 个会话")

    return "\n".join(lines)
