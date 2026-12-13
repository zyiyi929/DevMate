# main.py
# DevMate 终端入口：LangGraph 工作流 + SQLite 历史。
#
# 记忆机制与 HTTP 入口完全一致：两个入口共用 api/service.py 的 ChatService 和
# api/store.py 的同一张 SQLite 表。之前这里用 LangGraph 的 MemorySaver，
# 进程一退历史就没了，同一个项目两套记忆行为——
# 既要解释"为什么终端记不住、网页能记住"，也很容易让人误判架构。

import argparse
import os
import sys

from api.service import ChatService
from api.store import MessageStore
from rag import PROJECT_ROOT
from src.project import repo
from src.project.cli import format_sessions, new_thread_id, resolve_thread_id

DEFAULT_DB = os.getenv("DEVMATE_DB", str(PROJECT_ROOT / "data" / "sessions.db"))

HELP_TEXT = """命令：
  /new       开新会话（当前会话保留在库里）
  /sessions  查看会话列表（* 为当前会话）
  /help      显示这份帮助
  exit       退出（Ctrl+C 也可以）

直接输入问题即可对话。历史存在 data/sessions.db，退出后下次启动仍在。"""


def print_banner(thread_id: str, message_count: int, resumed: bool) -> None:
    state = f"续用上次会话，已有 {message_count} 条消息" if resumed else "新会话"
    info = repo.code_root_info()

    print("=" * 52)
    print("DevMate 已启动 · LangGraph + SQLite 记忆")
    print("=" * 52)
    print(f"会话：{thread_id}（{state}）")
    # 分析目标现在可以在网页里换，终端要能看出当前到底在分析哪个仓库
    print(f"分析仓库：{info['name']}（{info['path']}）")
    print("输入 /help 查看命令，exit 退出。")
    print("=" * 52)


def chat_once(service: ChatService, thread_id: str, question: str) -> None:
    """跑一轮对话，把工具调用和答案打到终端。"""

    printed_prefix = False
    final = None

    for kind, data in service.stream(thread_id, question):
        if kind == "step":
            # 工具执行那几秒是最容易让人以为"卡住了"的地方，显式打出来
            print(f"  · 调用 {data}")
        elif kind == "token":
            if not printed_prefix:
                print("\nDevMate：", end="", flush=True)
                printed_prefix = True
            print(data, end="", flush=True)
        else:
            final = data

    if not printed_prefix:
        print("\nDevMate：（本轮没有文本输出）")

    if final:
        print()
        tools = final.get("tools_used") or []
        print(
            f"  [{final.get('latency_ms')} ms · {final.get('tokens')} token"
            f" · 工具 {len(tools)} 个]"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="DevMate 终端入口：历史存 SQLite，与 HTTP 入口共用同一份记录"
    )
    parser.add_argument("--new", action="store_true", help="开一个新会话，不续用上次的")
    parser.add_argument("--session", metavar="ID", help="指定会话 ID（不存在则新建）")
    parser.add_argument("--list", action="store_true", help="列出会话后退出")
    parser.add_argument("--repo", metavar="PATH", help="切换被分析的代码库（记忆在本机，网页同样生效）")
    args = parser.parse_args(argv)

    # 切换优先级：命令行 > 上次在前端/终端选过的 > .env > DevMate 自身
    if args.repo:
        try:
            root = repo.set_code_root(args.repo)
        except ValueError as error:
            print(f"切换分析仓库失败：{error}")
            return 1
        repo.save_code_root(root)
        print(f"已切换分析仓库：{root}")
    else:
        repo.load_saved_code_root()

    store = MessageStore(DEFAULT_DB)

    if args.list:
        print(format_sessions(store.list_sessions(), current=None, limit=50))
        return 0

    thread_id = resolve_thread_id(store, session=args.session, force_new=args.new)
    message_count = len(store.history(thread_id))
    resumed = message_count > 0

    try:
        service = ChatService(store)
    except Exception as error:
        print(f"初始化失败：{error}")
        print("请检查 .env 里的 DASHSCOPE_API_KEY 与 DASHSCOPE_BASE_URL。")
        return 1

    print_banner(thread_id, message_count, resumed)

    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDevMate 已退出。")
            return 0

        if not question:
            continue

        command = question.lower()

        if command in {"exit", "quit", "/exit", "/quit"}:
            print(f"DevMate 已退出。历史保存在 {DEFAULT_DB}（会话 {thread_id}）")
            return 0

        if command in {"/help", "help", "?"}:
            print(HELP_TEXT)
            continue

        if command == "/sessions":
            print(format_sessions(store.list_sessions(), current=thread_id))
            continue

        if command == "/new":
            thread_id = new_thread_id()
            print(f"已开新会话：{thread_id}")
            continue

        try:
            chat_once(service, thread_id, question)
        except KeyboardInterrupt:
            # 生成中途 Ctrl+C：提问已经落库、回答还没写。补一条占位，
            # 否则历史里会出现连续两条 human，下一轮拼上下文时消息角色不交替。
            store.append(thread_id, "ai", "（本轮被用户中断，没有生成回答）")
            print("\n[本轮已中断，提问已记录]")
            continue
        except Exception as error:
            store.append(thread_id, "ai", f"（本轮生成失败：{error}）")
            print(f"\n运行过程中出现错误：{error}")


if __name__ == "__main__":
    sys.exit(main())
