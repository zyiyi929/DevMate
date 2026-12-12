"""第一阶段：连接 Qwen（通义千问）大模型。

在 D:\\project 目录下运行：
    uv run python src/project/chat_qwen.py --check   # 离线自检，不联网、不花钱
    uv run python src/project/chat_qwen.py           # 单次示例调用，验证连通
    uv run python src/project/chat_qwen.py --chat    # 交互式聊天，可连续输入问题
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# src/project/chat_qwen.py 往上两层就是项目根目录 D:\project
ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.7-flash"

# 把 .env 的键值对读入 os.environ；默认不覆盖系统里已有的同名变量
load_dotenv(ENV_FILE)


def read_config() -> dict[str, str]:
    """集中读取配置，让"哪些值可以改"一眼看清。"""
    return {
        "api_key": os.getenv("DASHSCOPE_API_KEY", "").strip(),
        "base_url": os.getenv("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL),
        "model": os.getenv("DASHSCOPE_MODEL", DEFAULT_MODEL),
    }


def build_llm(config: dict[str, str]) -> ChatOpenAI:
    """用 LangChain 的 ChatOpenAI 连接百炼的 OpenAI 兼容接口。"""
    return ChatOpenAI(
        api_key=config["api_key"],        # 身份：谁在调用
        base_url=config["base_url"],      # 地址：去哪个服务、哪个地域
        model=config["model"],            # 模型：用哪个 Qwen
        temperature=0.7,                  # 随机性，0 表示尽量确定
        timeout=30,                       # 超时保护，避免请求一直卡住
        max_retries=2,                    # 网络抖动时自动重试
        use_responses_api=False,          # 百炼兼容 chat/completions，不是 responses
    )


def check(config: dict[str, str]) -> bool:
    """离线自检：不联网，先把配置类错误排掉。"""
    print("=== 离线自检 ===")
    print(f"项目根目录   : {ROOT}")
    print(f".env 是否存在: {ENV_FILE.exists()}")

    if not config["api_key"]:
        print("[FAIL] 未读到 DASHSCOPE_API_KEY")
        print("       请先执行 Copy-Item .env.example .env，再填入真实 API Key")
        return False

    key = config["api_key"]
    print(f"API Key      : {key[:6]}...{key[-4:]}（中间已隐藏）")
    print(f"Base URL     : {config['base_url']}")
    print(f"Model        : {config['model']}")

    if not key.startswith("sk-"):
        print("[FAIL] API Key 格式看起来不对，百炼 Key 通常以 sk- 开头")
        return False
    if "compatible-mode/v1" not in config["base_url"]:
        print("[FAIL] base_url 不是 OpenAI 兼容地址，应包含 compatible-mode/v1")
        return False
    if not config["base_url"].startswith("https://"):
        print("[FAIL] base_url 必须以 https:// 开头")
        return False

    try:
        build_llm(config)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] ChatOpenAI 构造失败：{type(exc).__name__}: {exc}")
        return False

    print("[OK] 配置齐全，ChatOpenAI 构造成功，可以发起真实调用")
    return True


def chat(config: dict[str, str]) -> None:
    """发起第一次真实对话。"""
    llm = build_llm(config)
    messages = [
        SystemMessage(content="你是一位耐心的编程导师，用简洁的中文回答问题。"),
        HumanMessage(content="请用一句话解释：什么是大语言模型？"),
    ]

    print("\n>>> 正在请求模型 ...\n")
    response = llm.invoke(messages)

    print("=== 模型回复 ===")
    print(response.content)

    metadata = response.response_metadata or {}
    print("\n=== 本次调用信息 ===")
    print(f"实际模型  : {metadata.get('model_name', '未返回')}")
    usage = metadata.get("token_usage") or metadata.get("usage")
    if usage:
        print(f"Token 用量: {usage}")


def interactive_chat(config: dict[str, str]) -> None:
    """基础聊天程序：在终端输入问题，连续获得模型回答。

    多轮对话最朴素的实现：把历史消息完整保存在 messages 列表里，
    每轮都把整份历史一起发给模型。后面引入"对话记忆"就是为了解决
    历史越来越长、token 越来越多的问题。
    """
    llm = build_llm(config)
    messages = [
        SystemMessage(content="你是一位耐心的编程导师，用简洁的中文回答问题。"),
    ]

    print("\n=== 基础聊天（输入 exit / quit 退出）===")
    while True:
        try:
            question = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出对话。")
            return
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "退出"}:
            print("已退出对话。")
            return

        messages.append(HumanMessage(content=question))
        try:
            response = llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] 本轮调用失败：{type(exc).__name__}: {exc}")
            messages.pop()  # 失败的问题不留在历史里，避免污染后续轮次
            continue

        print(f"Qwen > {response.content}")
        messages.append(AIMessage(content=response.content))


def main() -> None:
    parser = argparse.ArgumentParser(description="第一阶段：连接 Qwen 大模型")
    parser.add_argument(
        "--check",
        action="store_true",
        help="只做本地配置自检，不调用模型",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="进入交互式聊天，可连续输入问题",
    )
    args = parser.parse_args()

    config = read_config()
    if not check(config):
        sys.exit(1)
    if args.check:
        return
    if args.chat:
        interactive_chat(config)
        return

    try:
        chat(config)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[FAIL] 调用失败：{type(exc).__name__}: {exc}")
        print("排查顺序：")
        print("  1) Key 是否有效、是否欠费或未开通百炼")
        print("  2) Key 与 base_url 是否属于同一地域（跨地域会报 401）")
        print("  3) 模型 ID 是否在当前地域可用")
        print("  4) 网络 / 代理 / 防火墙是否拦截 dashscope.aliyuncs.com")
        sys.exit(1)


if __name__ == "__main__":
    main()
