
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


# 1. 定义一个工具：获取当前 Python 运行环境
@tool
def get_python_environment() -> str:
    """获取当前项目使用的 Python 版本和运行目录。"""
    python_version = sys.version.split()[0]
    project_directory = os.getcwd()

    return (
        f"当前 Python 版本：{python_version}\n"
        f"当前项目目录：{project_directory}"
    )


# 2. 创建 Agent
def build_agent():
    # 加载项目根目录下的 .env 配置
    load_dotenv()

    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    model_name = os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus")

    # 检查模型配置是否完整
    if not api_key or not base_url:
        raise ValueError("请检查 .env 文件中的模型配置！")

    # 初始化 Qwen 大模型
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0.7,
        timeout=30,
        max_retries=2
    )

    # 将工具交给 Agent，由 Agent 自主决定是否调用
    agent = create_agent(
        model=llm,
        tools=[get_python_environment],
        system_prompt=(
            "你是 DevMate，一个专业、友好的 AI 开发助手。"
            "请使用中文回答用户问题。"
            "当用户询问当前 Python 版本或项目运行环境时，"
            "应调用 get_python_environment 工具获取真实信息。"
        )
    )

    return agent
