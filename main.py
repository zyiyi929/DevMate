
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


def main():
    # 1. 加载 .env 配置
    load_dotenv()

    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    # 换模型
    model_name = os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus")

    if not api_key or not base_url:
        print("错误：请检查 .env 文件配置！")
        return

    try:
        # 2. 初始化大模型
        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.7,
            timeout=30,
            max_retries=2
        )

        print("=" * 50)
        print("DevMate 智能助手已启动！")
        print("输入 exit 或 quit 可以退出对话。")
        print("=" * 50)

        # 3. 创建消息列表，保存对话历史
        messages = [
            SystemMessage(
                content="你是 DevMate，一个专业、友好的 AI 开发助手。"
                        "请使用中文回答用户的问题。"
            )
        ]

        # 4. 循环接收用户问题
        while True:
            question = input("\n你：").strip()

            # 输入退出指令
            if question.lower() in ["exit", "quit"]:
                print("\nDevMate：本次对话结束，再见！")
                break

            # 忽略空输入
            if not question:
                print("请输入有效的问题！")
                continue

            # 5. 将用户问题加入历史记录
            messages.append(HumanMessage(content=question))

            try:
                print("\nDevMate 正在思考...\n")

                # 6. 将完整对话历史发送给模型
                response = llm.invoke(messages)

                answer = response.content

                print("DevMate：")
                print(answer)

                # 7. 将模型回答也保存到历史记录
                messages.append(AIMessage(content=answer))

            except Exception as e:
                # 请求失败时，移除本次未成功的问题
                messages.pop()
                print("模型调用失败：", str(e))

    except Exception as e:
        print("模型初始化失败：", str(e))


if __name__ == "__main__":
    main()
