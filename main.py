
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage

from project.agent import build_agent


def main():
    try:
        # 1. 初始化 Agent
        agent = build_agent()

        print("=" * 50)
        print("DevMate Agent 智能助手已启动！")
        print("输入 exit 或 quit 可以退出对话。")
        print("=" * 50)

        # 2. 保存完整对话历史，包括工具调用消息
        conversation_history = []

        # 3. 循环接收用户问题
        while True:
            question = input("\n你：").strip()

            if question.lower() in ["exit", "quit"]:
                print("\nDevMate：本次对话结束，再见！")
                break

            if not question:
                print("请输入有效的问题！")
                continue

            try:
                print("\nDevMate 正在思考...\n")

                # 4. 将历史消息和当前问题交给 Agent
                result = agent.invoke({
                    "messages": conversation_history + [
                        HumanMessage(content=question)
                    ]
                })

                # 5. 保存 Agent 返回的完整消息历史
                conversation_history = result["messages"]

                # 6. 获取 Agent 最终回答
                final_message = conversation_history[-1]

                if isinstance(final_message, AIMessage):
                    print("DevMate：")
                    print(final_message.content)
                else:
                    print("DevMate：暂时没有生成最终回答。")

            except Exception as e:
                print("本次请求失败：", str(e))

    except Exception as e:
        print("Agent 初始化失败：", str(e))


if __name__ == "__main__":
    main()
