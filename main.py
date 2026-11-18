
from langchain_core.messages import HumanMessage, AIMessage

# 导入已经集成 RAG 知识库工具的 Agent
from project.agent import build_agent


def main():
    try:
        # 1. 初始化 Agent
        # Agent 内部已经包含：
        # - Python 环境查询工具
        # - 本地知识库检索工具
        agent = build_agent()

        print("=" * 50)
        print("DevMate 智能开发助手已启动！")
        print("当前支持：普通对话、Python 环境查询、本地知识库检索")
        print("输入 exit 或 quit 可以退出对话。")
        print("=" * 50)

        # 2. 保存完整对话历史，包括用户、AI 和工具消息
        conversation_history = []

        # 3. 循环接收用户问题
        while True:
            question = input("\n你：").strip()

            # 判断是否退出
            if question.lower() in ["exit", "quit"]:
                print("\nDevMate：本次对话结束，再见！")
                break

            # 跳过空输入
            if not question:
                print("请输入有效的问题！")
                continue

            try:
                print("\nDevMate 正在思考...\n")

                # 4. 将历史消息和当前问题一起交给 Agent
                result = agent.invoke({
                    "messages": conversation_history + [
                        HumanMessage(content=question)
                    ]
                })

                # 5. 保存 Agent 返回的完整消息历史
                conversation_history = result["messages"]

                # 6. 获取 Agent 最终回答
                final_message = conversation_history[-1]

                # 判断最后一条消息是否为 AI 回答
                if isinstance(final_message, AIMessage):
                    print("DevMate：")
                    print(final_message.content)
                else:
                    print("DevMate：暂时没有生成最终回答。")

            except Exception as e:
                # 单轮对话出错时，提示错误并允许继续使用
                print("本次请求失败：", str(e))

    except Exception as e:
        # Agent 初始化失败时，输出错误信息
        print("Agent 初始化失败：", str(e))


# 程序入口
if __name__ == "__main__":
    main()
