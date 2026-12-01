# main.py
# DevMate 主程序：使用 LangGraph 工作流

from src.project.workflow import invoke_devmate


# ==========================================
# 1. 主程序入口
# ==========================================

def main():

    print("=" * 50)
    print("DevMate 智能开发助手已启动！")
    print("当前使用 LangGraph 工作流")
    print("支持：普通对话、Python环境查询、本地知识库检索")
    print("输入 exit 或 quit 可以退出对话。")
    print("=" * 50)

    # 循环接收用户输入
    while True:

        question = input("\n你：").strip()

        # 判断是否退出
        if question.lower() in ["exit", "quit"]:
            print("DevMate 已退出。")
            break

        # 忽略空输入
        if not question:
            continue

        try:

            print("\nDevMate 正在思考...\n")

            # 调用 LangGraph 工作流
            answer = invoke_devmate(question)

            # 输出回答
            print("DevMate：")
            print(answer)

        except Exception as e:

            # 输出错误信息
            print(f"运行过程中出现错误：{e}")


# ==========================================
# 2. 程序启动
# ==========================================

if __name__ == "__main__":
    main()