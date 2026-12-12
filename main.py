# main.py
# DevMate 主程序：使用 LangGraph 工作流

import time

from src.project.workflow import invoke_devmate


# ==========================================
# 1. 主程序入口
# ==========================================

def main():

    # 每个进程一个独立的会话 ID，避免不同次运行共用同一份内存记忆
    thread_id = f"cli-{int(time.time())}"

    print("=" * 50)
    print("DevMate 智能开发助手已启动！")
    print("当前使用 LangGraph 工作流")
    print("支持：普通对话、Python环境查询、本地知识库检索")
    print("      项目结构查看、代码关键字搜索、文件内容读取")
    print(f"会话 ID：{thread_id}（记忆仅保存在本次运行的内存中）")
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

            # 调用 LangGraph 工作流（同一会话内自动带上下文）
            answer = invoke_devmate(question, thread_id=thread_id)

            # 输出回答
            print("DevMate：")
            print(answer)

        except KeyboardInterrupt:

            print("\nDevMate 已退出。")
            break

        except Exception as e:

            # 输出错误信息
            print(f"运行过程中出现错误：{e}")


# ==========================================
# 2. 程序启动
# ==========================================

if __name__ == "__main__":
    main()