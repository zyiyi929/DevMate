# test_workflow.py
# 测试 DevMate 正式 LangGraph 工作流

from src.project.workflow import invoke_devmate


if __name__ == "__main__":

    # 测试问题
    question = "请查询当前 Python 版本和操作系统信息。"

    # 调用正式工作流
    answer = invoke_devmate(question)

    # 输出回答
    print("\n===== DevMate 工作流回答 =====")
    print(answer)