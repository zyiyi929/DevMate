# visualize_workflow.py
# 导出 DevMate LangGraph 工作流结构图

from src.project.workflow import devmate_graph


# ==========================================
# 1. 获取工作流结构
# ==========================================

# 获取编译后的 Graph 结构
graph_structure = devmate_graph.get_graph()


# ==========================================
# 2. 生成 Mermaid 图
# ==========================================

# 将工作流转换为 Mermaid 格式
mermaid_code = graph_structure.draw_mermaid()


# ==========================================
# 3. 输出工作流结构
# ==========================================

print("=" * 50)
print("DevMate LangGraph 工作流结构")
print("=" * 50)

print(mermaid_code)


# ==========================================
# 4. 保存工作流结构
# ==========================================

# 将 Mermaid 内容保存到文件
with open(
    "devmate_workflow.mmd",
    "w",
    encoding="utf-8"
) as file:

    file.write(mermaid_code)


print("\n工作流结构已保存到 devmate_workflow.mmd")