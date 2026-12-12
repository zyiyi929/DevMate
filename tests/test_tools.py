# tests/test_tools.py
# 工具层单测：全部离线，不调用任何模型或 Embedding 接口。

import pytest

from rag import PROJECT_ROOT, resolve_code_root
from src.project import tools
from src.project.tools import (
    find_callers,
    find_symbol,
    get_python_environment,
    list_project_structure,
    read_file,
    search_code,
)


# ==========================================
# 1. 环境查询
# ==========================================

def test_environment_reports_version_and_root(sandbox):
    text = get_python_environment.invoke({})

    assert "Python 版本：" in text
    assert "项目根目录：" in text
    # 根目录应指向 fixture 造的假目录，说明 monkeypatch 生效
    assert str(sandbox) in text


# ==========================================
# 2. 目录结构
# ==========================================

def test_structure_lists_dirs_and_files(sandbox):
    text = list_project_structure.invoke({"relative_path": ".", "max_depth": 2})

    assert "main.py" in text
    assert "README.md" in text
    assert "pkg/" in text
    assert "共列出" in text


def test_structure_skips_ignored_dirs(sandbox):
    text = list_project_structure.invoke({"relative_path": ".", "max_depth": 3})

    assert ".venv" not in text
    assert "__pycache__" not in text


def test_structure_depth_one_hides_nested_children(sandbox):
    text = list_project_structure.invoke({"relative_path": ".", "max_depth": 1})

    assert "pkg/" in text
    # core.py 在第二层，depth=1 时不应展开
    assert "core.py" not in text


def test_structure_depth_is_clamped(sandbox):
    # 传 999 应被夹到上限 5，而不是无节制递归
    text = list_project_structure.invoke({"relative_path": ".", "max_depth": 999})

    assert "core.py" in text
    assert "目录读取失败" not in text


def test_structure_on_file_suggests_read_file(sandbox):
    text = list_project_structure.invoke({"relative_path": "main.py"})

    assert "是一个文件" in text
    assert "read_file" in text


def test_structure_missing_path(sandbox):
    text = list_project_structure.invoke({"relative_path": "no_such_dir"})

    assert "路径不存在" in text


@pytest.mark.parametrize("escape", ["../", "..", "../../Windows"])
def test_structure_rejects_escape(sandbox, escape):
    text = list_project_structure.invoke({"relative_path": escape})

    assert "只能访问项目目录" in text


# ==========================================
# 3. 代码搜索
# ==========================================

def test_search_code_finds_keyword(sandbox):
    text = search_code.invoke({"keyword": "compute", "relative_path": "pkg"})

    assert "pkg/core.py:1" in text
    assert "找到 1 处匹配" in text


def test_search_code_is_case_insensitive(sandbox):
    text = search_code.invoke({"keyword": "LANGGRAPH", "relative_path": "."})

    assert "README.md" in text


def test_search_code_ignores_venv_hits(sandbox):
    """`.venv` 里有 MemorySaver，但结果里不该出现，否则模型会读到垃圾内容。"""

    text = search_code.invoke({"keyword": "MemorySaver", "relative_path": "."})

    assert ".venv" not in text
    assert "__pycache__" not in text
    assert "pkg/ignored.md" in text


def test_search_code_respects_max_results(sandbox):
    text = search_code.invoke({"keyword": "e", "relative_path": ".", "max_results": 2})

    assert len([line for line in text.splitlines()[1:] if ":" in line]) == 2


def test_search_code_no_match_message(sandbox):
    text = search_code.invoke({"keyword": "不存在的关键词xyz", "relative_path": "."})

    assert "未找到" in text
    assert "已扫描" in text


def test_search_code_empty_keyword(sandbox):
    assert "关键词不能为空" in search_code.invoke({"keyword": "   "})


def test_search_code_rejects_escape(sandbox):
    text = search_code.invoke({"keyword": "root", "relative_path": ".."})

    assert "只能访问项目目录" in text


# ==========================================
# 4. 读取文件
# ==========================================

def test_read_file_returns_numbered_lines(sandbox):
    text = read_file.invoke({"relative_path": "pkg/core.py"})

    assert "总行数：2" in text
    assert "1 | def compute(value):" in text
    assert "2 |     return value * 2" in text


def test_read_file_respects_start_line_and_window(sandbox):
    text = read_file.invoke(
        {"relative_path": "pkg/core.py", "start_line": 2, "max_lines": 1}
    )

    assert "第 2-2 行" in text
    assert "def compute" not in text
    assert "return value * 2" in text


def test_read_file_start_beyond_total(sandbox):
    text = read_file.invoke({"relative_path": "pkg/core.py", "start_line": 99})

    assert "超出文件总行数" in text


def test_read_file_on_directory(sandbox):
    text = read_file.invoke({"relative_path": "pkg"})

    assert "是目录" in text
    assert "list_project_structure" in text


def test_read_file_missing(sandbox):
    assert "文件不存在" in read_file.invoke({"relative_path": "nope.py"})


def test_read_file_rejects_escape(sandbox):
    text = read_file.invoke({"relative_path": "../outside.txt"})

    assert "只能访问项目目录" in text


def test_read_file_blocks_oversized_file(sandbox, monkeypatch):
    monkeypatch.setattr(tools, "MAX_FILE_BYTES", 10)

    text = read_file.invoke({"relative_path": "main.py"})

    assert "文件过大" in text
    assert "search_code" in text


def test_read_file_survives_broken_utf8(sandbox):
    """非 UTF-8 字节不应让工具抛异常，而应尽量解码后返回。"""

    broken = sandbox / "broken.txt"
    broken.write_bytes("正常内容".encode("utf-8") + b"\xff\xfe\x00bad")

    text = read_file.invoke({"relative_path": "broken.txt"})

    assert "正常内容" in text
    assert "文件读取失败" not in text


# ==========================================
# 5. 工具注册表与提示词一致性
# ==========================================

def test_all_tools_registered():
    names = [tool.name for tool in tools.tools]

    assert names == [
        "get_python_environment",
        "search_knowledge_base",
        "list_project_structure",
        "search_code",
        "read_file",
        "find_symbol",
        "find_callers",
    ]


def test_system_prompt_mentions_every_tool():
    """新增工具却忘了写进提示词，会让模型不知道它有这个能力——这里守住。"""

    for tool in tools.tools:
        assert tool.name in tools.SYSTEM_PROMPT, f"提示词缺少工具：{tool.name}"


# ==========================================
# 6. AST 符号工具（走工具的默认根目录注入）
# ==========================================

def test_find_symbol_reports_file_and_lines(sandbox):
    text = find_symbol.invoke({"name": "compute"})

    assert "pkg/core.py:1" in text
    assert "function" in text


def test_find_symbol_unknown_name_suggests_search_code(sandbox):
    text = find_symbol.invoke({"name": "not_there"})

    assert "没有找到" in text
    assert "search_code" in text


def test_find_callers_finds_local_call(sandbox):
    (sandbox / "pkg" / "other.py").write_text(
        "from core import compute\n\nresult = compute(2)\n", encoding="utf-8"
    )

    text = find_callers.invoke({"name": "compute"})

    assert "pkg/other.py" in text
    assert "第 3 行" in text


# ==========================================
# 6. AST 符号工具（走工具的默认根目录注入）
# ==========================================

def test_find_symbol_reports_file_and_lines(sandbox):
    text = find_symbol.invoke({"name": "compute"})

    assert "pkg/core.py:1" in text
    assert "function" in text


def test_find_symbol_unknown_name_suggests_search_code(sandbox):
    text = find_symbol.invoke({"name": "not_there"})

    assert "没有找到" in text
    assert "search_code" in text


def test_find_callers_finds_local_call(sandbox):
    (sandbox / "pkg" / "other.py").write_text(
        "from core import compute\n\nresult = compute(2)\n", encoding="utf-8"
    )

    text = find_callers.invoke({"name": "compute"})

    assert "pkg/other.py" in text
    assert "第 3 行" in text


# ==========================================
# 10. 被分析代码库的根目录可配置
# ==========================================

def test_resolve_code_root_uses_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(tmp_path))

    assert resolve_code_root() == tmp_path.resolve()


def test_resolve_code_root_falls_back_to_package_root(monkeypatch):
    monkeypatch.delenv("DEVMATE_PROJECT_ROOT", raising=False)

    assert resolve_code_root() == PROJECT_ROOT


def test_resolve_code_root_rejects_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(tmp_path / "no_such_dir"))

    with pytest.raises(ValueError):
        resolve_code_root()


# ==========================================
# 10. 被分析代码库的根目录可配置
# ==========================================

def test_resolve_code_root_uses_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(tmp_path))

    assert resolve_code_root() == tmp_path.resolve()


def test_resolve_code_root_falls_back_to_package_root(monkeypatch):
    monkeypatch.delenv("DEVMATE_PROJECT_ROOT", raising=False)

    assert resolve_code_root() == PROJECT_ROOT


def test_resolve_code_root_rejects_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(tmp_path / "no_such_dir"))

    with pytest.raises(ValueError):
        resolve_code_root()
