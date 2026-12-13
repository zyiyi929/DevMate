# src/project/tools.py
# DevMate 工具层：Python 环境查询、知识库检索、代码库只读分析
# 所有工具只在这里定义一次，workflow.py 与 agent.py 都从这里取，避免重复实现。

import platform
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool

from rag.retrieval import search_documents
from src.project.code_index import build_index
from src.project.code_index import find_callers as find_callers_index
from src.project.code_index import find_definitions
from src.project.repo import get_code_root

# ==========================================
# 1. 常量与安全边界
# ==========================================

# .env 仍要在导入时加载，保证 get_code_root() 第一次被调用时环境变量已就位
load_dotenv()

# 被分析的代码库根目录现在来自 src/project/repo.py：默认本仓库，
# 可由 .env 的 DEVMATE_PROJECT_ROOT 指向外部仓库，也可以由前端/接口在运行时切换。
# 关键变化：不再是 import 时定死的常量，每次工具调用通过 get_code_root() 现取，
# 换仓库不需要重启进程。只读白名单、目录树、搜索、读文件都以它返回的路径为边界。

# 遍历目录时跳过的目录（虚拟环境、版本库、缓存、向量库等）
IGNORED_DIRS = {
    ".git",
    ".venv",
    ".vscode",
    ".idea",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "chroma_db",
}

# 搜索代码时默认关注的后缀
CODE_SUFFIXES = (
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
    ".html",
    ".css",
    ".js",
)

# 常见内置函数名：查调用点时噪声很大，结果里加一句提示
BUILTIN_CALL_NAMES = {
    "print", "len", "range", "str", "int", "float", "list", "dict", "set",
    "tuple", "open", "enumerate", "zip", "sorted", "sum", "min", "max", "abs",
}

# 单次扫描/读取的上限，防止模型把整个仓库读进上下文
MAX_SCAN_FILES = 500
MAX_STRUCTURE_LINES = 150
MAX_SEARCH_RESULTS = 30
MAX_FILE_BYTES = 512_000


def _resolve_path(relative_path: str) -> Path:
    """把用户给的路径解析成项目内的绝对路径，并阻止越界访问。"""

    root = get_code_root()
    target = (root / relative_path).resolve()

    # 只允许访问项目目录内部，防止 ../ 跳出根目录
    if target != root and not target.is_relative_to(root):
        raise ValueError(f"只能访问项目目录 {root} 内的路径")

    return target


def _display_path(path: Path) -> str:
    """把绝对路径转成相对项目根目录的展示形式。"""

    root = get_code_root()

    if path == root:
        return "."

    return path.relative_to(root).as_posix()


# ==========================================
# 2. 工具：Python 运行环境
# ==========================================

@tool
def get_python_environment() -> str:
    """查询当前 Python 版本、操作系统、工作目录和项目根目录。"""

    try:
        return (
            f"Python 版本：{platform.python_version()}\n"
            f"操作系统：{platform.platform()}\n"
            f"当前工作目录：{Path.cwd()}\n"
            f"当前分析的代码库：{get_code_root()}"
        )
    except Exception as error:
        return f"工具执行失败：{error}"


# ==========================================
# 3. 工具：知识库检索
# ==========================================

@tool
def search_knowledge_base(query: str) -> str:
    """检索 DevMate 本地技术文档知识库（Chroma 向量库），返回最相关的文档片段及来源。
    适用于 Python 等技术知识问题，不适用于查询项目代码。"""

    try:
        documents = search_documents(query, k=2)

        if not documents:
            return "知识库没有检索到相关内容。"

        results = []

        for index, doc in enumerate(documents, start=1):

            if hasattr(doc, "page_content"):
                source = doc.metadata.get("source", "未知来源")
                results.append(
                    f"资料片段 {index}：\n"
                    f"来源：{source}\n"
                    f"内容：{doc.page_content}"
                )
            else:
                results.append(str(doc))

        return "\n\n".join(results)

    except Exception as error:
        return (
            f"知识库检索失败：{error}\n"
            "提示：若向量库尚未建立，请先在项目根目录运行 python build_knowledge_base.py"
        )


# ==========================================
# 4. 工具：项目目录结构
# ==========================================

@tool
def list_project_structure(relative_path: str = ".", max_depth: int = 3) -> str:
    """查看项目（或指定子目录）的目录结构，返回树形文本。
    relative_path 相对项目根目录，默认整个项目；max_depth 控制递归层数，默认 3（最多 5）。
    只读操作，不会修改任何文件。"""

    try:
        root = _resolve_path(relative_path)

        if not root.exists():
            return f"路径不存在：{relative_path}"

        if root.is_file():
            return f"{relative_path} 是一个文件，请改用 read_file 读取内容。"

        depth_limit = max(1, min(int(max_depth), 5))
        lines = [f"{_display_path(root)}/"]
        state = {"count": 0, "truncated": False, "files": 0}

        def walk(directory: Path, prefix: str, depth: int) -> None:

            if state["truncated"]:
                return

            try:
                entries = sorted(
                    directory.iterdir(),
                    key=lambda item: (item.is_file(), item.name.lower())
                )
            except PermissionError:
                lines.append(f"{prefix}（无访问权限）")
                return

            entries = [
                entry for entry in entries
                if not (entry.is_dir() and entry.name in IGNORED_DIRS)
            ]

            for index, entry in enumerate(entries):

                if state["count"] >= MAX_STRUCTURE_LINES:
                    state["truncated"] = True
                    return

                is_last = index == len(entries) - 1
                branch = "└── " if is_last else "├── "

                if entry.is_dir():
                    lines.append(f"{prefix}{branch}{entry.name}/")
                    state["count"] += 1

                    if depth < depth_limit:
                        walk(
                            entry,
                            prefix + ("    " if is_last else "│   "),
                            depth + 1
                        )
                else:
                    lines.append(f"{prefix}{branch}{entry.name}")
                    state["count"] += 1
                    state["files"] += 1

        walk(root, "", 1)

        if state["truncated"]:
            lines.append(f"...（已达 {MAX_STRUCTURE_LINES} 行上限，可调小 max_depth 或指定子目录）")

        lines.append(f"\n共列出 {state['count']} 项，其中文件 {state['files']} 个。")

        return "\n".join(lines)

    except Exception as error:
        return f"目录读取失败：{error}"


# ==========================================
# 5. 工具：代码关键字搜索
# ==========================================

@tool
def search_code(keyword: str, relative_path: str = ".", max_results: int = 20) -> str:
    """在项目文件内容中按关键字搜索（类似 grep），返回“文件:行号: 内容”。
    keyword 必填，不区分大小写；relative_path 指定搜索范围，默认整个项目；
    max_results 限制返回条数，默认 20。只读操作。"""

    try:
        keyword = (keyword or "").strip()

        if not keyword:
            return "关键词不能为空。"

        root = _resolve_path(relative_path)

        if not root.exists():
            return f"路径不存在：{relative_path}"

        limit = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        needle = keyword.lower()

        matches = []
        scanned = 0
        state = {"stopped": False, "truncated": False}

        files = [root] if root.is_file() else root.rglob("*")

        for file_path in files:

            if state["stopped"]:
                break

            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in CODE_SUFFIXES:
                continue

            # 只按仓库内的相对路径判断是否跳过。用绝对路径会把"分析目标本身位于
            # .venv / node_modules 下"的整棵树误判成该跳过，搜出 0 条还以为是没写。
            try:
                relative_parts = file_path.relative_to(root).parts
            except ValueError:
                continue

            if any(part in IGNORED_DIRS for part in relative_parts):
                continue

            if file_path.stat().st_size > MAX_FILE_BYTES:
                continue

            scanned += 1

            if scanned > MAX_SCAN_FILES:
                state["stopped"] = True
                state["truncated"] = True
                break

            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            for line_number, line in enumerate(text.splitlines(), start=1):

                if needle in line.lower():
                    matches.append(
                        f"{_display_path(file_path)}:{line_number}: {line.strip()[:160]}"
                    )

                    if len(matches) >= limit:
                        state["stopped"] = True
                        break

        # 大仓库很常见，扫到上限必须说出来，不能让"没搜到"和"没搜完"看起来一样
        tail = (
            f"\n提示：已扫描到 {MAX_SCAN_FILES} 个文件上限，这个仓库可能没搜完，"
            "可传 relative_path 缩小范围。"
            if state["truncated"]
            else ""
        )

        if not matches:
            return f"在 {relative_path} 范围内未找到包含“{keyword}”的内容（已扫描 {scanned} 个文件）。" + tail

        header = f"在 {relative_path} 范围内找到 {len(matches)} 处匹配（已扫描 {scanned} 个文件）："
        return header + "\n" + "\n".join(matches) + tail

    except Exception as error:
        return f"代码搜索失败：{error}"


# ==========================================
# 6. 工具：读取文件内容
# ==========================================

@tool
def read_file(relative_path: str, start_line: int = 1, max_lines: int = 150) -> str:
    """读取项目内某个文本文件的内容，按行返回并带行号。
    relative_path 相对项目根目录（如 src/project/workflow.py）；
    start_line 起始行，默认第 1 行；max_lines 最多读取行数，默认 150。只读操作。"""

    try:
        target = _resolve_path(relative_path)

        if not target.exists():
            return f"文件不存在：{relative_path}"

        if target.is_dir():
            return f"{relative_path} 是目录，请改用 list_project_structure 查看结构。"

        if target.stat().st_size > MAX_FILE_BYTES:
            return f"文件过大（超过 {MAX_FILE_BYTES} 字节），请改用 search_code 定位后分段读取。"

        try:
            text = target.read_text(encoding="utf-8", errors="ignore")
        except OSError as error:
            return f"文件读取失败：{error}"

        lines = text.splitlines()
        total = len(lines)

        start = max(1, int(start_line))
        end = min(total, start + max(0, int(max_lines) - 1))

        if start > total:
            return f"起始行 {start} 超出文件总行数 {total}。"

        body = "\n".join(
            f"{number:>4} | {lines[number - 1]}"
            for number in range(start, end + 1)
        )

        return (
            f"文件：{_display_path(target)}\n"
            f"总行数：{total}\n"
            f"当前显示：第 {start}-{end} 行\n"
            f"---\n{body}"
        )

    except Exception as error:
        return f"文件读取失败：{error}"


# ==========================================
# 7. 工具：AST 符号索引（跨文件查定义与调用）
# ==========================================

@tool
def find_symbol(name: str) -> str:
    """按名字查找函数/类/方法的定义位置（基于 AST 解析，比关键字搜索准确）。
    name 可以是函数名，也可以是 Class.method 形式。只读操作。"""

    try:
        index = build_index()
        hits = find_definitions(index, name.strip())

        if not hits:
            return (
                f"没有找到名为“{name}”的定义（已解析 {index['files']} 个 .py 文件）。"
                "可能是拼写不同或定义在其他语言的文件里，可改用 search_code 按关键字搜。"
            )

        lines = [f"已解析 {index['files']} 个 .py 文件，找到 {len(hits)} 处定义："]

        if index.get("truncated"):
            lines.append(
                f"提示：文件数已到 {MAX_INDEX_FILES} 上限，这个仓库可能没被完整索引，"
                "更准的定位请配合 search_code 使用。"
            )

        for item in hits[:MAX_SEARCH_RESULTS]:
            span = f"{item['lineno']}-{item['end_lineno']}" if item["end_lineno"] else str(item["lineno"])
            lines.append(
                f"- {item['qualname']}（{item['kind']}）{item['file']}:{span} 行"
                + (f"\n  说明：{item['doc']}" if item["doc"] else "")
            )

        if len(hits) > MAX_SEARCH_RESULTS:
            lines.append(f"...（还有 {len(hits) - MAX_SEARCH_RESULTS} 处未显示）")

        return "\n".join(lines)

    except Exception as error:
        return f"符号查找失败：{error}"


@tool
def find_callers(name: str) -> str:
    """查某个函数/方法在项目里被哪些地方调用（基于 AST 调用点，支持跨文件）。
    name 填被调用的函数名。只读操作。"""

    try:
        index = build_index()
        hits = find_callers_index(index, name.strip())

        if not hits:
            return (
                f"没有找到对“{name}”的调用（已解析 {index['files']} 个 .py 文件）。"
                "如果它是被动态调用或从外部注入的，AST 看不到，可以改用 search_code 搜字符串。"
            )

        grouped = {}
        for item in hits:
            grouped.setdefault(item["file"], []).append(item)

        lines = [f"已解析 {index['files']} 个 .py 文件，找到 {len(hits)} 处调用："]

        if index.get("truncated"):
            lines.append(
                f"提示：文件数已到 {MAX_INDEX_FILES} 上限，这个仓库可能没被完整索引，"
                "更准的定位请配合 search_code 使用。"
            )
        shown = 0

        for file, items in grouped.items():
            if shown >= MAX_SEARCH_RESULTS:
                break

            header_added = False

            for item in items:
                if shown >= MAX_SEARCH_RESULTS:
                    break

                if not header_added:
                    lines.append(f"{file}：")
                    header_added = True

                lines.append(f"- 第 {item['lineno']} 行（在 {item['context']} 内）")
                shown += 1

        if len(hits) > shown:
            lines.append(f"...（还有 {len(hits) - shown} 处未显示，可指定更精确的名字或改用 search_code）")

        if name.strip() in BUILTIN_CALL_NAMES:
            lines.append("提示：这是 Python 内置函数，调用点通常很多，结果仅供参考。")

        return "\n".join(lines)

    except Exception as error:
        return f"调用点查找失败：{error}"


# ==========================================
# 8. 工具集合与系统提示词
# ==========================================

tools = [
    get_python_environment,
    search_knowledge_base,
    list_project_structure,
    search_code,
    read_file,
    find_symbol,
    find_callers,
]

SYSTEM_PROMPT = (
    "你是 DevMate，一个面向开发学习与软件开发场景的智能技术助手。\n"
    "你可以使用以下工具：\n"
    "- get_python_environment：查询运行环境（Python 版本、系统、目录）\n"
    "- search_knowledge_base：检索本地技术文档知识库\n"
    "- list_project_structure：查看项目目录结构\n"
    "- search_code：在项目代码中按关键字搜索，定位函数、类、变量\n"
    "- read_file：读取项目内某个文件的具体内容\n"
    "- find_symbol：按名字查函数/类的定义位置（AST 解析，比关键字搜索准确）\n"
    "- find_callers：查某个函数被哪些地方调用（AST 调用点，支持跨文件）\n"
    "使用规则：\n"
    "1. 涉及本地技术文档的问题，先检索知识库，再依据检索结果回答。\n"
    "2. 涉及“这个函数在哪定义”的问题，先用 find_symbol；涉及“谁调用了它”的问题，用 find_callers。\n"
    "3. 只有 find_symbol / find_callers 找不到时，才退回 search_code 做字面搜索，并在回答里说明这一步的局限。\n"
    "4. 需要看具体代码实现时，用 read_file 读取 find_symbol 给出的行号附近内容。\n"
    "5. 只依据工具返回的真实内容陈述，不要虚构文件路径、行号、函数名或检索结果。\n"
    "6. 工具返回“未找到”或“执行失败”时，如实说明，并给出可行的下一步建议。\n"
    "7. 所有工具都是只读的，不要声称已经修改、删除或执行了任何文件。\n"
    "8. 结合当前会话历史理解用户的指代，用中文清晰、准确地回答。"
)


def build_system_prompt() -> str:
    """固定提示词 + 当前分析目标。

    前端可以随时换仓库，模型如果只看到"这个项目"就分不清在分析谁；
    把根目录塞进系统提示（不写历史），回答里就能说出具体仓库。
    """

    return (
        f"{SYSTEM_PROMPT}\n"
        f"当前分析的代码库根目录：{get_code_root()}（工具返回的路径都相对这个目录）。"
    )
