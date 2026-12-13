# src/project/code_index.py
# 基于 Python AST 的符号索引：把项目里的函数/类/方法建成一张表。
# 目的：回答"这个函数在哪定义、被谁调用"这类跨文件问题——grep 做不到。

import ast
from pathlib import Path

from src.project.repo import get_code_root

# 索引时跳过的目录（与工具层保持一致的品种）
SKIP_DIRS = {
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

MAX_INDEX_FILES = 500
MAX_FILE_BYTES = 512_000


class _Visitor(ast.NodeVisitor):
    """收集定义与调用点。

    每隔一层函数/类就压一次作用域，用 qualname 记录"谁在谁里面"，
    这样 `Class.method` 和 `outer.inner` 都能区分开。
    """

    def __init__(self, relative_path: str):
        self.file = relative_path
        self.scopes: list[str] = []
        self.definitions: list[dict] = []
        self.calls: list[dict] = []

    # ---------- 定义 ----------

    def _record_definition(self, node, kind: str) -> None:
        name = node.name
        qualname = ".".join([*self.scopes, name]) if self.scopes else name

        doc = ast.get_docstring(node) or ""
        first_line = doc.strip().splitlines()[0] if doc.strip() else ""

        self.definitions.append(
            {
                "name": name,
                "qualname": qualname,
                "kind": kind,
                "file": self.file,
                "lineno": node.lineno,
                "end_lineno": getattr(node, "end_lineno", None),
                "doc": first_line[:120],
            }
        )

    def visit_ClassDef(self, node: ast.ClassDef):
        self._record_definition(node, "class")
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._record_definition(node, "function")
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._record_definition(node, "async function")
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()

    # ---------- 调用点 ----------

    def visit_Call(self, node: ast.Call):
        name = ""

        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr

        if name:
            self.calls.append(
                {
                    "name": name,
                    "file": self.file,
                    "lineno": node.lineno,
                    "context": self.scopes[-1] if self.scopes else "<module>",
                }
            )

        self.generic_visit(node)


def _iter_python_files(root: Path):
    count = 0

    for path in sorted(root.rglob("*.py")):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue

        # 只拿「仓库内部」的相对路径判断该不该跳过。
        # 过去比对的是绝对路径，一旦分析目标本身位于 .venv / node_modules 之类的目录下，
        # 整个仓库都会被判成"该跳过"，扫出 0 个文件——看起来像没有函数，其实是没扫。
        if any(part in SKIP_DIRS for part in relative.parts):
            continue

        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue

        count += 1

        if count > MAX_INDEX_FILES:
            break

        yield path


def build_index(root=None) -> dict:
    """扫描代码库内所有 .py 文件，返回 {definitions, calls, files, truncated}。

    root 不传就取当前分析根目录——换仓库后自动跟着换，不需要重建模块。
    """

    root = Path(root) if root else get_code_root()

    definitions: list[dict] = []
    calls: list[dict] = []
    scanned = 0
    skipped: list[str] = []

    for path in _iter_python_files(root):
        relative = path.relative_to(root).as_posix()

        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as error:
            skipped.append(f"{relative}（语法错误：{error.msg}）")
            continue

        visitor = _Visitor(relative)
        visitor.visit(tree)

        definitions.extend(visitor.definitions)
        calls.extend(visitor.calls)
        scanned += 1

    return {
        "root": str(root),
        "files": scanned,
        "truncated": scanned >= MAX_INDEX_FILES,
        "skipped": skipped,
        "definitions": definitions,
        "calls": calls,
    }


def find_definitions(index: dict, name: str) -> list[dict]:
    """按名字查定义；`Class.method` 这种带点的也支持。"""

    needle = name.strip()
    if not needle:
        return []

    return [
        item for item in index["definitions"]
        if item["name"] == needle or item["qualname"] == needle
    ]


def find_callers(index: dict, name: str) -> list[dict]:
    """查谁调用了 name。排除它自己在定义里的那次（def 行不算调用）。"""

    needle = name.strip()
    if not needle:
        return []

    return [item for item in index["calls"] if item["name"] == needle]
