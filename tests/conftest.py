# tests/conftest.py
# 让 tests/ 能导入 src.project 与 rag，并提供隔离的假项目目录。

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# pytest 默认只把 tests/ 加进 sys.path，这里手动补上项目根目录
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """造一个假的“项目根目录”，并把工具层的 PROJECT_ROOT 指过去。

    这样工具测试完全不依赖真实仓库内容，也不会因为仓库改文件而失败。
    """

    from src.project import tools

    root = tmp_path / "fake_project"
    root.mkdir()

    (root / "README.md").write_text("# demo\n\n关键词：LangGraph\n", encoding="utf-8")
    (root / "main.py").write_text(
        "import os\n\ndef main():\n    print('hello')\n",
        encoding="utf-8",
    )

    package = root / "pkg"
    package.mkdir()
    (package / "core.py").write_text(
        "def compute(value):\n    return value * 2\n",
        encoding="utf-8",
    )
    (package / "ignored.md").write_text("MemorySaver 也出现在这里\n", encoding="utf-8")

    # 应被忽略的目录：里面有同名关键词，但不应出现在结果里
    venv = root / ".venv"
    venv.mkdir()
    (venv / "secret.py").write_text("MemorySaver inside venv\n", encoding="utf-8")

    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "junk.py").write_text("MemorySaver inside pycache\n", encoding="utf-8")

    monkeypatch.setattr(tools, "PROJECT_ROOT", root)

    return root
