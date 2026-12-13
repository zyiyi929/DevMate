# tests/conftest.py
# 让 tests/ 能导入 src.project 与 rag，并提供隔离的假项目目录 / 假向量库。

import os
import sys
from pathlib import Path

import pytest

# Chroma 默认会发匿名使用统计，测试环境关掉，避免离线跑测试时卡在网络
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# 不读本机记住的仓库选择：否则跑测试会受"上次在前端切到哪个仓库"影响
os.environ["DEVMATE_IGNORE_SAVED_ROOT"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# pytest 默认只把 tests/ 加进 sys.path，这里手动补上项目根目录
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """造一个假的“项目根目录”，并把工具层的 PROJECT_ROOT 指过去。

    这样工具测试完全不依赖真实仓库内容，也不会因为仓库改文件而失败。
    """

    from src.project import repo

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

    monkeypatch.setattr(repo, "_override", root.resolve())

    return root


class FakeEmbeddings:
    """确定性假向量：不联网、同一文本得到同一向量、不同文本向量不同。

    只需要满足 Embeddings 接口（embed_documents / embed_query），
    就能让 Chroma 在本地临时目录里真正跑起来——入库、统计、删除都是真实行为，
    唯一被替换掉的是"把文字变成向量"那一步。
    """

    size = 12

    def _vector(self, text):
        seed = sum((index + 1) * ord(char) for index, char in enumerate(text)) or 1
        return [((seed * (k + 3)) % 101) / 101.0 for k in range(self.size)]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def vector_store(tmp_path):
    """临时向量库：每个测试一份，互不干扰，不碰仓库里的 data/chroma_db。"""

    from langchain_chroma import Chroma

    return Chroma(
        collection_name="devmate_test",
        embedding_function=FakeEmbeddings(),
        persist_directory=str(tmp_path / "chroma_test"),
    )
