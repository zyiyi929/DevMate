"""DevMate 本地知识库包。

统一在这里计算项目路径，避免各模块依赖当前工作目录。
任何模块都可以 `from rag import PROJECT_ROOT, CHROMA_DIR, DOCUMENTS_DIR`。
"""

from pathlib import Path

# 项目根目录：rag/__init__.py 往上两层
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 知识库原始文档目录
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

# Chroma 向量数据库的持久化目录
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
