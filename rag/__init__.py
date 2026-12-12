"""DevMate 本地知识库包。

统一在这里计算项目路径，避免各模块依赖当前工作目录。
任何模块都可以 `from rag import PROJECT_ROOT, CHROMA_DIR, DOCUMENTS_DIR`。

两类根目录要分清楚：

- `PROJECT_ROOT`：DevMate **自身安装目录**，向量库、SQLite 都在它下面的 data/，
  不会因为“分析别的代码库”而搬家。
- `resolve_code_root()`：**被分析代码**的根目录，默认等于 PROJECT_ROOT，
  但可以用环境变量 `DEVMATE_PROJECT_ROOT` 指向任意仓库。
"""

import os
from pathlib import Path

# DevMate 自身安装目录：rag/__init__.py 往上两层
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 知识库原始文档目录
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

# Chroma 向量数据库的持久化目录
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

# 环境变量名：把 Agent 指到别的代码库
CODE_ROOT_ENV = "DEVMATE_PROJECT_ROOT"


def resolve_code_root(default=None) -> Path:
    """返回“要分析的代码库”根目录。

    默认是本仓库；设置 `DEVMATE_PROJECT_ROOT` 后指向外部代码库——
    这样同一个 Agent 可以对着任意仓库做只读分析，不必把代码拷进来。

    路径不存在时直接报错，而不是悄悄退回默认值：指向错目录却以为在分析目标仓库，
    比启动失败更难排查。
    """

    raw = os.getenv(CODE_ROOT_ENV, "").strip()

    if not raw:
        return Path(default or PROJECT_ROOT)

    target = Path(raw).expanduser().resolve()

    if not target.is_dir():
        raise ValueError(f"{CODE_ROOT_ENV} 指向的目录不存在：{target}")

    return target
