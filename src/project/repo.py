# src/project/repo.py
# 「被分析的代码库」根目录：运行时可切换。
#
# 过去 tools.PROJECT_ROOT 是 import 时求值的常量，想换一个仓库分析就得：
#   改 .env → 重启进程 → 刷新页面
# 前端点一下做不到，别人拿到这个项目也没法直接喂自己的仓库。
#
# 这里把根目录变成可写状态，工具层每次调用现取：
#   get_code_root()   工具层读
#   set_code_root(p)  前端 / 命令行切换
#   reset_code_root() 回到 .env 或 DevMate 自身目录
#
# 状态文件放在用户目录（~/.devmate），不写进仓库：
# 一是仓库要保持干净，二是测试里切来切去不该留下痕迹。

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from rag import PROJECT_ROOT as DEVMATE_ROOT
from rag import resolve_code_root

# 本机状态目录：切换过哪个仓库、克隆下来的仓库都在这
STATE_DIR = Path.home() / ".devmate"
SAVED_FILE = STATE_DIR / "code_root.json"
REPOS_DIR = STATE_DIR / "repos"

# git clone 只接受这几种写法，别的一律拒绝（避免把奇怪的东西递给 subprocess）
GIT_URL_PATTERN = re.compile(r"^(https?://|git@|ssh://)", re.IGNORECASE)

CLONE_TIMEOUT = 180  # 秒；国内拉 GitHub 有时很慢，但不能无限等

# 当前覆盖值。单次赋值，读方拿到的一定是完整对象，不需要加锁
_override: Path | None = None


# ==========================================
# 1. 读
# ==========================================

def get_code_root() -> Path:
    """返回当前要分析的代码库根目录。工具层所有路径都以它为边界。"""

    current = _override

    if current is not None:
        return current

    # 没有运行时覆盖时，才看 .env（每次读，改了环境变量不必重启工具）
    return resolve_code_root(DEVMATE_ROOT)


def code_root_info() -> dict:
    """给前端 / 探活接口用的描述信息。"""

    root = get_code_root()
    env_value = os.getenv("DEVMATE_PROJECT_ROOT", "").strip()

    if _override is not None:
        origin = "manual"
    elif env_value:
        origin = "env"
    else:
        origin = "default"

    return {
        "path": str(root),
        "name": root.name or root.drive or str(root),
        "origin": origin,
        "is_devmate": root == DEVMATE_ROOT.resolve(),
        "saved": SAVED_FILE.is_file(),
    }


# ==========================================
# 2. 写
# ==========================================

def set_code_root(path) -> Path:
    """把分析根目录切到 path。

    路径不存在直接报错，不做"找不到就退回默认"的兜底：
    以为在分析目标仓库、实际却在分析 DevMate 自己，比报错难查得多。
    """

    raw = str(path or "").strip().strip('"').strip("'")

    if not raw:
        raise ValueError("路径不能为空")

    target = Path(raw).expanduser()

    if not target.exists():
        raise ValueError(f"目录不存在：{target}")

    target = target.resolve()

    if not target.is_dir():
        raise ValueError(f"不是目录：{target}")

    # 盘符根 / "/" 会让目录树、搜索都变成整盘扫描，没有实用价值
    if target.parent == target:
        raise ValueError("不要把整个磁盘根目录设为分析目标，请指定具体仓库目录")

    global _override
    _override = target
    return target


def reset_code_root() -> Path:
    """清掉运行时覆盖，回到 .env 或 DevMate 自身目录。"""

    global _override
    _override = None
    return get_code_root()


# ==========================================
# 3. 持久化（可选，由入口显式调用）
# ==========================================

def save_code_root(root=None) -> Path:
    """记住这次的选择，下次启动自动用同一个仓库。"""

    target = Path(root) if root else get_code_root()

    SAVED_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAVED_FILE.write_text(
        json.dumps({"path": str(target)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_saved_code_root() -> Path | None:
    """启动时恢复上次的选择；记录失效（目录被删）就当没记过。"""

    if not SAVED_FILE.is_file():
        return None

    try:
        data = json.loads(SAVED_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    saved = str((data or {}).get("path") or "").strip()

    if not saved:
        return None

    try:
        return set_code_root(saved)
    except ValueError:
        # 目录没了不该让服务起不来，静默回到默认并继续
        return None


def clear_saved_code_root() -> None:
    try:
        SAVED_FILE.unlink()
    except FileNotFoundError:
        pass


# ==========================================
# 4. 从 GitHub 克隆
# ==========================================

def repo_name_from_url(url: str) -> str:
    """从仓库地址里抠出目录名：.../owner/DevMate.git → DevMate。"""

    tail = url.rstrip("/").split("/")[-1]
    tail = tail.split(":")[-1]  # git@github.com:owner/repo.git 形式的兜底
    tail = tail[:-4] if tail.endswith(".git") else tail
    # 只留安全字符，避免 ../ 之类拼出仓库外的路径
    name = re.sub(r"[^A-Za-z0-9._-]", "-", tail).strip(".-")

    if not name:
        raise ValueError("无法从地址里解析出仓库名，请换个地址或指定名称")

    return name


def clone_repo(url: str, name: str | None = None) -> Path:
    """浅克隆到 ~/.devmate/repos/<name>，成功后把它设为当前分析目标。"""

    url = str(url or "").strip()

    if not GIT_URL_PATTERN.match(url):
        raise ValueError("只支持 http(s):// 或 git@host:owner/repo 形式的 Git 地址")

    folder = repo_name_from_url(url) if not name else re.sub(r"[^A-Za-z0-9._-]", "-", str(name).strip())
    dest = REPOS_DIR / folder

    if dest.exists():
        raise FileExistsError(f"{dest} 已存在；删掉它，或换个地址/名称再试")

    REPOS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=CLONE_TIMEOUT,
        )
    except FileNotFoundError:
        raise RuntimeError("本机没有 git 命令，无法克隆；可改用本地路径")
    except subprocess.TimeoutExpired:
        shutil.rmtree(dest, ignore_errors=True)  # 别留下半拉子目录
        raise RuntimeError(f"克隆超时（超过 {CLONE_TIMEOUT} 秒），可改用本地路径")

    if result.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)

        detail = (result.stderr or result.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else "未知错误"
        raise RuntimeError(f"git clone 失败：{tail}")

    return set_code_root(dest)
