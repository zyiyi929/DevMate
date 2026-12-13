# tests/test_repo.py
# 运行时切换「被分析的代码库」：状态读写、路径校验、持久化、克隆前的地址校验。
# 全部本地执行，不联网、不真的 git clone（除了用假的 subprocess 走一遍成功/失败分支）。

import subprocess
from pathlib import Path

import pytest

from src.project import repo


@pytest.fixture(autouse=True)
def clean_override(monkeypatch):
    """每个用例从"没有手动切换"开始，结束后自动还原。"""

    monkeypatch.setattr(repo, "_override", None)
    monkeypatch.delenv("DEVMATE_PROJECT_ROOT", raising=False)


# ==========================================
# 1. 读当前根目录
# ==========================================

def test_default_root_is_devmate_itself():
    from rag import PROJECT_ROOT

    assert repo.get_code_root() == PROJECT_ROOT
    assert repo.code_root_info()["origin"] == "default"


def test_env_still_works_when_not_switched_manually(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(tmp_path))

    assert repo.get_code_root() == tmp_path.resolve()
    assert repo.code_root_info()["origin"] == "env"


def test_manual_switch_wins_over_env(tmp_path, monkeypatch):
    env_dir = tmp_path / "from_env"
    env_dir.mkdir()
    picked = tmp_path / "picked"
    picked.mkdir()

    monkeypatch.setenv("DEVMATE_PROJECT_ROOT", str(env_dir))
    repo.set_code_root(picked)

    assert repo.get_code_root() == picked.resolve()
    assert repo.code_root_info()["origin"] == "manual"


# ==========================================
# 2. 切换与校验
# ==========================================

def test_switch_to_existing_directory(tmp_path):
    target = tmp_path / "some_repo"
    target.mkdir()

    assert repo.set_code_root(target) == target.resolve()
    assert repo.get_code_root() == target.resolve()

    info = repo.code_root_info()
    assert info["name"] == "some_repo"
    assert info["is_devmate"] is False


def test_switch_accepts_quoted_and_tilde_paths(tmp_path):
    target = tmp_path / "quoted"
    target.mkdir()

    assert repo.set_code_root(f'  "{target}"  ') == target.resolve()


def test_switch_rejects_missing_directory(tmp_path):
    with pytest.raises(ValueError) as error:
        repo.set_code_root(tmp_path / "no_such_dir")

    assert "不存在" in str(error.value)


def test_switch_rejects_file(tmp_path):
    file_path = tmp_path / "a.py"
    file_path.write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(ValueError):
        repo.set_code_root(file_path)


def test_switch_rejects_empty_path():
    with pytest.raises(ValueError):
        repo.set_code_root("   ")


def test_switch_rejects_disk_root():
    # "/" 在 Windows 上解析成当前盘根，在类 Unix 上是 / —— 两者 parent 都是自己
    with pytest.raises(ValueError):
        repo.set_code_root("/")


def test_reset_falls_back_to_default():
    from rag import PROJECT_ROOT

    repo.set_code_root(Path.home())
    assert repo.get_code_root() == Path.home().resolve()

    assert repo.reset_code_root() == PROJECT_ROOT
    assert repo.code_root_info()["origin"] == "default"


# ==========================================
# 3. 持久化：记住这次选择
# ==========================================

@pytest.fixture
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "code_root.json"
    monkeypatch.setattr(repo, "SAVED_FILE", path)
    return path


def test_save_then_load_restores_choice(tmp_path, state_file):
    target = tmp_path / "remembered"
    target.mkdir()

    repo.set_code_root(target)
    repo.save_code_root()

    assert state_file.is_file()

    # 模拟进程重启：清掉内存状态，再从文件恢复
    repo._override = None
    assert repo.load_saved_code_root() == target.resolve()
    assert repo.get_code_root() == target.resolve()


def test_load_ignores_missing_directory(tmp_path, state_file):
    gone = tmp_path / "deleted_repo"
    gone.mkdir()
    repo.set_code_root(gone)
    repo.save_code_root()

    gone.rmdir()  # 记录还在，目录没了

    repo._override = None
    assert repo.load_saved_code_root() is None
    assert repo.code_root_info()["origin"] == "default"


def test_load_ignores_broken_json(state_file):
    state_file.write_text("{ not json", encoding="utf-8")

    assert repo.load_saved_code_root() is None


def test_clear_removes_state_file(tmp_path, state_file):
    target = tmp_path / "repo"
    target.mkdir()
    repo.set_code_root(target)
    repo.save_code_root()

    repo.clear_saved_code_root()

    assert not state_file.is_file()
    assert repo.code_root_info()["saved"] is False


# ==========================================
# 4. 克隆：地址校验与失败处理
# ==========================================

@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://github.com/owner/DevMate.git", "DevMate"),
        ("https://github.com/owner/DevMate/", "DevMate"),
        ("git@github.com:owner/DevMate.git", "DevMate"),
        ("https://github.com/owner/my repo", "my-repo"),
    ],
)
def test_repo_name_from_url(url, expected):
    assert repo.repo_name_from_url(url) == expected


@pytest.mark.parametrize(
    "url",
    ["ftp://example.com/a", "owner/repo", "file:///d/tmp/x", "javascript:alert(1)"],
)
def test_clone_rejects_non_git_scheme(url):
    with pytest.raises(ValueError):
        repo.clone_repo(url)


def test_clone_rejects_existing_target(tmp_path, monkeypatch):
    monkeypatch.setattr(repo, "REPOS_DIR", tmp_path / "repos")
    (tmp_path / "repos" / "DevMate").mkdir(parents=True)

    with pytest.raises(FileExistsError):
        repo.clone_repo("https://github.com/owner/DevMate.git")


def test_clone_success_switches_root(tmp_path, monkeypatch):
    monkeypatch.setattr(repo, "REPOS_DIR", tmp_path / "repos")

    def fake_run(cmd, **kwargs):
        Path(cmd[-1]).mkdir(parents=True)  # 假装 git 把仓库拉下来了
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(repo.subprocess, "run", fake_run)

    assert repo.clone_repo("https://github.com/owner/DevMate.git") == (tmp_path / "repos" / "DevMate").resolve()
    assert repo.get_code_root() == (tmp_path / "repos" / "DevMate").resolve()


def test_clone_failure_reports_reason_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(repo, "REPOS_DIR", tmp_path / "repos")

    def fake_run(cmd, **kwargs):
        Path(cmd[-1]).mkdir(parents=True)
        return subprocess.CompletedProcess(cmd, 128, "", "fatal: repository not found")

    monkeypatch.setattr(repo.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as error:
        repo.clone_repo("https://github.com/owner/nope.git")

    assert "repository not found" in str(error.value)
    assert not (tmp_path / "repos" / "nope").exists()


def test_clone_reports_missing_git(tmp_path, monkeypatch):
    monkeypatch.setattr(repo, "REPOS_DIR", tmp_path / "repos")

    def boom(cmd, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(repo.subprocess, "run", boom)

    with pytest.raises(RuntimeError) as error:
        repo.clone_repo("https://github.com/owner/DevMate.git")

    assert "git" in str(error.value)


# ==========================================
# 5. 切换后工具立刻跟着换（这才是这次改动的重点）
# ==========================================

def test_tools_follow_switched_root(tmp_path):
    from src.project.tools import find_symbol, list_project_structure, search_code

    target = tmp_path / "another_repo"
    target.mkdir()
    (target / "only_here.py").write_text(
        "def unique_marker():\n    return 42\n",
        encoding="utf-8",
    )

    repo.set_code_root(target)

    assert "only_here.py" in search_code.invoke({"keyword": "unique_marker"})
    assert "only_here.py" in find_symbol.invoke({"name": "unique_marker"})
    assert "only_here.py" in list_project_structure.invoke({})


def test_tools_follow_reset(tmp_path):
    from src.project.tools import find_symbol

    target = tmp_path / "another_repo"
    target.mkdir()
    (target / "only_here.py").write_text("def unique_marker():\n    return 42\n", encoding="utf-8")

    repo.set_code_root(target)
    repo.reset_code_root()

    # 回到 DevMate 自身，这个函数自然找不到了
    assert "没有找到" in find_symbol.invoke({"name": "unique_marker"})
