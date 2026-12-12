# tests/test_code_index.py
# AST 符号索引测试：定义定位、跨文件调用、嵌套 qualname、脏文件容错。

import pytest

from src.project.code_index import (
    build_index,
    find_callers,
    find_definitions,
)


@pytest.fixture
def project(tmp_path):
    """造一个多文件小项目：service.py 调用 model.py 里的函数（跨文件）。"""

    model = tmp_path / "model.py"
    model.write_text(
        'def load(path):\n    """读取模型。"""\n    return path\n\n'
        "class Trainer:\n"
        "    def fit(self, data):\n"
        "        return data\n",
        encoding="utf-8",
    )

    service = tmp_path / "service.py"
    service.write_text(
        "from model import load, Trainer\n\n"
        "def run():\n"
        "    data = load('x')\n"
        "    trainer = Trainer()\n"
        "    trainer.fit(data)\n"
        "    return data\n",
        encoding="utf-8",
    )

    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "hidden.py").write_text("def load(path):\n    return 1\n", encoding="utf-8")

    (tmp_path / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("load 出现在这里但不是 Python\n", encoding="utf-8")

    return tmp_path


def test_index_finds_definitions(project):
    index = build_index(project)

    names = {item["qualname"] for item in index["definitions"]}
    assert "load" in names
    assert "run" in names
    assert "Trainer" in names
    assert "Trainer.fit" in names


def test_index_records_line_numbers_and_doc(project):
    index = build_index(project)

    load = find_definitions(index, "load")[0]
    assert load["file"] == "model.py"
    assert load["lineno"] == 1
    assert "读取模型" in load["doc"]


def test_find_definition_by_qualified_name(project):
    index = build_index(project)

    hits = find_definitions(index, "Trainer.fit")

    assert len(hits) == 1
    assert hits[0]["kind"] == "function"
    assert hits[0]["qualname"] == "Trainer.fit"


def test_find_cross_file_callers(project):
    index = build_index(project)

    callers = find_callers(index, "load")

    assert [item["file"] for item in callers] == ["service.py"]
    assert callers[0]["lineno"] == 4
    assert callers[0]["context"] == "run"


def test_attribute_call_is_recorded(project):
    index = build_index(project)

    callers = find_callers(index, "fit")

    assert callers[0]["file"] == "service.py"
    assert callers[0]["context"] == "run"


def test_ignored_dirs_are_not_indexed(project):
    index = build_index(project)

    files = {item["file"] for item in index["definitions"]}
    assert not any(name.startswith(".venv") for name in files)


def test_syntax_error_file_is_skipped_not_fatal(project):
    index = build_index(project)

    assert index["files"] >= 2
    assert any("broken.py" in item for item in index["skipped"])


def test_non_python_files_are_not_indexed(project):
    index = build_index(project)

    assert not any(item["file"].endswith(".txt") for item in index["calls"])


def test_unknown_symbol_returns_empty(project):
    index = build_index(project)

    assert find_definitions(index, "not_there") == []
    assert find_callers(index, "not_there") == []


def test_empty_name_returns_empty(project):
    index = build_index(project)

    assert find_definitions(index, "   ") == []
