# tests/test_metrics.py
# 指标计算单测：对外报的每个数字都由这两个函数产出，算错就等于说谎。

import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evaluate_module():
    """直接按路径加载评测脚本，避免把 scripts/ 变成包。"""

    path = PROJECT_ROOT / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("devmate_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def retrieval_row(rank, latency=0.1):
    return {"rank": rank, "latency": latency}


# ==========================================
# 检索指标
# ==========================================

def test_hit_at_1_counts_only_rank_one(evaluate_module):
    rows = [retrieval_row(1), retrieval_row(2), retrieval_row(0)]

    summary = evaluate_module.summarize_retrieval(rows)

    assert summary["hit@1"] == pytest.approx(1 / 3)
    assert summary["hit@2"] == pytest.approx(2 / 3)
    assert summary["hit@4"] == pytest.approx(2 / 3)


def test_unhit_row_is_lowercase_dont_care(evaluate_module):
    """rank=0 表示未命中，必须落进分母，不能悄悄跳过。"""

    summary = evaluate_module.summarize_retrieval([retrieval_row(0)])

    assert summary["hit@1"] == 0
    assert summary["hit@2"] == 0
    assert summary["MRR@4"] == 0


def test_mrr_uses_reciprocal_rank(evaluate_module):
    rows = [retrieval_row(1), retrieval_row(2), retrieval_row(4)]

    summary = evaluate_module.summarize_retrieval(rows)

    expected = (1 / 1 + 1 / 2 + 1 / 4) / 3
    assert summary["MRR@4"] == pytest.approx(expected)


def test_empty_retrieval_does_not_divide_by_zero(evaluate_module):
    summary = evaluate_module.summarize_retrieval([])

    assert summary["题数"] == 0
    assert summary["hit@2"] == 0


# ==========================================
# 工具选择指标（含基础设施故障剔除）
# ==========================================

def tool_row(passed=True, stable=True, valid=True, tokens=100, latency=1.0):
    return {
        "passed": passed,
        "stable": stable,
        "valid": valid,
        "tokens": tokens,
        "latency": latency,
    }


def test_accuracy_ignores_infra_failures(evaluate_module):
    """额度 403 的题不能进分母，否则会把故障报成“模型选错工具”。"""

    rows = [
        tool_row(passed=True),
        tool_row(passed=True),
        tool_row(passed=False, valid=False),  # 模型调用失败，未真正执行
    ]

    summary = evaluate_module.summarize_tools(rows)

    assert summary["题数"] == 3
    assert summary["有效题数"] == 2
    assert summary["未执行题数"] == 1
    assert summary["工具选择准确率"] == 1.0


def test_stability_counts_inconsistent_runs(evaluate_module):
    rows = [
        tool_row(passed=True, stable=True),
        tool_row(passed=True, stable=False),
    ]

    summary = evaluate_module.summarize_tools(rows)

    assert summary["工具选择准确率"] == 1.0
    assert summary["稳定率"] == 0.5


def test_empty_tool_rows_does_not_divide_by_zero(evaluate_module):
    summary = evaluate_module.summarize_tools([])

    assert summary["题数"] == 0
    assert summary["工具选择准确率"] == 0
