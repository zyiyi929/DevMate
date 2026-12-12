# scripts/evaluate.py
# DevMate 评测脚本：检索质量 + 工具选择 + 答案要点覆盖 + 延迟/Token
#
# 用法（项目根目录执行）：
#   python scripts/evaluate.py                 # 检索 + 工具选择，不调用模型判分
#   python scripts/evaluate.py --judge         # 额外用 LLM 给答案要点打分（会产生更多调用）
#   python scripts/evaluate.py --skip-tools    # 只评检索（完全离线，不花钱）
#   python scripts/evaluate.py --limit 5       # 只跑前 5 题，调试用
#
# 指标定义：
#   hit@1 / hit@2 / hit@4：正确答案所在文档是否出现在前 1/2/4 个检索片段中
#   MRR：正确答案首次出现位置的倒数均值（越接近 1 越好）
#   工具选择准确率：模型实际调用的工具是否命中期望工具集合
#   要点覆盖率：用 LLM 逐条判断回答是否覆盖标准要点（--judge 才计算）

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# 让脚本能直接以 python scripts/evaluate.py 的方式从项目根目录导入 rag / src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from rag.retrieval import load_vector_store
from rag.vector_store import DEFAULT_COLLECTION

EVAL_FILE = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports"


# ==========================================
# 1. 读取评测集
# ==========================================

def load_questions(limit=None):

    if not EVAL_FILE.exists():
        raise FileNotFoundError(f"评测集不存在：{EVAL_FILE}")

    items = []

    for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():

        line = line.strip()

        if not line:
            continue

        items.append(json.loads(line))

    if limit:
        items = items[:limit]

    return items


# ==========================================
# 2. 检索评测
# ==========================================

def evaluate_retrieval(questions, max_k=4):
    """一次性取 top-max_k，再分别计算 hit@1 / hit@2 / hit@4 与 MRR。"""

    store = load_vector_store(collection_name=DEFAULT_COLLECTION)

    rows = []
    latencies = []

    for item in questions:

        start = time.perf_counter()

        try:
            documents = store.similarity_search(item["question"], k=max_k)
            error = ""
        except Exception as exception:
            documents = []
            error = str(exception)

        latency = time.perf_counter() - start
        latencies.append(latency)

        sources = [
            Path(document.metadata.get("source", "")).name
            for document in documents
        ]

        contents = [document.page_content for document in documents]

        expected = set(item.get("sources", []))

        rank = 0

        for index, name in enumerate(sources, start=1):
            if name in expected:
                rank = index
                break

        # 片段级命中：检索到的片段正文里是否真的含标准答案的关键短语
        phrase = (item.get("answer_phrase") or "").lower()

        chunk_rank = 0

        if phrase:
            for index, content in enumerate(contents, start=1):
                if phrase in content.lower():
                    chunk_rank = index
                    break

        rows.append({
            "id": item["id"],
            "difficulty": item.get("difficulty", "easy"),
            "question": item["question"],
            "expected": sorted(expected),
            "retrieved": sources,
            "rank": rank,
            "chunk_rank": chunk_rank,
            "phrase": item.get("answer_phrase", ""),
            "latency": latency,
            "error": error
        })

    return rows, summarize_retrieval(rows)


def summarize_retrieval(rows):
    """从检索明细行计算汇总指标，便于按难度分组复用。"""

    total = len(rows) or 1
    latencies = [row["latency"] for row in rows]

    return {
        "题数": len(rows),
        "hit@1": sum(1 for row in rows if row["rank"] == 1) / total,
        "hit@2": sum(1 for row in rows if 0 < row["rank"] <= 2) / total,
        "hit@4": sum(1 for row in rows if 0 < row["rank"] <= 4) / total,
        "MRR@4": sum((1 / row["rank"]) if row["rank"] else 0 for row in rows) / total,
        "检索延迟p50": statistics.median(latencies) if latencies else 0,
    }


def summarize_chunks(rows):
    """只对标注了 answer_phrase 的题算片段级指标；没有该标注的题不参与。"""

    rows = [row for row in rows if row.get("phrase")]
    total = len(rows) or 1

    return {
        "题数": len(rows),
        "片段hit@1": sum(1 for row in rows if row["chunk_rank"] == 1) / total,
        "片段hit@2": sum(1 for row in rows if 0 < row["chunk_rank"] <= 2) / total,
        "片段MRR": sum((1 / row["chunk_rank"]) if row["chunk_rank"] else 0 for row in rows) / total,
    }


# ==========================================
# 3. 工具选择评测
# ==========================================

def extract_from_result(result):
    """从工作流结果里提取：调用了哪些工具、最终回答、token 用量。"""

    called = []
    tokens = 0

    for message in result["messages"]:

        for tool_call in getattr(message, "tool_calls", None) or []:
            called.append(tool_call.get("name", ""))

        usage = getattr(message, "usage_metadata", None)

        if usage:
            tokens += int(usage.get("total_tokens", 0))

    answer = result["messages"][-1].content

    return called, answer, tokens


def is_infra_error(answer):
    """工作流把模型调用失败写进了回答正文，这类样本不能算模型判断错误。

    典型情况：额度用尽（403 Free quota exhausted）、网络超时、限流。
    如果不剔除，基础设施故障会被计入“工具选择准确率”，指标就失真了。
    """

    text = str(answer or "")

    return text.startswith("模型调用失败") or text.startswith("知识库检索失败")


def evaluate_tools(questions, graph, repeat=1):
    """逐题跑完整工作流，看模型是否选中了期望的工具。

    repeat > 1 时同一题重复采样，用于衡量工具选择是否稳定：
    单次通过不代表稳定，模型在“该不该调工具”上存在随机性。
    """

    rows = []
    rounds = max(1, int(repeat))

    for item in questions:

        expected = set(item.get("expected_tools", []))
        runs = []

        for _ in range(rounds):

            start = time.perf_counter()

            try:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=item["question"])]},
                    config={"configurable": {"thread_id": f"eval-{item['id']}-{time.time()}"}}
                )
                called, answer, tokens = extract_from_result(result)
                error = ""
            except Exception as exception:
                called, answer, tokens = [], "", 0
                error = str(exception)

            latency = time.perf_counter() - start

            if expected:
                passed = bool(expected & set(called))
            else:
                # 期望“不调用任何工具”的闲聊类问题
                passed = len(called) == 0

            runs.append({
                "called": called,
                "passed": passed,
                "answer": answer,
                "tokens": tokens,
                "latency": latency,
                "error": error,
                "infra_error": bool(error) or is_infra_error(answer)
            })

        valid_runs = [run for run in runs if not run["infra_error"]]

        if valid_runs:
            pass_count = sum(1 for run in valid_runs if run["passed"])
            rounds_eff = len(valid_runs)
        else:
            pass_count, rounds_eff = 0, 0

        first = runs[0]

        rows.append({
            "id": item["id"],
            "difficulty": item.get("difficulty", "easy"),
            "question": item["question"],
            "expected": sorted(expected),
            "called": first["called"],
            "passed": bool(rounds_eff) and pass_count * 2 > rounds_eff,   # 多数通过
            "pass_count": pass_count,
            "rounds": rounds_eff,
            "requested_rounds": rounds,
            "valid": bool(rounds_eff),                                    # 是否真的执行成功
            "stable": pass_count in (0, rounds_eff) if rounds_eff else False,
            "answer": first["answer"],
            "tokens": sum(run["tokens"] for run in valid_runs) / rounds_eff if rounds_eff else 0,
            "latency": sum(run["latency"] for run in valid_runs) / rounds_eff if rounds_eff else 0,
            "error": first["error"]
        })

    return rows, summarize_tools(rows)


def summarize_tools(rows):
    """从工具明细行计算汇总指标。

    分母只算“真的执行成功”的题：模型调用失败（额度、超时）属于基础设施问题，
    算进准确率会把故障误报成模型能力问题。
    """

    valid_rows = [row for row in rows if row.get("valid", True)]
    total = len(valid_rows) or 1
    latencies = [row["latency"] for row in valid_rows]

    return {
        "题数": len(rows),
        "有效题数": len(valid_rows),
        "未执行题数": len(rows) - len(valid_rows),
        "工具选择准确率": sum(1 for row in valid_rows if row["passed"]) / total,
        "稳定率": sum(1 for row in valid_rows if row.get("stable", True)) / total,
        "平均耗时": sum(latencies) / total if latencies else 0,
        "延迟p50": statistics.median(latencies) if latencies else 0,
        "平均Token": sum(row["tokens"] for row in valid_rows) / total,
    }


# ==========================================
# 4. 答案要点覆盖（LLM 判分）
# ==========================================

def build_judge():
    import os

    from dotenv import load_dotenv

    load_dotenv()

    return ChatOpenAI(
        model=os.getenv("DASHSCOPE_MODEL", "qwen3.7-flash"),
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
        temperature=0,
        timeout=60,
        max_retries=2,
        # 判分只需要读文本给分，不需要思考链
        extra_body={"enable_thinking": False}
    )


def judge_answer(judge, question, key_points, answer):
    """让模型逐条判断关键要点是否被覆盖，返回覆盖率 0~1。"""

    points_text = "\n".join(f"{index}. {point}" for index, point in enumerate(key_points, start=1))

    prompt = (
        "你是严格的技术答案评审。请判断【模型回答】是否覆盖了每一条【标准要点】。\n"
        "只输出 JSON，格式为 {\"covered\": [true, false, ...]}，顺序与标准要点一致，不要输出任何解释。\n\n"
        f"【问题】\n{question}\n\n"
        f"【标准要点】\n{points_text}\n\n"
        f"【模型回答】\n{answer}\n"
    )

    try:
        response = judge.invoke(prompt)
        text = response.content if isinstance(response.content, str) else str(response.content)
        match = re.search(r"\{.*\}", text, re.S)
        covered = json.loads(match.group(0))["covered"]
        covered = [bool(value) for value in covered][:len(key_points)]
    except Exception:
        return 0.0, len(key_points)

    return sum(covered) / len(covered) if covered else 0.0, len(covered)


def evaluate_answers(questions, answers, judge):
    """对检索题的模型回答做要点判分。answers 为 {题号: 回答} 映射。"""

    details = []
    scores = []

    for item in questions:

        answer = answers.get(item["id"], "")

        if not answer or is_infra_error(answer):
            continue

        score, count = judge_answer(
            judge,
            item["question"],
            item.get("key_points", []),
            answer
        )

        scores.append(score)

        details.append({
            "id": item["id"],
            "score": score,
            "points": count
        })

    return details, (sum(scores) / len(scores) if scores else 0.0)


def answer_questions(questions, graph):
    """让工作流（含知识库工具）回答检索题，返回 {题号: 回答} 与平均 token。"""

    answers = {}
    tokens_list = []

    for item in questions:

        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=item["question"])]},
                config={"configurable": {"thread_id": f"judge-{item['id']}-{time.time()}"}}
            )
            _, answer, tokens = extract_from_result(result)
        except Exception:
            answer, tokens = "", 0

        answers[item["id"]] = answer
        tokens_list.append(tokens)

    average_tokens = sum(tokens_list) / len(tokens_list) if tokens_list else 0

    return answers, average_tokens


# ==========================================
# 5. 输出报告
# ==========================================

def format_percent(value):
    return f"{value * 100:.1f}%"


def write_report(retrieval_summary, retrieval_rows, tool_summary, tool_rows, answer_summary, answer_rows):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = REPORT_DIR / f"eval-{stamp}.md"

    lines = [
        f"# DevMate 评测报告（{datetime.now().strftime('%Y-%m-%d %H:%M')}）",
        "",
        "## 一、总览",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 检索题数 | {retrieval_summary['题数']} |",
        f"| hit@1 | {format_percent(retrieval_summary['hit@1'])} |",
        f"| hit@2 | {format_percent(retrieval_summary['hit@2'])} |",
        f"| hit@4 | {format_percent(retrieval_summary['hit@4'])} |",
        f"| MRR@4 | {retrieval_summary['MRR@4']:.3f} |",
        f"| 检索延迟 p50 | {retrieval_summary['检索延迟p50'] * 1000:.0f} ms |",
    ]

    chunk_stats = summarize_chunks(retrieval_rows)

    if chunk_stats["题数"]:
        lines += [
            f"| 片段级 hit@1（{chunk_stats['题数']} 题） | {format_percent(chunk_stats['片段hit@1'])} |",
            f"| 片段级 hit@2（{chunk_stats['题数']} 题） | {format_percent(chunk_stats['片段hit@2'])} |",
            f"| 片段级 MRR | {chunk_stats['片段MRR']:.3f} |",
        ]

    if tool_summary:
        lines += [
            f"| 工具选择题数 | {tool_summary['题数']} |",
        ]

        if tool_summary.get("未执行题数"):
            lines.append(f"| 其中未执行（额度/超时，不计入分母） | {tool_summary['未执行题数']} |")

        lines += [
            f"| 工具选择准确率 | {format_percent(tool_summary['工具选择准确率'])} |",
            f"| 工具选择稳定率（重复 {tool_rows[0].get('requested_rounds', 1) if tool_rows else 1} 次判定一致） | {format_percent(tool_summary['稳定率'])} |",
            f"| 端到端延迟 p50 | {tool_summary['延迟p50']:.2f} s |",
            f"| 平均 Token / 次 | {tool_summary['平均Token']:.0f} |",
        ]

    if answer_summary is not None:
        lines.append(f"| 答案要点覆盖率（有效 {len(answer_rows)} 题） | {format_percent(answer_summary)} |")

    # 难度分组对比：基础题与难样本分开看，避免“平均分”掩盖问题
    if retrieval_rows:
        lines += [
            "",
            "### 难度分组对比",
            "",
            "| 分组 | 题数 | 检索 hit@1 | 检索 hit@2 | 检索 MRR@4 | 片段 hit@2 | 工具准确率 | 工具稳定率 |",
            "|---|---|---|---|---|---|---|---|",
        ]

        for level, label in (("easy", "基础题"), ("hard", "难样本")):
            group_r = [row for row in retrieval_rows if row["difficulty"] == level]
            group_t = [row for row in (tool_rows or []) if row["difficulty"] == level]

            r_sum = summarize_retrieval(group_r) if group_r else None
            t_sum = summarize_tools(group_t) if group_t else None
            c_sum = summarize_chunks(group_r) if group_r else None

            total_count = (r_sum["题数"] if r_sum else 0) + (t_sum["题数"] if t_sum else 0)
            hit1 = format_percent(r_sum["hit@1"]) if r_sum else "—"
            hit2 = format_percent(r_sum["hit@2"]) if r_sum else "—"
            mrr = f"{r_sum['MRR@4']:.3f}" if r_sum else "—"
            chunk_hit2 = format_percent(c_sum["片段hit@2"]) if c_sum and c_sum["题数"] else "—"
            acc = format_percent(t_sum["工具选择准确率"]) if t_sum else "—"
            stable = format_percent(t_sum["稳定率"]) if t_sum else "—"

            lines.append(
                f"| {label} | {total_count} | {hit1} | {hit2} | {mrr} | {chunk_hit2} | {acc} | {stable} |"
            )

        chunk_rows = [row for row in retrieval_rows if row.get("phrase")]
        missed = [row["id"] for row in chunk_rows if not row["chunk_rank"]]

        lines += ["", "片段级只统计标注了 answer_phrase 的题（本次为全部难样本）。"]

        if missed:
            lines.append(f"片段未命中：{'、'.join(missed)}")
        else:
            lines.append("片段未命中：无")

    lines += ["", "## 二、检索明细", "", "| 题号 | 命中位次 | 期望来源 | 实际 top-2 |", "|---|---|---|---|"]

    for row in retrieval_rows:
        top2 = "、".join(row["retrieved"][:2]) or "（无结果）"
        rank = row["rank"] or "未命中"
        lines.append(f"| {row['id']} | {rank} | {'、'.join(row['expected'])} | {top2} |")

    if tool_rows:
        rounds = tool_rows[0].get("rounds", 1)
        lines += ["", "## 三、工具选择明细",
                  "",
                  f"| 题号 | 期望 | 实际调用（首次采样） | 通过次数 | 结果 |",
                  "|---|---|---|---|---|"]

        for row in tool_rows:
            called = "、".join(row["called"]) or "（未调用）"
            expected = "、".join(row["expected"]) or "（不调用）"
            times = f"{row.get('pass_count', 1 if row['passed'] else 0)}/{row.get('rounds', rounds)}"

            if not row.get("valid", True):
                verdict = "未执行（模型调用失败，不计入）"
            else:
                verdict = "通过" if row["passed"] else "未通过"

                if not row.get("stable", True):
                    verdict += "（不稳定）"

            lines.append(f"| {row['id']} | {expected} | {called} | {times} | {verdict} |")

    if answer_rows:
        lines += ["", "## 四、答案要点覆盖明细", "", "| 题号 | 覆盖率 | 要点数 |", "|---|---|---|"]

        for row in answer_rows:
            lines.append(f"| {row['id']} | {format_percent(row['score'])} | {row['points']} |")

    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")

    # 同时存一份机器可读的明细，便于事后复算指标、或换口径重新统计
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "retrieval": retrieval_rows,
                "tools": tool_rows,
                "answers": answer_rows,
            },
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    return path, text


def main():

    parser = argparse.ArgumentParser(description="DevMate 评测")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    parser.add_argument("--skip-tools", action="store_true", help="跳过工具选择评测（离线、不花钱）")
    parser.add_argument("--judge", action="store_true", help="用 LLM 给答案要点打分")
    parser.add_argument("--repeat", type=int, default=1, help="工具选择题每题重复采样次数，用于衡量稳定性")
    args = parser.parse_args()

    questions = load_questions(args.limit)

    retrieval_items = [item for item in questions if item["type"] == "retrieval"]
    tool_items = [item for item in questions if item["type"] == "tool"]

    print("=" * 60)
    print("DevMate 评测")
    print("=" * 60)

    print(f"\n[1/3] 检索评测：{len(retrieval_items)} 题")
    retrieval_rows, retrieval_summary = evaluate_retrieval(retrieval_items)

    print(f"      hit@1 = {format_percent(retrieval_summary['hit@1'])}"
          f" | hit@2 = {format_percent(retrieval_summary['hit@2'])}"
          f" | MRR@4 = {retrieval_summary['MRR@4']:.3f}")

    tool_rows, tool_summary = [], None

    if tool_items and not args.skip_tools:

        from src.project.workflow import devmate_graph

        print(f"\n[2/3] 工具选择评测：{len(tool_items)} 题 × {args.repeat} 次（会真实调用模型）")

        tool_rows, tool_summary = evaluate_tools(tool_items, devmate_graph, repeat=args.repeat)

        print(f"      准确率 = {format_percent(tool_summary['工具选择准确率'])}"
              f" | 稳定率 = {format_percent(tool_summary['稳定率'])}"
              f" | p50 = {tool_summary['延迟p50']:.2f}s"
              f" | 平均 Token = {tool_summary['平均Token']:.0f}")
    else:
        print("\n[2/3] 已跳过工具选择评测")

    answer_summary, answer_rows = None, []

    if args.judge:

        from src.project.workflow import devmate_graph

        print(f"\n[3/3] 答案要点覆盖：{len(retrieval_items)} 题（先让工作流回答，再由 LLM 判分）")

        answers, answer_tokens = answer_questions(retrieval_items, devmate_graph)
        judge = build_judge()
        answer_rows, answer_summary = evaluate_answers(retrieval_items, answers, judge)

        print(f"      覆盖率 = {format_percent(answer_summary)}"
              f"（有效 {len(answer_rows)}/{len(retrieval_items)} 题，模型调用失败的不计入）"
              f" | 平均 Token = {answer_tokens:.0f}")
    else:
        print("\n[3/3] 未启用答案判分（加 --judge 开启）")

    # 难度分组：单独打印，避免平均分掩盖难样本的问题
    for level, label in (("easy", "基础题"), ("hard", "难样本")):

        group_r = [row for row in retrieval_rows if row["difficulty"] == level]
        group_t = [row for row in tool_rows if row["difficulty"] == level]

        if not group_r and not group_t:
            continue

        parts = []

        if group_r:
            stats = summarize_retrieval(group_r)
            parts.append(f"检索 hit@2={format_percent(stats['hit@2'])}"
                         f" / MRR={stats['MRR@4']:.3f}（{stats['题数']} 题）")

            c_stats = summarize_chunks(group_r)

            if c_stats["题数"]:
                parts.append(f"片段 hit@2={format_percent(c_stats['片段hit@2'])}（{c_stats['题数']} 题）")

        if group_t:
            stats = summarize_tools(group_t)
            parts.append(f"工具准确率={format_percent(stats['工具选择准确率'])}"
                         f" / 稳定率={format_percent(stats['稳定率'])}"
                         f"（{stats['题数']} 题）")

        print(f"      {label}：" + " | ".join(parts))

    path, text = write_report(
        retrieval_summary, retrieval_rows,
        tool_summary, tool_rows,
        answer_summary, answer_rows
    )

    print("\n" + "=" * 60)
    print(text.split("## 二、")[0].strip())
    print("=" * 60)
    print(f"\n报告已保存：{path}")


if __name__ == "__main__":
    main()
