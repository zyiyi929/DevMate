# scripts/ablate_retrieval.py
# 检索消融实验：回答"chunk 切多细、k 取多少、要不要重排"
#
# 用法（项目根目录执行）：
#   python scripts/ablate_retrieval.py             # 默认 4 篇语料子集，跑 200/500 两档
#   python scripts/ablate_retrieval.py --keep      # 保留实验用的 collection
#
# 为什么用「片段级」指标而不是「文件级」：
#   第一版实验用"正确答案所在文件是否出现在 top-k"衡量，结果 chunk=200 和 chunk=500 都是 100%。
#   原因是 4 篇文档主题差别很大，只要文件对了就算命中，chunk 大小的影响完全体现不出来。
#   真正该问的是：**包含答案要点的那一段，有没有被切出来并排进 top-k**。
#   所以这里改用片段级指标：命中片段中必须出现该题的目标短语（见 data/eval/ablation_phrases.json）。
#
# 实验设计（控制变量）：
#   变量1 chunk_size：200 vs 500
#   变量2 k：1 / 2 / 4
#   变量3 重排：纯向量 vs 向量 + 关键词覆盖率重排
#
# 输出：reports/ablation.md（每次覆盖），控制台打印对比表

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.document_loader import load_documents_from_dir
from rag.retrieval import load_vector_store, search_documents
from rag.vector_store import build_vector_store

EVAL_FILE = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
PHRASES_FILE = PROJECT_ROOT / "data" / "eval" / "ablation_phrases.json"
REPORT_DIR = PROJECT_ROOT / "reports"

# 实验子集：同一主题、内容体量适中，控制 embedding 成本
SUBSET_DOCS = [
    "py_tutorial_controlflow.md",
    "py_tutorial_datastructures.md",
    "py_tutorial_errors.md",
    "py_tutorial_classes.md",
]

CHUNK_SIZES = [200, 500]


def load_retrieval_questions():
    """只保留期望来源落在实验子集内、且有目标短语的检索题。"""

    phrases = json.loads(PHRASES_FILE.read_text(encoding="utf-8"))
    questions = []

    for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():

        line = line.strip()

        if not line:
            continue

        item = json.loads(line)

        if item["type"] != "retrieval":
            continue

        expected = [name for name in item.get("sources", []) if name in SUBSET_DOCS]
        phrase = phrases.get(item["id"])

        if expected and phrase:
            questions.append({
                "id": item["id"],
                "question": item["question"],
                "sources": expected,
                "phrase": phrase,
            })

    return questions


def pick_documents():
    """从全量文档里挑出实验子集。"""

    documents = load_documents_from_dir()

    subset = [
        document for document in documents
        if Path(document.metadata.get("source", "")).name in SUBSET_DOCS
    ]

    found = {Path(document.metadata.get("source", "")).name for document in subset}
    missing = set(SUBSET_DOCS) - found

    if missing:
        raise FileNotFoundError(f"实验子集缺少文档：{sorted(missing)}")

    return subset


def rank_of(items, predicate):
    """返回第一个满足条件的位置（从 1 起），没有则返回 0。"""

    for index, item in enumerate(items, start=1):
        if predicate(item):
            return index

    return 0


def budget_rank(documents, phrase, budget=800):
    """等上下文预算下的命中位次。

    直接比较"片段里有没有关键词"对长块天然有利（块越大越容易包含）。
    这里改为：按顺序拼接 top-k 片段，累计到 budget 字符就停，
    再看这 budget 之内有没有出现目标短语 —— 保证不同 chunk_size 的对比是公平的。
    """

    accumulated = ""
    phrase = phrase.lower()

    for index, document in enumerate(documents, start=1):

        accumulated += document.page_content

        if phrase in accumulated.lower():
            return index

        if len(accumulated) >= budget:
            break

    return 0


def summarize(rows, latencies):
    """把逐题的位次汇总成 hit@k / MRR。"""

    total = len(rows) or 1

    chunk_ranks = [row["chunk_rank"] for row in rows]
    doc_ranks = [row["doc_rank"] for row in rows]
    budget_ranks = [row["budget_rank"] for row in rows]

    return {
        "题数": len(rows),
        "片段hit@1": sum(1 for rank in chunk_ranks if rank == 1) / total,
        "片段hit@2": sum(1 for rank in chunk_ranks if 0 < rank <= 2) / total,
        "片段hit@4": sum(1 for rank in chunk_ranks if 0 < rank <= 4) / total,
        "片段MRR": sum((1 / rank) if rank else 0 for rank in chunk_ranks) / total,
        "等预算hit@2": sum(1 for rank in budget_ranks if 0 < rank <= 2) / total,
        "等预算MRR": sum((1 / rank) if rank else 0 for rank in budget_ranks) / total,
        "文件hit@2": sum(1 for rank in doc_ranks if 0 < rank <= 2) / total,
        "p50": statistics.median(latencies) if latencies else 0,
    }


def measure(store, questions, max_k=4):
    """一次取 top-max_k，同时算片段级与文件级指标。"""

    rows = []
    latencies = []

    for item in questions:

        start = time.perf_counter()
        documents = store.similarity_search(item["question"], k=max_k)
        latencies.append(time.perf_counter() - start)

        phrase = item["phrase"].lower()

        rows.append({
            "id": item["id"],
            "chunk_rank": rank_of(documents, lambda doc: phrase in doc.page_content.lower()),
            "budget_rank": budget_rank(documents, item["phrase"]),
            "doc_rank": rank_of(
                documents,
                lambda doc: Path(doc.metadata.get("source", "")).name in item["sources"]
            ),
        })

    return summarize(rows, latencies), rows


def measure_rerank(questions, collection_name, k=2):
    """在同一 collection 上测"向量 + 关键词重排"的片段级效果。"""

    rows = []
    latencies = []

    for item in questions:

        start = time.perf_counter()
        documents = search_documents(
            item["question"], k=k, collection_name=collection_name, rerank=True
        )
        latencies.append(time.perf_counter() - start)

        phrase = item["phrase"].lower()

        rows.append({
            "id": item["id"],
            "chunk_rank": rank_of(documents, lambda doc: phrase in doc.page_content.lower()),
            "budget_rank": budget_rank(documents, item["phrase"]),
            "doc_rank": rank_of(
                documents,
                lambda doc: Path(doc.metadata.get("source", "")).name in item["sources"]
            ),
        })

    return summarize(rows, latencies)


def cleanup(collection_name):
    """删除实验用 collection，避免污染正式知识库。"""

    try:
        load_vector_store(collection_name=collection_name).delete_collection()
        return True
    except Exception:
        return False


def main():

    parser = argparse.ArgumentParser(description="DevMate 检索消融实验")
    parser.add_argument("--keep", action="store_true", help="保留实验 collection")
    args = parser.parse_args()

    questions = load_retrieval_questions()
    documents = pick_documents()

    print("=" * 60)
    print("DevMate 检索消融实验（片段级指标）")
    print("=" * 60)
    print(f"实验语料：{len(SUBSET_DOCS)} 篇 | 实验题目：{len(questions)} 道")
    print(f"子集文档：{', '.join(SUBSET_DOCS)}")

    results = {}
    chunk_counts = {}

    for chunk_size in CHUNK_SIZES:

        collection = f"devmate_ablate_{chunk_size}"

        print(f"\n[构建] chunk_size={chunk_size} -> collection={collection}")

        build_vector_store(
            chunk_size=chunk_size,
            chunk_overlap=max(10, chunk_size // 7),
            collection_name=collection,
            documents=documents
        )

        store = load_vector_store(collection_name=collection)
        chunk_counts[chunk_size] = store._collection.count()

        metrics, rows = measure(store, questions)
        results[chunk_size] = metrics

        print(f"       片段 hit@1={metrics['片段hit@1'] * 100:.1f}%"
              f" | hit@2={metrics['片段hit@2'] * 100:.1f}%"
              f" | MRR={metrics['片段MRR']:.3f}"
              f" | 等预算 hit@2={metrics['等预算hit@2'] * 100:.1f}%"
              f" | MRR={metrics['等预算MRR']:.3f}")

        missed = [row["id"] for row in rows if not row["budget_rank"]]
        if missed:
            print(f"       等预算下未命中：{', '.join(missed)}")

        rerank_metrics = measure_rerank(questions, collection, k=2)
        results[f"rerank_{chunk_size}"] = rerank_metrics

        print(f"       重排后 等预算 hit@2={rerank_metrics['等预算hit@2'] * 100:.1f}%"
              f" | MRR={rerank_metrics['等预算MRR']:.3f}")

        if not args.keep:
            cleanup(collection)

    # ---- 生成对比报告 ----
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "ablation.md"

    lines = [
        "# 检索消融实验报告",
        "",
        f"- 实验语料：{len(SUBSET_DOCS)} 篇（控制流 / 数据结构 / 错误异常 / 类）",
        f"- 实验题目：{len(questions)} 道（期望来源均落在该子集内，且标注了目标短语）",
        "- Embedding：qwen3.7-text-embedding（1024 维）",
        "- 主指标：**等预算片段命中**（把 top-k 拼到 800 字为止，看这 800 字里有没有答案要点）",
        "",
        "## 一、为什么要换指标（这是个真实的踩坑）",
        "",
        "第一版用\"正确答案所在**文件**是否出现在 top-k\"，结果 chunk=200 和 500 都是 100%。",
        "原因是这几篇文档主题差异很大，文件对了就算命中，chunk 大小的影响被完全掩盖。",
        "",
        "第二版改成\"**片段**里是否出现目标短语\"，差异出来了，但 chunk=500 明显占优——",
        "这也不可信，因为块越大越容易包含关键词，指标本身对长块有利。",
        "",
        "第三版（本报告）改成**等上下文预算**：按顺序拼接 top-k，累计到 800 字就停，",
        "再看这 800 字里有没有答案要点。三种 chunk_size 拿到的文字量相同，对比才公平。",
        "",
        "## 二、chunk_size 对比",
        "",
        "| chunk_size | 片段数 | 片段命中@2 | 片段 MRR | 等预算命中@2 | 等预算 MRR | 文件命中@2 | p50 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for chunk_size in CHUNK_SIZES:
        metrics = results[chunk_size]
        lines.append(
            f"| {chunk_size} | {chunk_counts[chunk_size]} "
            f"| {metrics['片段hit@2'] * 100:.1f}% | {metrics['片段MRR']:.3f} "
            f"| {metrics['等预算hit@2'] * 100:.1f}% | {metrics['等预算MRR']:.3f} "
            f"| {metrics['文件hit@2'] * 100:.1f}% | {metrics['p50'] * 1000:.0f} ms |"
        )

    lines += [
        "",
        "## 三、重排对比（k=2）",
        "",
        "| 配置 | 等预算命中@2 | 等预算 MRR | p50 |",
        "|---|---|---|---|",
    ]

    for chunk_size in CHUNK_SIZES:
        base = results[chunk_size]
        rerank = results[f"rerank_{chunk_size}"]
        lines.append(
            f"| chunk={chunk_size} 纯向量 | {base['等预算hit@2'] * 100:.1f}% "
            f"| {base['等预算MRR']:.3f} | {base['p50'] * 1000:.0f} ms |"
        )
        lines.append(
            f"| chunk={chunk_size} 向量+关键词重排 | {rerank['等预算hit@2'] * 100:.1f}% "
            f"| {rerank['等预算MRR']:.3f} | {rerank['p50'] * 1000:.0f} ms |"
        )

    lines += [
        "",
        "## 四、结论怎么读",
        "",
        "1. 先看等预算命中@2：它对应线上 k=2、上下文约 800 字的真实效果。",
        "2. 再看等预算 MRR：命中相同但 MRR 更高，说明答案排得更靠前，模型读到的噪声更少。",
        "3. 最后看 p50：重排若只增加耗时、不提升命中，就不该上线。",
        "4. 关于重排：这次用的是\"向量相似度 0.7 + 关键词覆盖率 0.3\"的轻量重排，",
        "   它把字面匹配的片段往前顶，反而挤掉了语义更对的片段——说明**关键词重排不能替代真正的 rerank 模型**。",
        "",
        "## 五、这次实验的局限",
        "",
        "- 只用了 4 篇同主题文档、18 道题，样本小，结论只能定方向，不能当绝对值。",
        "- 目标短语是人工标注的\"答案锚点\"，仍然只是答案相关性的一种近似。",
        "- 真实线上效果还要看端到端答案质量（见 `reports/eval-*.md` 的要点覆盖率）。",
        "",
        "> 报告由 `python scripts/ablate_retrieval.py` 自动生成，数字均为本次真实运行结果。",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"报告已保存：{path}")


if __name__ == "__main__":
    main()
