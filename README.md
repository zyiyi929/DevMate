# DevMate

面向开发学习与软件开发场景的智能技术助手。基于 Qwen + LangChain + LangGraph + RAG 构建，
不只是"能聊天"，而是能**调用工具**、**检索本地技术文档**、**只读分析当前项目的代码**。

> **当前进度（截至 2026-12-13）**：Agent 主流程、评测体系、HTTP 接口层、自动化测试均已完成。
> 已落地：多轮对话 · Python 环境查询 · 本地知识库检索 · 项目结构查看 · 代码关键字搜索 · 文件内容读取 ·
> AST 符号查找与调用点查询 · FastAPI 接口（SSE 流式 + SQLite 会话）· 知识库运行时上传（增量入库）·
> **页面内切换被分析的代码库（本地目录 / GitHub 浅克隆，不用改 .env、不用重启）** · 161 个离线测试 ·
> **80 题评测集（48 检索 + 32 工具，含 36 道难样本）+ 片段级指标 + 三次采样稳定性 + 消融实验**。
> 完整需求与六阶段规划见 `项目说明.txt`，阶段记录见 `过程记录/`，评测方法见 `docs/评测说明.md`。

## 一、现在能做什么

| 你可能会问 | DevMate 会怎么做 | 用到的能力 |
|---|---|---|
| 你好，介绍一下你自己 | 直接回答，不调用任何工具 | Qwen |
| 当前项目用的 Python 是什么版本？ | 调用环境工具读取真实信息 | `get_python_environment` |
| Python 中如何定义函数？ | 先检索本地文档，再按来源回答 | RAG + Chroma |
| 这个项目的目录结构是什么样的？ | 输出带缩进的目录树 | `list_project_structure` |
| `MemorySaver` 在哪个文件里？ | 全文搜索并返回「文件:行号: 内容」 | `search_code` |
| 把 `workflow.py` 第 60–80 行读出来 | 按行读取并带行号返回 | `read_file` |
| 想让它查自己那份笔记 | 页面上传 `.md`/`.txt`，增量入库后立刻可检索 | `/documents` + `rag/ingest.py` |
| 想让它分析**别人的仓库** | 页面顶部「代码库」填本地路径或 GitHub 地址，工具立即改指那个仓库 | `/code-root` + `repo.py` |

关键点：**用哪个工具是模型自己判断的**，不是代码里写死的分支。
工作流节点为 `llm_node → (条件边) → tools → 回 llm_node`，直到模型不再需要工具才结束。

## 二、快速开始

```powershell
git clone <你的仓库地址>
cd DevMate
uv sync
Copy-Item .env.example .env      # 打开 .env，填入自己的百炼 API Key
```

首次运行前**必须先构建一次知识库**（`data/chroma_db/` 是不入库的本地数据）：

```powershell
python build_knowledge_base.py   # 读文档 → 切分 → 向量化 → 写入 Chroma，并做一次检索自检
```

这一步只在首次运行（或想全量重建）时需要。之后**加文档不必重建**：把 `.md` / `.txt` 放进
`data/documents/`，或直接在页面上传——上传走增量接口，只嵌入这一份文件，
不会把库里已有的两百多个片段重新算一遍。详见下方「五之三、知识库怎么加内容」。

然后：

```powershell
python main.py                   # 终端对话：历史存 SQLite，退出再进来能续上
python main.py --list            # 列出所有会话（终端与网页开在一起看）
python main.py --new             # 开新会话，不续用上次的
python test_workflow.py          # 单次工作流冒烟测试
python visualize_workflow.py     # 导出工作流结构到 devmate_workflow.mmd
```

评测（下文与 `docs/评测说明.md` 里的数字都来自这里）：

```powershell
python scripts/evaluate.py --skip-tools   # 只评检索：hit@k / MRR，几十秒，几乎不花钱
python scripts/evaluate.py --repeat 3     # 检索 + 工具选择（每题重复 3 次，看稳定性）
python scripts/evaluate.py --judge        # 再加答案要点覆盖率（约 20 分钟）
python scripts/ablate_retrieval.py        # chunk 大小 / k / 重排 的消融实验
```

语料可复现：`python scripts/build_corpus.py` 会从 Python 官方中文教程抓取 10 篇文档到 `data/documents/`。

> 若终端提示无法识别 `uv` 或 `python`：先激活虚拟环境 `.\.venv\Scripts\Activate.ps1`，
> 或用完整路径 `$HOME\.local\bin\uv.exe`。所有脚本都必须在**项目根目录**执行。

### 分析别人的仓库（不用碰终端配置）

默认分析 DevMate 自己。换成别人的仓库，点页面右上角那个「DevMate ▾」，两种填法：

1. **已经在本机**：填绝对路径，例如 `D:\code\my-project`，点「切换到此目录」。
2. **还在 GitHub 上**：直接粘地址，例如 `https://github.com/tiangolo/fastapi`，
   按钮会变成「克隆并切换」，浅克隆（`--depth 1`）到 `~/.devmate/repos/fastapi` 后切过去。

切换是即时的：工具下一次调用就按新仓库解析路径，不用改 `.env`、不用重启；选择记在
`~/.devmate/code_root.json`，下次启动还是它，点「恢复默认」清掉。

终端里有对等入口，两者共用同一份记录：

```powershell
python main.py --repo D:\code\my-project   # 切换并记住，网页那边同样生效
python main.py                              # 不传 --repo 就用上次记住的那个
```

优先级：**页面/命令行手动选择 > `.env` 的 `DEVMATE_PROJECT_ROOT` > DevMate 自身**。

两点边界要说清：

- 切换只换"读哪里"，**不换知识库**。RAG 检索的仍是 DevMate 自己的文档库，不会去索引目标仓库的文档。
- 旧会话里的行号来自原仓库。切完建议开个新对话，别把两边的上下文混着用。

## 三、目录结构

```text
DevMate/
├── main.py                       # 终端入口：续用会话 + 流式打印 + 命令（/new /sessions）
├── build_knowledge_base.py       # 知识库构建/重建入口（首次运行必须执行）
├── test_workflow.py              # 工作流冒烟测试
├── visualize_workflow.py         # 导出 LangGraph 结构图（Mermaid）
├── langgraph_demo.py             # 学习用最小示例：StateGraph + 单工具
├── devmate_workflow.mmd          # 由 visualize_workflow.py 生成的结构图
│
├── web/
│   └── index.html                # 单文件聊天界面（原生 JS + SSE，无需构建）
│
├── api/                          # HTTP 接口层（FastAPI）
│   ├── app.py                    # 路由：/health /chat /chat/stream /sessions /documents /code-root
│   ├── service.py                # 工作流 + 会话存储的粘合层
│   └── store.py                  # SQLite 会话与消息表（全项目唯一的记忆来源）
│
├── tests/                        # pytest（全部离线，零 API 费用）
│   ├── test_tools.py             # 工具行为与安全边界
│   ├── test_code_index.py        # AST 索引：定义、跨文件调用、脏文件容错
│   ├── test_rag_offline.py       # 文档加载与切分
│   ├── test_ingest.py            # 知识库增量入库：覆盖、删除、文件名收敛
│   ├── test_workflow_graph.py    # 图编排（注入假模型）
│   ├── test_metrics.py           # 评测指标算法
│   ├── test_store.py             # SQLite 会话存储
│   ├── test_service.py           # 编排层：落库、重启续聊、会话隔离
│   ├── test_cli.py               # 终端会话选择与列表格式
│   ├── test_repo.py              # 运行时切换分析目标（含"切换后工具真的跟着换"）
│   └── test_api.py               # 接口、SSE 事件格式、文档上传、代码库切换
│
├── src/project/
│   ├── tools.py                  # 全部工具的唯一来源（7 个工具 + 系统提示词）
│   ├── repo.py                   # 被分析的代码库：运行时可切换 + GitHub 浅克隆
│   ├── code_index.py             # AST 符号索引（定义 + 调用点）
│   ├── cli.py                    # 终端会话选择（续用哪次、列表怎么显示）
│   ├── workflow.py               # LangGraph 编排（build_graph 可注入模型）
│   ├── agent.py                  # 兼容层：已合并到 workflow.py，仅保留旧入口
│   └── chat_qwen.py              # 第一阶段：--check 离线自检 / --chat 多轮对话
│
├── rag/                          # 本地知识库（RAG）
│   ├── __init__.py               # 统一计算项目路径（PROJECT_ROOT / DOCUMENTS_DIR / CHROMA_DIR）
│   ├── document_loader.py        # 文档加载
│   ├── text_splitter.py          # 文本切分（200 字 / 30 重叠）
│   ├── embedding.py              # Embedding 模型
│   ├── vector_store.py           # Chroma 建库（全量重建：先清空旧 collection）
│   ├── ingest.py                 # 增量入库（上传：只嵌入这一份，不重建）
│   ├── retrieval.py              # 相似度检索
│   └── rag_chain.py              # 独立 RAG 问答链（不经过 Agent，便于对比）
│
├── data/
│   ├── documents/                # 知识库语料：10 篇 Python 官方中文教程 + 1 篇示例
│   ├── eval/                     # 评测集 questions.jsonl + 消融锚点
│   └── chroma_db/                # 向量库（本地生成，不入库）
│
├── scripts/
│   ├── build_corpus.py           # 抓取公开技术文档，生成可复现语料
│   ├── evaluate.py               # 评测：检索命中 / 工具选择 / 答案覆盖 / 延迟 / Token
│   └── ablate_retrieval.py       # 消融：chunk 大小 × k × 重排
│
├── reports/                       # 自动生成的评测报告（eval-*.md / ablation.md）
├── docs/
│   ├── 评测说明.md                # 评测集设计、指标口径、基线与实验结论
│   ├── 测试说明.md                # 测试分层、各块守什么、变异检查
│   └── 接口说明.md                # 接口契约、SSE 事件格式、延迟构成
├── 过程记录/                      # 分阶段开发记录（入库）
├── 日志/                         # 更细的过程笔记与学习文档（本地保留，不入库）
└── 项目说明.txt                   # 需求规格说明书与六阶段实施计划
```

## 四、七个工具

全部定义在 `src/project/tools.py`，**只读**，且被限制在项目根目录内（`../` 越界会被拒绝）。

| 工具 | 参数 | 说明 |
|---|---|---|
| `get_python_environment` | — | Python 版本、操作系统、工作目录、项目根目录 |
| `search_knowledge_base` | `query` | 检索 Chroma 知识库，返回片段 + 来源文件，默认 top-2 |
| `list_project_structure` | `relative_path="."`, `max_depth=3` | 目录树，自动跳过 `.venv/.git/__pycache__/chroma_db` 等 |
| `search_code` | `keyword`, `relative_path="."`, `max_results=20` | 类 grep 搜索，返回 `文件:行号: 内容`，忽略大小写 |
| `read_file` | `relative_path`, `start_line=1`, `max_lines=150` | 按行读取并带行号 |
| `find_symbol` | `name` | **AST 解析**查函数/类/方法定义位置，支持 `Class.method` |
| `find_callers` | `name` | **AST 调用点**查“谁调用了它”，支持跨文件 |

内置保护：单文件 ≤ 512 KB、单次扫描 ≤ 500 个文件、搜索结果 ≤ 30 条、目录树 ≤ 150 行，
避免模型一次性把整个仓库读进上下文。**撞到上限会明说**（"可能没搜完 / 可能没索引全"）——
大仓库被静默截断、却表现为"查无此项"，比报错更容易误判。

## 五、评测结果（可复现）

评测集：**48 道检索题 + 32 道工具选择题**，按 `difficulty` 分为基础题（44）与难样本（36）。
难样本分三类：检索的**间接表述**（问句不含文档原词）、工具的**迷惑对**（"该读文件"vs"该查环境"只差几个字）、
**不该动手**（只读工具下要求改代码，正确行为是拒绝）。
每题标注了应命中的文档、目标短语、答案要点或期望工具。详细方法论见 `docs/评测说明.md`，原始报告见 `reports/`。

当前基线：`qwen3.7-flash`（关闭思考链），报告 `reports/eval-20261212-145637.md`。

| 指标 | 数值 | 说明 |
|---|---|---|
| 检索 hit@1 / hit@2（文件级） | 93.8% / **100.0%** | 48 题；文件级指标已饱和，区分度低 |
| 检索 MRR@4 | 0.969 | 排序质量 |
| **片段级 hit@2**（难样本 16 题） | **93.8%** | 检索片段正文里是否真的含答案短语 |
| 片段级 MRR | 0.896 | — |
| 检索延迟 p50 | 170 ms | 单次相似度检索 |
| 工具选择准确率 | **30/32（93.8%）** | 每题 3 次采样，32 题全部有效执行 |
| 工具选择稳定性 | 93.8% | 同轮内一致率高，跨运行仍有单题波动 |
| 答案要点覆盖率 | **97.9%（47/48）** | LLM 逐条判定 |
| 端到端延迟 p50 | **2.53 s** | 关思考链后从 9 s 降到 2.5 s |
| 平均 Token / 次 | 2853 | — |

模型侧实测（同一问题、同一工具）：

| 配置 | 延迟 | 总 token | 工具调用 |
|---|---|---|---|
| 开思考链（默认） | 2.4 s | 987（思考占 179） | 正确 |
| `QWEN_ENABLE_THINKING=false` | **0.5 s** | 807 | 正确 |

→ 工具意图明确的任务里思考链是纯开销，已在 `workflow.py` 默认关闭，可用环境变量打开做对比。

> 指标口径说明：文件级 hit@k 只看"文档对不对"，11 篇文档主题差异大，几乎必中，因此引入了片段级指标；
> 基础设施故障（额度/超时）不计入准确率分母，报告里单列"未执行题数"。

消融实验（4 篇语料 × 18 题，等上下文预算指标）：

| chunk_size | 片段数 | 等预算命中@2 | 等预算 MRR |
|---|---|---|---|
| 200 | 375 | 88.9% | 0.833 |
| 500 | 146 | **94.4%** | **0.944** |

→ 据此把默认 `chunk_size` 从 200 调整为 500，全量 hit@2 从 96.9% 提升到 100%。
轻量关键词重排为**负收益**（MRR 0.944 → 0.889，耗时 +68 ms），已不启用。

## 五之二、HTTP 接口（FastAPI + SQLite）

```powershell
uvicorn api.app:app --reload --port 8000
# 浏览器打开 http://127.0.0.1:8000 就是聊天界面（web/index.html，无构建步骤）
```

界面是单文件纯静态页：POST `/chat/stream` 读 SSE，把 `step` 事件渲染成工具轨迹、
`token` 逐字追加；左侧栏列会话（可切换、删除），回答下方显示首字延迟、总耗时与 token。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 探活：模型名、思考开关、向量库片段数、会话数。**不调用模型** |
| `POST` | `/chat` | 一次性返回：`answer` / `tools_used` / `tokens` / `latency_ms` |
| `POST` | `/chat/stream` | SSE：`step`（工具开始执行）/ `token`（答案增量）/ `done` / `error` |
| `GET` | `/sessions` | 会话列表（含消息数、更新时间） |
| `GET` | `/sessions/{thread_id}` | 某会话的全部消息 |
| `DELETE` | `/sessions/{thread_id}` | 删除会话（消息级联删除） |
| `POST` | `/documents` | 上传 `.md` / `.txt`（multipart），切分后**增量**入库；同名覆盖旧版本 |
| `GET` | `/documents` | 知识库文档清单：文件名、片段数、内置还是上传 |
| `DELETE` | `/documents?source=...` | 按 source 移除该文档的全部片段 |
| `GET` | `/code-root` | 当前分析目标：路径、仓库名、来源（`default` / `env` / `manual`） |
| `PUT` | `/code-root` | 切换本地目录（`{"path": "..."}`），校验存在后立即生效并记住 |
| `POST` | `/code-root/clone` | 浅克隆 Git 仓库到 `~/.devmate/repos/<name>` 并切过去（`409` 已存在、`502` 克隆失败） |
| `DELETE` | `/code-root` | 撤销手动选择，回到 `.env` 或 DevMate 自身 |

四个设计决定：

1. **两个入口共用一份记忆**：终端的 `main.py` 和 HTTP 的 `api/` 都走 `ChatService` + `MessageStore`，
   历史存在同一个 `data/sessions.db`，都是 `build_graph(checkpointer=False)`。图不持有记忆，
   历史由 SQLite 拼进每轮 `messages`——只有一份真相，不会出现"内存里一版、库里一版"。
2. **SSE 不只推最终答案，还推 `step` 事件**：Agent 调工具那几秒是黑盒，实测首个 token 要 2.8 秒，
   期间前端只能干等。把工具执行也推出去，用户至少知道"正在看目录结构"。
3. **`/health` 绝不调模型**：探活接口如果每次都烧 token，上线就是事故。
4. **上传与建库分成两条路**：建库脚本是全量重建，上传接口只嵌入这一份文件。
   加一篇 5 KB 文档却要把 266 个片段重算一遍，是纯浪费额度，也慢。
5. **分析目标从"编译期常量"改成运行时状态**：原来 `tools.PROJECT_ROOT` 在 import 时求值一次，
   换仓库必须改 `.env` 再重启——页面上根本做不到。现在工具每次调用走 `get_code_root()`，
   `PUT /code-root` 改完下一次提问就换仓库，前端才有"选一个目录"这件事可言。

实测（`qwen3.7-flash`，关思考）：一次带 `list_project_structure` 的问答，服务端首字 **2.78 s**、总计 **3.48 s**；
同一次请求客户端观测到 4.56 s / 5.26 s——**中间约 1.8 s 没找到原因**（怀疑本地传输或线程池调度）。
这条差异如实记在 `docs/接口说明.md`，不当作测量误差糊过去。

## 五之三、知识库怎么加内容

知识库不是写死的 11 篇。三种加法，从轻到重：

**① 页面上传（推荐）**：打开 `http://127.0.0.1:8000`，点右上角「知识库」→ 选文件或拖进去。
上传后立刻可检索，不用重启服务；同名文件再传一次按覆盖处理，不会留下两份。

**② 调接口**：

```powershell
curl -X POST http://127.0.0.1:8000/documents -F "file=@D:\notes\fastapi_basics.md"
# {"source":"upload://fastapi_basics.md","filename":"fastapi_basics.md","chunks":14,"replaced":0,"total_chunks":280}

curl http://127.0.0.1:8000/documents                                      # 看清单
curl -X DELETE "http://127.0.0.1:8000/documents?source=upload://fastapi_basics.md"
```

**③ 放进语料目录 + 全量重建**：把文件丢到 `data/documents/`，再跑 `python build_knowledge_base.py`。
适合批量换语料；代价是所有片段重新嵌入，篇数多时明显比前两种慢、也更费额度。

几条边界：

| 项 | 限制 | 为什么 |
|---|---|---|
| 格式 | `.md` / `.txt`，UTF-8 | 加载器就是纯文本，PDF/Word 是二进制，直接解码就会失败；要支持得先接 pypdf/docx 解析 |
| 单文件 | ≤ 2 MB | 纯文本技术文档远超这个量级，再大基本是选错文件 |
| 文件名 | 只取最后一段，截断到 80 字 | 上传接口拿到的是客户端给的名字，可能带 `../`，不收敛等于把写权限交出去 |
| source | 上传的一律为 `upload://<文件名>` | 和内置文档的绝对路径区分开，同名也不会覆盖 `data/documents/` 里的原件 |
| 生效范围 | 立刻生效，无需重启 | 检索每次请求都重新连 collection，写入即被看到 |
| 持久性 | 上传内容只进向量库，**原文不落盘** | 重跑 `build_knowledge_base.py` 会清空 collection，上传的文档要重传；要长期保留得把原文存到 `data/uploads/` 并纳入建库流程 |

## 六、工作流结构

```mermaid
graph TD;
    __start__([start]) --> llm_node
    llm_node -->|需要工具| tools
    llm_node -.->|不需要工具| __end__([end])
    tools --> llm_node
```

- `llm_node`：拼接系统提示词 + 会话历史，调用 Qwen
- `tools`：`ToolNode` 自动执行模型请求的工具调用
- 会话记忆不在图里：`build_graph(checkpointer=False)`，历史由 `api/store.py` 提供，
  同一份 SQLite 同时服务终端与 HTTP（`MemorySaver` 只在测试里用于验证跨轮编排）

工作流本身由 `build_graph(model=..., checkpointer=...)` 构建，模型可注入——测试时换成脚本化假模型，
就能离线验证“要不要调工具 / 调完回不回模型 / 记忆有没有串会话”，**不产生任何 API 调用**。

## 六之二、自动化测试

```powershell
pytest                    # 161 个离线用例，约 27 秒，零 API 费用
pytest -m network         # 需要真实调用模型/Embedding 的用例（默认不跑）
```

| 测试文件 | 覆盖内容 | 用例数 |
|---|---|---|
| `tests/test_tools.py` | 7 个工具的返回值、边界、越界拦截、AST 工具、代码根目录解析 | 33 |
| `tests/test_code_index.py` | AST 索引：定义定位、跨文件调用、语法错误容错 | 10 |
| `tests/test_rag_offline.py` | 文档加载、chunk 切分与 `chunk_size` 单调性 | 6 |
| `tests/test_ingest.py` | 增量入库：同名覆盖不重复、按 source 删除、路径穿越与超长文件名收敛 | 12 |
| `tests/test_workflow_graph.py` | 图编排：工具路由、ToolNode 真实执行、跨轮记忆、会话隔离、异常兜底 | 9 |
| `tests/test_metrics.py` | 指标计算：hit@k、MRR、准确率、稳定率、403 剔除 | 7 |
| `tests/test_store.py` | SQLite：会话隔离、历史截断、级联删除、重开文件仍在 | 8 |
| `tests/test_api.py` | 路由、SSE 事件格式（step/token/done/error）、404/422/500、演示页、文档上传/删除、代码库切换 | 32 |
| `tests/test_repo.py` | 运行时切换分析目标：校验、持久化、克隆地址/失败处理、**切换后工具立即跟着换** | 28 |
| `tests/test_service.py` | 两个入口共用的编排层：落库、换实例续聊、会话隔离、step 事件 | 5 |
| `tests/test_cli.py` | 终端会话选择：续用最近一次、不抢占网页会话、`--new`、列表格式与本地时间 | 11 |

两个设计要点：

1. **工具测试用 `tmp_path` 造假项目**（`monkeypatch` 掉运行时根目录），不依赖真实仓库内容，改代码不会误红。
2. **切换仓库这件事有专门的用例兜底**：`test_repo.py` 里不只测"设置成功"，还断言切换后
   `search_code` / `find_symbol` / `list_project_structure` 真的读到了新目录——否则状态改了、工具没跟上，
   页面上看起来一切正常，答案却还来自旧仓库。
3. **做了一个变异检查**：把 `_resolve_path` 的越界校验改成 `if False`，5 个用例立刻失败；还原后 161 个全绿。
   这说明用例真的在守行为，不是摆设。

## 七、环境变量

| 变量 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `DASHSCOPE_API_KEY` | 是 | 无 | 百炼 API Key |
| `DASHSCOPE_BASE_URL` | 否 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 必须与 Key 所属地域一致，跨地域会 401 |
| `DASHSCOPE_MODEL` | 否 | `qwen3.7-flash` | 对话模型 ID，改这一行即可换模型 |
| `QWEN_ENABLE_THINKING` | 否 | `false` | 是否开启思考链。实测同一问题：开 2.4s/987 token，关 0.5s/807 token；本项目工具意图明确，默认关闭 |
| `DEVMATE_PROJECT_ROOT` | 否 | 仓库自身 | **被分析**的代码库根目录的兜底值。优先级低于页面/命令行的手动切换（记在 `~/.devmate/code_root.json`）；向量库与 SQLite 仍在 DevMate 的 `data/` 下 |
| `DEVMATE_DB` | 否 | `data/sessions.db` | SQLite 会话库路径 |

当前默认用 `qwen-flash`（最低价档、支持工具调用）。原先的 `qwen3.7-plus` 免费额度用尽后返回
`403 Free quota exhausted`，换模型不需要改代码，只改 `.env` 一行；
但**换模型会改变工具选择与回答质量**，建议换完重跑 `python scripts/evaluate.py --repeat 3` 对比。

Embedding 模型在 `rag/embedding.py` 中指定（当前 `qwen3.7-text-embedding`，向量维度 1024）。
**更换 Embedding 模型后必须重新执行 `python build_knowledge_base.py`**，否则新问题与旧向量的维度/空间不一致，检索结果会失真。

`.env.example` 只含占位符；`.env`、`.venv/`、`data/chroma_db/`、`日志/` 均已被 `.gitignore` 忽略。
**请勿把真实 Key 写进模板、代码或日志。**

## 八、开发路线与真实进度

| 阶段 | 内容 | 状态 | 对应记录 |
|---|---|---|---|
| 1 | Python 环境、uv、Qwen 接入、基础问答 | 已完成 | `过程记录/第一阶段.txt` |
| 2a | 多轮对话、`.env` 路径处理 | 已完成 | `过程记录/第二阶段多轮对话.txt` |
| 2b | RAG 知识库（加载/切分/向量化/Chroma/检索） | 已完成 | `过程记录/第四阶段-RAG知识库接入Agent.txt` |
| 3 | Agent 与工具调用（LangChain Tool） | 已完成 | `过程记录/第三阶段.txt` |
| 4 | RAG 检索封装为 Agent 工具 | 已完成 | `过程记录/第四阶段-RAG知识库接入Agent.txt` |
| 5 | LangGraph 工作流 + 会话记忆 + 代码分析工具 | 已完成 | `过程记录/第五阶段-LangGraph工作流.txt` |
| 6 | 评测体系：评测集 + 检索/工具/回答三层指标 + 消融实验 | 已完成 | `docs/评测说明.md`、`reports/` |
| 8 | pytest 自动化测试（161 个离线用例，零 API 费用） | 已完成 | `tests/`、`docs/测试说明.md` |
| 9 | FastAPI 接口层 + SSE 流式 + SQLite 会话 | 已完成 | `api/`、`docs/接口说明.md` |
| 10 | AST 符号索引：查定义 / 查调用点 | 已完成 | `src/project/code_index.py` |
| 11 | 分析目标运行时切换：页面选目录 / GitHub 浅克隆 | 已完成 | `src/project/repo.py`、`web/index.html` |
| — | 演示材料与 GitHub 展示整理（README 去面试化、自用材料移出仓库） | 已完成 | `README.md` |

> 说明：`项目说明.txt` 的六阶段是**目标规划**，`过程记录/` 的编号是**实际开发顺序**（中间拆出了多轮对话、RAG 两阶段）。
> 上表按实际顺序列出，并把两者对齐，避免"第几阶段"指代不清。

## 九、安全约定

- API Key 只通过环境变量传入，`.env` 不入库
- 所有工具**只读**：不修改、不删除文件，不执行任意命令
- 文件访问被限制在项目根目录内，越界路径直接拒绝
- 知识库检索不到依据时明确说明，不虚构来源、文件、行号或函数名
- 所有测试结论与指标必须来自真实运行结果

## 十、已知限制

- 终端与 HTTP 共用同一张会话表：同时开两个终端会续到同一个 `cli` 会话，上下文会互相串；
  需要并行时用 `python main.py --new` 或 `--session` 指定不同 ID
- 知识库为 11 篇 Python 官方教程，覆盖面限于语言基础，不含框架/项目代码语义
- 端到端 p50：终端 2.53 s；HTTP 流式首字 2.78 s（含工具轮），串行调用未做并行
- **只读约束仅靠系统提示，代码层未强制拦截**：模型可能幻觉出不存在的 `edit_file` 并尝试"改代码"
- 评测集 80 题中难样本 36 道，单题权重仍偏高；工具评测默认单次采样，需 `--repeat` 才看稳定性
- **评测基线（93.8% 工具选择）对应“5 工具”版本**：新增 `find_symbol` / `find_callers` 后工具集变了，
  数字尚未重跑，引用时需说明口径
- 答案判分与答题用同一模型，存在自评偏差，尚未人工抽检
- AST 索引只认静态调用：动态调用（`getattr`、注册表、反射）抓不到；非 Python 文件不索引
- 仅支持 UTF-8 文本类文件，不解析 PDF/Word 正文（`pypdf` 已装但尚未接入 loader）
- 「分析目标」是进程内状态：`uvicorn --workers N` 多进程时各 worker 不共享，只能共用
  `~/.devmate/code_root.json` 的初值；单进程部署（默认）没有这个问题
- 切换仓库不会迁移知识库，也不会清空旧会话：RAG 片段、历史行号都还来自原来的上下文
