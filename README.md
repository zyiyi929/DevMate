# DevMate

面向开发学习与软件开发场景的智能技术助手。

> 当前进度：**第一阶段已完成** —— Python 环境搭建、Qwen 大模型接入、基础问答。
> 本项目按阶段逐步开发，README 只描述当前真实实现的功能；完整规划见 `项目说明.txt`。

## 现在能做什么

- 通过阿里云百炼的 OpenAI 兼容接口调用 Qwen（`qwen-plus`）
- 单次问答、离线配置自检、连续多轮对话
- API Key 通过 `.env` 管理，不写进代码、不进入仓库

## 开发环境

| 项目 | 版本 / 说明 |
|---|---|
| 系统 | Windows 11 |
| Python | 3.12.7 |
| 依赖管理 | uv 0.13.8 |
| 框架 | langchain 1.5.0 / langchain-openai 1.8.0 |
| 编辑器 | VS Code |

依赖记录在 `pyproject.toml`，精确版本锁定在 `uv.lock`。

## 快速开始

```powershell
git clone <你创建仓库后得到的地址>
cd DevMate
uv sync
Copy-Item .env.example .env
```

打开 `.env` 填入自己的百炼 API Key（另外两项可保持默认），然后：

```powershell
.\.venv\Scripts\Activate.ps1
python main.py                            # 第一版：输入一个问题，得到一次回答
python src/project/chat_qwen.py --check    # 离线自检，不联网、不产生费用
python src/project/chat_qwen.py --chat     # 交互式多轮对话，输入 exit 退出
```

若终端提示无法识别 `uv`，说明它不在当前终端的 PATH 中：重开终端，或使用完整路径 `$HOME\.local\bin\uv.exe`。也可以直接激活上面的虚拟环境后用 `python` 运行，效果相同。

## 两个入口的关系

| 文件 | 定位 |
|---|---|
| `main.py` | 第一阶段手写的第一版：加载配置、接收一次输入、调用模型、异常捕获 |
| `src/project/chat_qwen.py` | 增强版：`--check` 离线自检、默认单次验证、`--chat` 多轮对话；用 `__file__` 绝对路径定位 `.env`，不依赖工作目录 |

现阶段两个入口并存，后续会按 `项目说明.txt` 的目标结构（`app/core`、`app/rag` 等）逐步拆分合并。

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `DASHSCOPE_API_KEY` | 是 | 无 | 百炼 API Key |
| `DASHSCOPE_BASE_URL` | 否 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 必须与 Key 所属地域一致，跨地域调用会返回 401 |
| `DASHSCOPE_MODEL` | 否 | `qwen-plus` | 模型 ID |

`.env.example` 只含占位符；`.env`、`.venv/` 均已被 `.gitignore` 忽略。**请勿把真实 Key 写进模板、代码或日志。**

## 目录结构

```text
DevMate/
├── main.py                     # 第一版程序入口
├── src/project/chat_qwen.py    # 增强版模型连接与对话模块
├── .env.example                # 环境变量模板（可提交）
├── .gitignore
├── pyproject.toml / uv.lock    # 依赖配置与锁定
├── .vscode/                    # 解释器与调试配置
├── 日志/                       # 分阶段开发记录
└── 项目说明.txt                # 需求规格说明书与六阶段实施计划
```

## 开发路线

1. **基础环境与大模型连接 —— 已完成**（详见 `日志/第一阶段.txt`）
2. RAG 知识库 —— 待开始
3. Agent 与工具调用 —— 待开始
4. FastAPI 后端与 SQLite —— 待开始
5. 系统完善与测试评估 —— 待开始
6. 项目整理与 GitHub 展示 —— 进行中

## 安全约定

- API Key 只通过环境变量传入；`.env`、`.venv/`、`.workbuddy/` 均不入库
- 第一版 Agent 只允许只读分析本地文件，不允许自动修改文件、删除文件或执行任意命令
- 所有测试结论与指标必须来自真实运行结果
