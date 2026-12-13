# api/app.py
# DevMate HTTP 接口层：/chat 普通返回、/chat/stream SSE 流式、/sessions 会话管理、/health 自检。

import json
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import CHROMA_DIR, PROJECT_ROOT
from rag import ingest as knowledge
from rag.retrieval import load_vector_store

from .service import ChatService
from .store import MessageStore

# 被分析的那个代码库：运行时可切换，不再是 import 时定死的常量
from src.project import repo

DEFAULT_DB = PROJECT_ROOT / "data" / "sessions.db"
DEFAULT_COLLECTION = "devmate_documents"

# 单页面演示界面（纯静态，无需 Node 构建）
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# ==========================================
# 1. 请求 / 响应模型
# ==========================================

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="用户问题")
    thread_id: str | None = Field(default=None, description="会话 ID，不传则自动生成")


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    tools_used: list[str]
    tokens: int
    latency_ms: float


class CodeRootRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000, description="本地仓库绝对路径")


class CloneRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=500, description="Git 仓库地址")
    name: str | None = Field(default=None, max_length=80, description="自定义目录名，默认取仓库名")


# ==========================================
# 2. 应用工厂
# ==========================================

def create_app(service=None, store=None, vector_store=None) -> FastAPI:
    """构建 FastAPI 应用。

    service / store / vector_store 可注入——接口层测试时传入假实现，
    就不需要真实模型、真实 Embedding 与既有的向量库目录。
    """

    store = store or MessageStore(os.getenv("DEVMATE_DB", DEFAULT_DB))
    service = service or ChatService(store)

    app = FastAPI(
        title="DevMate API",
        description="可评测的代码库问答 Agent：知识库检索 + 项目结构 + 代码搜索 + 文件读取 + 环境查询",
        version="1.0.0",
    )

    # 方便本地前端 / 演示页面直接调
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.store = store
    app.state.service = service
    # 惰性创建：只有真正读写知识库时才连 Chroma，探活与对话都不该被它拖住
    app.state.vector_store = vector_store

    def vector_store_or_init():
        if app.state.vector_store is None:
            app.state.vector_store = load_vector_store()
        return app.state.vector_store

    # ---------- 演示界面 ----------

    if WEB_DIR.is_dir():
        app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

        @app.get("/", include_in_schema=False)
        def index():
            """根路径直接给聊天页面，省得演示时还要记 /web/index.html。"""
            return FileResponse(WEB_DIR / "index.html")

    # ---------- 自检 ----------

    @app.get("/health")
    def health():
        """不调用模型：只报配置与向量库现状，可放心做探活。"""

        info = repo.code_root_info()
        kb = {"collection": DEFAULT_COLLECTION, "path": str(CHROMA_DIR), "chunks": None, "error": ""}

        injected = app.state.vector_store

        if injected is not None:
            # 注入了向量库时以它为准，否则 /health 与 /documents 会出现两套数字
            try:
                kb["chunks"] = knowledge.count_chunks(injected)
            except Exception as error:
                kb["error"] = str(error)
        else:
            try:
                import chromadb

                client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                names = [item.name for item in client.list_collections()]
                kb["chunks"] = client.get_collection(DEFAULT_COLLECTION).count() if DEFAULT_COLLECTION in names else 0
            except Exception as error:  # 向量库没建好也要能探活
                kb["error"] = str(error)

        return {
            "status": "ok",
            "model": os.getenv("DASHSCOPE_MODEL", "qwen3.7-flash"),
            "thinking": os.getenv("QWEN_ENABLE_THINKING", "false"),
            # code_root 保持字符串，老调用方不用改；名称/来源另给字段
            "code_root": info["path"],
            "code_root_name": info["name"],
            "code_root_origin": info["origin"],
            "code_root_is_devmate": info["is_devmate"],
            "knowledge_base": kb,
            "sessions": len(store.list_sessions()),
        }

    # ---------- 代码库（前端直接换分析目标） ----------
    #
    # 有了这几个接口，换仓库就不用改 .env 再重启：
    # 页面上填本地路径、或粘一个 GitHub 地址，工具层下一次调用就指向新仓库。
    # 索引是每次现建的，所以切换后立刻生效。

    @app.get("/code-root")
    def read_code_root():
        return repo.code_root_info()

    @app.put("/code-root")
    def update_code_root(payload: CodeRootRequest):
        try:
            root = repo.set_code_root(payload.path)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        repo.save_code_root(root)
        return repo.code_root_info()

    @app.delete("/code-root")
    def clear_code_root():
        """撤销手动选择，回到 .env / DevMate 自身目录。"""
        repo.reset_code_root()
        repo.clear_saved_code_root()
        return repo.code_root_info()

    @app.post("/code-root/clone")
    def clone_code_root(payload: CloneRequest):
        try:
            repo.clone_repo(payload.url, payload.name)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        except FileExistsError as error:
            raise HTTPException(status_code=409, detail=str(error))
        except RuntimeError as error:
            # 网络 / 无 git / 超时：真实原因要透给页面，别只说"克隆失败"
            raise HTTPException(status_code=502, detail=str(error))

        repo.save_code_root()
        return repo.code_root_info()

    # ---------- 知识库维护 ----------
    #
    # 建库脚本 build_knowledge_base.py 是全量重建（删 collection 重写），
    # 这里走另一条路：只处理这一份文件，其余片段不动。加一篇文档不该重嵌两百多个片段。

    @app.post("/documents")
    async def upload_document(file: UploadFile = File(...)):
        """上传 .md / .txt，切分后增量写入向量库；同名文件按覆盖处理。"""

        raw = await file.read()

        if not raw:
            raise HTTPException(status_code=400, detail="文件为空")

        if len(raw) > knowledge.MAX_UPLOAD_BYTES:
            limit = knowledge.MAX_UPLOAD_BYTES // 1024 // 1024
            raise HTTPException(status_code=413, detail=f"文件超过 {limit} MB 上限")

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # PDF / Word 是二进制，解码就会失败。在这里拦住，比让二进制进切分器好定位得多
            raise HTTPException(
                status_code=400,
                detail="文件不是 UTF-8 纯文本；PDF / Word 请先转成 .md 或 .txt",
            )

        try:
            knowledge.sanitize_filename(file.filename)  # 先单独校验名字，把 415 和 400 区分开
        except ValueError as error:
            raise HTTPException(status_code=415, detail=str(error))

        try:
            return knowledge.ingest_text(vector_store_or_init(), file.filename, text)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        except Exception as error:
            # Embedding 失败（额度耗尽 / 网络不通）要让调用方看到真实原因，不能只说"上传失败"
            raise HTTPException(status_code=502, detail=f"写入向量库失败：{error}")

    @app.get("/documents")
    def list_documents():
        try:
            return knowledge.list_documents(vector_store_or_init())
        except Exception as error:
            raise HTTPException(status_code=503, detail=f"向量库不可用：{error}")

    @app.delete("/documents")
    def delete_document(source: str):
        try:
            removed = knowledge.delete_document(vector_store_or_init(), source)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        if not removed:
            raise HTTPException(status_code=404, detail=f"知识库里没有这份文档：{source}")

        return {"deleted": source, "chunks": removed}

    # ---------- 对话 ----------

    @app.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest):
        thread_id = payload.thread_id or uuid.uuid4().hex[:12]
        try:
            return service.ask(thread_id, payload.message)
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"对话失败：{error}")

    @app.post("/chat/stream")
    def chat_stream(payload: ChatRequest):
        """SSE 流式输出。事件：step（工具执行）/ token（答案增量）/ done / error。"""

        thread_id = payload.thread_id or uuid.uuid4().hex[:12]

        def event_stream():
            started = time.perf_counter()
            first_token_ms = None
            try:
                for kind, data in service.stream(thread_id, payload.message):
                    if kind == "token":
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                        yield f"event: token\ndata: {json.dumps({'text': data}, ensure_ascii=False)}\n\n"
                    elif kind == "step":
                        yield f"event: step\ndata: {json.dumps({'tool': data}, ensure_ascii=False)}\n\n"
                    else:
                        payload_out = dict(data)
                        # 首字延迟要真实上报，不能留 None 让前端猜
                        payload_out["first_token_ms"] = first_token_ms
                        payload_out["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
                        yield f"event: done\ndata: {json.dumps(payload_out, ensure_ascii=False)}\n\n"
            except Exception as error:
                body = {"detail": f"流式输出失败：{error}", "thread_id": thread_id}
                yield f"event: error\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

            # 让日志里能看到整条流的耗时
            print(f"[SSE] thread={thread_id} 用时 {time.perf_counter() - started:.1f}s")

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # 关掉 nginx 缓冲，否则流式会被攒成一次性返回
            },
        )

    # ---------- 会话管理 ----------

    @app.get("/sessions")
    def list_sessions():
        return {"sessions": store.list_sessions()}

    @app.get("/sessions/{thread_id}")
    def get_session(thread_id: str):
        messages = store.messages(thread_id)

        if not messages:
            raise HTTPException(status_code=404, detail=f"会话不存在：{thread_id}")

        return {"thread_id": thread_id, "messages": messages}

    @app.delete("/sessions/{thread_id}")
    def delete_session(thread_id: str):
        if not store.delete_session(thread_id):
            raise HTTPException(status_code=404, detail=f"会话不存在：{thread_id}")
        return {"deleted": thread_id}

    return app


app = create_app()


# 启动时恢复上次在前端选过的仓库。
# 测试环境用 DEVMATE_IGNORE_SAVED_ROOT=1 跳过：单元测试不该被本机状态文件影响。
if os.getenv("DEVMATE_IGNORE_SAVED_ROOT") != "1":
    repo.load_saved_code_root()
