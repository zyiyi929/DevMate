# tests/test_api.py
# HTTP 层测试：用假服务注入，验证路由、SSE 事件格式、错误码。不调用模型。

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.store import MessageStore
from rag import ingest


class FakeService:
    """按固定剧本返回，便于断言接口层行为。"""

    def __init__(self):
        self.calls = []

    def ask(self, thread_id, message):
        self.calls.append((thread_id, message))
        return {
            "thread_id": thread_id,
            "answer": f"收到：{message}",
            "tools_used": ["search_code"],
            "tokens": 123,
            "latency_ms": 45.6,
        }

    def stream(self, thread_id, message):
        self.calls.append((thread_id, message))
        yield "step", "list_project_structure"
        yield "token", "你好"
        yield "token", "，世界"
        yield "final", {
            "thread_id": thread_id,
            "answer": "你好，世界",
            "tools_used": [],
            "tokens": 66,
            "latency_ms": 12.3,
        }


class BrokenService(FakeService):
    def ask(self, thread_id, message):
        raise RuntimeError("模型炸了")

    def stream(self, thread_id, message):
        raise RuntimeError("流也炸了")
        yield  # 让函数保持生成器语义


@pytest.fixture
def client(tmp_path, vector_store):
    store = MessageStore(tmp_path / "api.db")
    app = create_app(service=FakeService(), store=store, vector_store=vector_store)
    with TestClient(app) as test_client:
        test_client.store = store
        yield test_client


# ==========================================
# 1. 自检
# ==========================================

def test_health_does_not_call_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "chunks" in body["knowledge_base"]


# ==========================================
# 2. 普通对话
# ==========================================

def test_chat_returns_structured_answer(client):
    response = client.post("/chat", json={"message": "看一下 README", "thread_id": "t1"})

    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == "t1"
    assert body["answer"] == "收到：看一下 README"
    assert body["tools_used"] == ["search_code"]


def test_chat_generates_thread_id_when_missing(client):
    body = client.post("/chat", json={"message": "hi"}).json()

    assert body["thread_id"]
    assert len(body["thread_id"]) == 12


def test_chat_rejects_empty_message(client):
    response = client.post("/chat", json={"message": ""})

    assert response.status_code == 422


def test_chat_reports_model_failure_as_500(tmp_path):
    app = create_app(service=BrokenService(), store=MessageStore(tmp_path / "x.db"))
    with TestClient(app, raise_server_exceptions=False) as broken:
        response = broken.post("/chat", json={"message": "hi"})

    assert response.status_code == 500
    assert "对话失败" in response.json()["detail"]


# ==========================================
# 3. SSE 流式
# ==========================================

def test_stream_emits_token_and_done_events(client):
    response = client.post("/chat/stream", json={"message": "hi", "thread_id": "s1"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    body = response.text
    assert "event: token" in body
    assert "event: done" in body
    assert '"text": "你好"' in body
    # 事件必须用空行分隔，否则前端 EventSource 解析不了
    assert "\n\n" in body


def test_stream_emits_step_event_for_tool_calls(client):
    """工具执行阶段也要推事件，否则用户在前几秒什么都看不到。"""

    body = client.post("/chat/stream", json={"message": "hi", "thread_id": "s3"}).text

    assert "event: step" in body
    assert '"tool": "list_project_structure"' in body


def test_stream_done_reports_first_token_latency(client):
    body = client.post("/chat/stream", json={"message": "hi", "thread_id": "s4"}).text

    done_block = body.split("event: done")[1]
    assert '"first_token_ms"' in done_block
    assert '"first_token_ms": null' not in done_block


def test_stream_emits_step_event_for_tool_calls(client):
    """工具执行阶段也要推事件，否则用户在前几秒什么都看不到。"""

    body = client.post("/chat/stream", json={"message": "hi", "thread_id": "s3"}).text

    assert "event: step" in body
    assert '"tool": "list_project_structure"' in body


def test_stream_done_reports_first_token_latency(client):
    body = client.post("/chat/stream", json={"message": "hi", "thread_id": "s4"}).text

    done_block = body.split("event: done")[1]
    assert '"first_token_ms"' in done_block
    assert '"first_token_ms": null' not in done_block


def test_stream_done_event_carries_answer(client):
    body = client.post("/chat/stream", json={"message": "hi", "thread_id": "s2"}).text

    done_block = body.split("event: done")[1]
    assert '"answer": "你好，世界"' in done_block
    assert '"thread_id": "s2"' in done_block


def test_stream_error_event_on_failure(tmp_path):
    app = create_app(service=BrokenService(), store=MessageStore(tmp_path / "y.db"))
    with TestClient(app, raise_server_exceptions=False) as broken:
        body = broken.post("/chat/stream", json={"message": "hi", "thread_id": "e1"}).text

    assert "event: error" in body
    assert "流式输出失败" in body


# ==========================================
# 4. 会话管理
# ==========================================

def test_list_and_read_session(client):
    client.store.append("t1", "human", "第一句")
    client.store.append("t1", "ai", "第一答")

    listing = client.get("/sessions").json()["sessions"]
    assert listing[0]["thread_id"] == "t1"

    detail = client.get("/sessions/t1").json()
    assert [m["role"] for m in detail["messages"]] == ["human", "ai"]


def test_read_missing_session_returns_404(client):
    assert client.get("/sessions/none").status_code == 404


def test_delete_session_returns_404_when_missing(client):
    assert client.delete("/sessions/none").status_code == 404


def test_delete_session_then_read_is_404(client):
    client.store.append("t1", "human", "hi")

    assert client.delete("/sessions/t1").status_code == 200
    assert client.get("/sessions/t1").status_code == 404


# ==========================================
# 9. 演示页面与代码根目录
# ==========================================

def test_root_serves_chat_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "DevMate" in response.text


def test_health_reports_code_root(client):
    body = client.get("/health").json()

    assert Path(body["code_root"]).is_dir()


# ==========================================
# 9. 演示页面与代码根目录
# ==========================================

def test_root_serves_chat_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "DevMate" in response.text


def test_health_reports_code_root(client):
    body = client.get("/health").json()

    assert Path(body["code_root"]).is_dir()


# ==========================================
# 10. 知识库上传 / 列表 / 删除
# ==========================================

def upload(client, name, content, mime="text/markdown"):
    return client.post("/documents", files={"file": (name, content, mime)})


def test_upload_document_adds_chunks(client):
    response = upload(client, "guide.md", b"# Guide\n\nbody text")

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "upload://guide.md"
    assert body["chunks"] >= 1
    assert body["total_chunks"] == body["chunks"]


def test_uploaded_document_is_listed(client):
    upload(client, "guide.md", b"# Guide\n\nbody text")

    body = client.get("/documents").json()

    assert body["total_documents"] == 1
    assert body["documents"][0]["title"] == "guide.md"
    assert body["documents"][0]["origin"] == "upload"


def test_upload_same_name_replaces(client):
    first = upload(client, "g.md", b"# one\n\nbody").json()
    second = upload(client, "g.md", b"# two\n\nbody").json()

    assert second["replaced"] == first["chunks"]
    assert client.get("/documents").json()["total_documents"] == 1


def test_upload_rejects_unsupported_suffix(client):
    response = upload(client, "manual.pdf", b"%PDF-1.4", "application/pdf")

    assert response.status_code == 415
    assert ".md" in response.json()["detail"]


def test_upload_rejects_empty_file(client):
    assert upload(client, "empty.md", b"").status_code == 400


def test_upload_rejects_non_utf8(client):
    response = upload(client, "gbk.md", "中文".encode("gbk"))

    assert response.status_code == 400
    assert "UTF-8" in response.json()["detail"]


def test_upload_rejects_oversized_file(client):
    big = b"a" * (ingest.MAX_UPLOAD_BYTES + 1)

    assert upload(client, "big.md", big).status_code == 413


def test_delete_document_removes_it(client):
    upload(client, "g.md", b"# one\n\nbody")

    response = client.delete("/documents", params={"source": "upload://g.md"})

    assert response.status_code == 200
    assert client.get("/documents").json()["total_documents"] == 0


def test_delete_missing_document_returns_404(client):
    response = client.delete("/documents", params={"source": "upload://nope.md"})

    assert response.status_code == 404


def test_health_counts_injected_vector_store(client):
    upload(client, "g.md", b"# one\n\nbody")

    assert client.get("/health").json()["knowledge_base"]["chunks"] == 1


# ==========================================
# 10. 知识库上传 / 列表 / 删除
# ==========================================

def upload(client, name, content, mime="text/markdown"):
    return client.post("/documents", files={"file": (name, content, mime)})


def test_upload_document_adds_chunks(client):
    response = upload(client, "guide.md", b"# Guide\n\nbody text")

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "upload://guide.md"
    assert body["chunks"] >= 1
    assert body["total_chunks"] == body["chunks"]


def test_uploaded_document_is_listed(client):
    upload(client, "guide.md", b"# Guide\n\nbody text")

    body = client.get("/documents").json()

    assert body["total_documents"] == 1
    assert body["documents"][0]["title"] == "guide.md"
    assert body["documents"][0]["origin"] == "upload"


def test_upload_same_name_replaces(client):
    first = upload(client, "g.md", b"# one\n\nbody").json()
    second = upload(client, "g.md", b"# two\n\nbody").json()

    assert second["replaced"] == first["chunks"]
    assert client.get("/documents").json()["total_documents"] == 1


def test_upload_rejects_unsupported_suffix(client):
    response = upload(client, "manual.pdf", b"%PDF-1.4", "application/pdf")

    assert response.status_code == 415
    assert ".md" in response.json()["detail"]


def test_upload_rejects_empty_file(client):
    assert upload(client, "empty.md", b"").status_code == 400


def test_upload_rejects_non_utf8(client):
    response = upload(client, "gbk.md", "中文".encode("gbk"))

    assert response.status_code == 400
    assert "UTF-8" in response.json()["detail"]


def test_upload_rejects_oversized_file(client):
    big = b"a" * (ingest.MAX_UPLOAD_BYTES + 1)

    assert upload(client, "big.md", big).status_code == 413


def test_delete_document_removes_it(client):
    upload(client, "g.md", b"# one\n\nbody")

    response = client.delete("/documents", params={"source": "upload://g.md"})

    assert response.status_code == 200
    assert client.get("/documents").json()["total_documents"] == 0


def test_delete_missing_document_returns_404(client):
    response = client.delete("/documents", params={"source": "upload://nope.md"})

    assert response.status_code == 404


def test_health_counts_injected_vector_store(client):
    upload(client, "g.md", b"# one\n\nbody")

    assert client.get("/health").json()["knowledge_base"]["chunks"] == 1
