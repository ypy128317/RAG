from pathlib import Path
import os
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, Depends, Header, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from app.utils.task_utils import *
from app.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app.clients.mongo_history_utils import *
from app.query_process.agent.main_graph import query_app
from app.core.tenant import (
    auth_router,
    get_current_user,
    require_kb_access,
    ensure_session_owner,
    check_session_owner,
)

# 后续导入启动图对象
#from app.query_process.main_graph import query_app


# 定义fastapi对象
app = FastAPI(title="query service",description="掌柜智库查询服务！")
# 跨域：仅放行本机页面来源（对话页与接口同源 8001，无需通配 "*"）
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://127.0.0.1:8010,http://localhost:8010,http://127.0.0.1:8001,http://localhost:8001",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载多租户与认证接口（与导入服务共用同一份 SQLite 用户/知识库数据）
app.include_router(auth_router)

# 公网部署兼容：8010 导入服务未放行安全组时，可从 8001 同源访问导入页及上传/状态接口
from app.import_process.api.file_import_service import upload_files, get_task_progress
app.add_api_route("/upload", upload_files, methods=["POST"])
app.add_api_route("/status/{task_id}", get_task_progress, methods=["GET"])


@app.get("/import.html", response_class=FileResponse)
async def get_import_page_compat():
    """导入页兼容入口：与 chat.html 同源，登录状态在两个页面间共享"""
    html_path = Path(__file__).absolute().parents[2] / "import_process" / "page" / "import.html"
    return FileResponse(html_path)


# 返回chat.html页面
@app.get("/chat.html")  # 对外访问地址
async def chat():
    # 从 api -> query_process
    current_dir_parent_path = Path(__file__).absolute().parent.parent
    # 定义chat.html位置
    chat_html_path = current_dir_parent_path / "page" / "chat.html"
    # 如果不存在，抛出404异常
    if not chat_html_path.exists():
        raise HTTPException(status_code=404, detail=f"没有查询到页面，地址为：{chat_html_path}！")
    return FileResponse(chat_html_path)

# 定义接口接收的数据结构
class QueryRequest(BaseModel):
    """查询请求数据结构"""
    query: str = Field(..., description="查询内容")  # ...必须填写
    session_id: str = Field(None, description="会话ID")
    is_stream: bool = Field(False, description="是否流式返回")



# 证明服务器启动即可
@app.get("/health")
async def health():
    """
    检查服务是否正常
    """
    return {"ok": True}


# 定义查询接口
def run_query_graph(session_id: str, user_query: str, is_stream: bool = True, kb_id: str = "", user_id: int = None):
    print(f"开始流程图处理...{session_id} {user_query} {is_stream} kb_id={kb_id} user_id={user_id}")

    default_state = {
        "original_query": user_query,
        "session_id": session_id,
        "is_stream": is_stream,
        "kb_id": kb_id,      # 多租户：检索过滤与历史读写的强制条件
        "user_id": user_id,  # 会话归属用户
    }
    try:
        # 后期运行
        query_app.invoke(default_state)
        # 整体任务就更新完了！ 接下来就是数据的更新了！
        update_task_status(session_id, TASK_STATUS_COMPLETED, is_stream)
    except Exception as e:
        print(f"流程执行异常: {e}")
        update_task_status(session_id, TASK_STATUS_FAILED, is_stream)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})



@app.post("/query")
async def query(
    background_tasks: BackgroundTasks,
    request: QueryRequest,
    user: dict = Depends(get_current_user),
    x_kb_id: str = Header(default=None, alias="X-KB-Id"),
):
    """
    1 鉴权（token + 知识库归属）与解析参数
    2 更新任务状态
    3 调用处理流程图
    4 返回结果
    """
    # 多租户鉴权：跨租户/非成员直接 403，不进入检索流程
    access = require_kb_access(user, x_kb_id)
    kb_id = access["kb_id"]

    user_query = request.query
    session_id = request.session_id if request.session_id else str(uuid.uuid4())
    # 会话归属：同一 session_id 不允许被其他用户或其他知识库复用（防止读取/污染他人会话）
    if not ensure_session_owner(session_id, user["id"], kb_id):
        raise HTTPException(status_code=403, detail="该会话不属于当前用户或当前知识库")

    # 处理是不是流式返回结果
    is_stream = request.is_stream
    if is_stream:
        # 创建一个字典 存储对一个session_id : queue 结果队列
        create_sse_queue(session_id)
    # 更新任务状态
    # 当前会话id作为key! 整体装填处于运行中！
    update_task_status(session_id, TASK_STATUS_PROCESSING,is_stream)

    print("开始处理流程... 是否流式:", is_stream, f"其他参数:{user_query}, session_id:{session_id}")

    if is_stream:
        # 如果是流式，则返回一个流式响应，过程不断地推送
        # 运行执行图对象方法
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream, kb_id, user["id"])
        # 返回结果
        print("开始处理结果....")
        return {
            "message":"结果正在处理中...",
            "session_id":session_id
        }
    else:
        # 同步运行
        run_query_graph(session_id, user_query, is_stream, kb_id, user["id"])
        answer = get_task_result(session_id,"answer","")
        image_urls = get_task_result(session_id, "image_urls", [])
        return {
            "message":"处理完成！",
            "session_id":session_id,
            "answer":answer,
            "image_urls": image_urls,
            "done_list":[]
        }



@app.get("/stream/{session_id}")
async def stream(
    session_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
    x_kb_id: str = Header(default=None, alias="X-KB-Id"),
    kb_id: str = Query(default=None, description="知识库ID（EventSource 用，浏览器无法自定义请求头）"),
):
    print("调用流式/stream...")
    """
    sse 实时返回结果（EventSource 无法自定义请求头，token 与 kb_id 走查询参数）
    """
    access = require_kb_access(user, x_kb_id or kb_id)
    if not ensure_session_owner(session_id, user["id"], access["kb_id"]):
        raise HTTPException(status_code=403, detail="该会话不属于当前用户或当前知识库")
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/history/{session_id}")
async def history(
    session_id: str,
    limit: int = 50,
    user: dict = Depends(get_current_user),
    x_kb_id: str = Header(default=None, alias="X-KB-Id"),
):
    """
    查询当前会话历史记录（仅本人、仅当前知识库）
    """
    access = require_kb_access(user, x_kb_id)
    if not check_session_owner(session_id, user["id"], access["kb_id"]):
        return {"session_id": session_id, "items": []}
    try:
        records = get_recent_messages(session_id, limit=limit, kb_id=access["kb_id"], user_id=user["id"])
        items = []
        for r in records:
            items.append({
                "_id": str(r.get("_id")) if r.get("_id") is not None else "",
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "image_urls": r.get("image_urls") or [],
                "ts": r.get("ts")
            })
        return {"session_id": session_id, "items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}")


@app.delete("/history/{session_id}")
async def clear_chat_history(
    session_id: str,
    user: dict = Depends(get_current_user),
    x_kb_id: str = Header(default=None, alias="X-KB-Id"),
):
    access = require_kb_access(user, x_kb_id)
    if not check_session_owner(session_id, user["id"], access["kb_id"]):
        raise HTTPException(status_code=403, detail="该会话不属于当前用户或当前知识库")
    count = clear_history(session_id, kb_id=access["kb_id"], user_id=user["id"])
    return {"message": "History cleared", "deleted_count": count}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
