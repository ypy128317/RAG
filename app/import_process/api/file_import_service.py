import os
import shutil
import threading
import uuid
from typing import List, Dict, Any
from datetime import datetime
import uvicorn
# 第三方库
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Depends, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
# 项目内部工具/配置/客户端
from app.core.tenant import (
    auth_router,
    get_current_user,
    require_kb_write,
    bind_task_owner,
    check_task_owner,
    reserve_documents,
    update_document_status,
)
from app.clients.minio_utils import get_minio_client
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    get_done_task_list,
    get_running_task_list,
    update_task_status,
    get_task_status,
)
from app.import_process.agent.state import get_default_state
from app.import_process.agent.main_graph import kb_import_app  # LangGraph全流程编译实例
from app.core.logger import logger  # 项目统一日志工具

# 初始化FastAPI应用实例
# 标题和描述会在Swagger文档(http://ip:port/docs)中展示
app = FastAPI(
    title="File Import Service",
    description="Web service for uploading files to Knowledge Base (PDF/MD → 解析 → 切分 → 向量化 → Milvus/KG入库)"
)

# 跨域中间件配置：前端页面与接口同源（8010），仅放行本机页面来源，不再使用 "*" + credentials 的宽松组合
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

# 挂载多租户与认证接口：/api/auth/register、/api/auth/login、/api/auth/me、/api/kb...
app.include_router(auth_router)


# --------------------------
# 静态页面路由：返回文件导入前端页面import.html
# 访问地址：http://localhost:8000/import.html
# --------------------------
@app.get("/import.html", response_class=FileResponse)
async def get_import_page():
    """返回文件导入前端页面：import.html"""
    # 拼接HTML文件绝对路径，基于项目根目录定位
    html_abs_path = PROJECT_ROOT / "app/import_process/page/import.html"
    # 日志记录页面访问的文件路径，方便排查文件不存在问题
    logger.info(f"前端页面访问，文件绝对路径：{html_abs_path}")

    # 校验文件是否存在，不存在则抛出404异常
    if not os.path.exists(html_abs_path):
        logger.error(f"前端页面文件不存在，路径：{html_abs_path}")
        raise HTTPException(status_code=404, detail="import.html page not found")

    # 以FileResponse返回HTML文件，浏览器自动渲染
    return FileResponse(
        path=html_abs_path,
        media_type="text/html"  # 显式指定媒体类型为HTML，确保浏览器正确解析
    )


# --------------------------
# 后台任务：LangGraph全流程执行
# 独立于主请求线程，由BackgroundTasks触发，避免阻塞接口响应
# --------------------------
# 导入任务串行锁：Milvus Lite 为单进程嵌入式服务，BGE-M3 也常驻内存，多个导入并行会抢占内存并压垮
# 嵌入式检索引擎（表现为 Milvus RPC closed channel，后续入库全部失败），因此同一时刻只允许跑一个导入任务
_IMPORT_LOCK = threading.Lock()


def run_graph_task(task_id: str, local_dir: str, local_file_path: str, kb_id: str = ""):
    """
    LangGraph全流程执行后台任务
    核心流程：初始化状态 → 流式执行图节点 → 实时更新任务状态 → 异常捕获
    任务状态更新：pending → processing → completed/failed
    节点进度更新：每完成一个节点，将节点名加入done_list，供前端轮询查看

    :param task_id: 全局唯一任务ID，关联单个文件的全流程处理
    :param local_dir: 该任务的本地文件存储目录（含临时文件/解析结果）
    :param local_file_path: 上传文件的本地绝对路径
    """
    try:
        # 1. 更新任务全局状态为：处理中（同步文档登记状态，供配额/台账查询）
        update_task_status(task_id, "processing")
        update_document_status(task_id, "processing")
        logger.info(f"[{task_id}] 开始执行LangGraph全流程，本地文件路径：{local_file_path}")

        # 2. 初始化LangGraph状态：加载默认状态 + 注入当前任务的核心参数
        init_state = get_default_state()
        init_state["task_id"] = task_id  # 任务ID关联
        init_state["kb_id"] = kb_id  # 知识库归属（服务端鉴权后传入，贯穿写库与清理）
        init_state["local_dir"] = local_dir  # 任务本地目录
        init_state["local_file_path"] = local_file_path  # 上传文件本地路径

        # 3. 流式执行LangGraph全流程（stream模式：实时获取每个节点的执行结果）
        #    串行执行：拿不到锁说明已有导入在跑，这里阻塞等待，避免并发压垮嵌入式 Milvus
        item_name = ""
        if not _IMPORT_LOCK.acquire(blocking=False):
            logger.info(f"[{task_id}] 已有导入任务正在执行，本任务排队等待前一个任务完成...")
            _IMPORT_LOCK.acquire()
        try:
            for event in kb_import_app.stream(init_state):
                for node_name, node_result in event.items():
                    # 记录每个节点完成的日志，包含任务ID和节点名，方便追踪执行顺序
                    logger.info(f"[{task_id}] LangGraph节点执行完成：{node_name}")
                    # 将完成的节点名加入【已完成列表】，前端轮询/status/{task_id}可实时获取
                    add_done_task(task_id, node_name)
                    # 主体识别节点产出的 item_name 回写台账，删除文档时按它精确清理 Milvus
                    if isinstance(node_result, dict):
                        cand = str(node_result.get("item_name") or "").strip()
                        if cand:
                            item_name = cand
        finally:
            _IMPORT_LOCK.release()

        # 4. 全流程执行完成，更新任务全局状态为：已完成
        update_task_status(task_id, "completed")
        update_document_status(task_id, "completed", item_name or None)
        logger.info(f"[{task_id}] LangGraph全流程执行完毕，任务完成")

    except Exception as e:
        # 5. 捕获全流程异常，更新任务全局状态为：失败，并记录错误日志（含堆栈）
        update_task_status(task_id, "failed")
        update_document_status(task_id, "failed")
        logger.error(f"[{task_id}] LangGraph全流程执行失败，异常信息：{str(e)}", exc_info=True)


# --------------------------
# 上传文件名清洗：见 app/utils/upload_safety.py（basename + 扩展名白名单）
# --------------------------
from app.utils.upload_safety import sanitize_upload_filename as _sanitize_upload_filename


# --------------------------
# 核心接口：文件上传接口
# 支持多文件上传，核心流程：接收文件 → 本地保存 → MinIO上传 → 启动后台任务
# 访问地址：http://localhost:8000/upload （POST请求，form-data格式传参）
# --------------------------
@app.post("/upload", summary="文件上传接口", description="支持多文件批量上传，自动触发知识库导入全流程")
async def upload_files(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    user: Dict[str, Any] = Depends(get_current_user),
    x_kb_id: str = Header(default=None, alias="X-KB-Id"),
):
    """
    文件上传核心接口
    1. 接收前端上传的多文件（PDF/MD为主）
    2. 按「日期/任务ID」分层保存到本地输出目录，避免文件冲突
    3. 将文件上传至MinIO对象存储，做持久化保存
    4. 为每个文件生成唯一TaskID，启动独立的LangGraph后台处理任务
    5. 实时更新任务状态，供前端轮询监控进度

    :param background_tasks: FastAPI后台任务对象，用于异步执行LangGraph流程
    :param files: 前端上传的文件列表（form-data格式）
    :return: 包含上传结果和所有任务ID的JSON响应
    """
    # 0. 多租户鉴权：校验 token、知识库归属与写权限（跨租户/非成员/只读成员直接 403，不进入处理流程）
    access = require_kb_write(user, x_kb_id)
    kb_id = access["kb_id"]
    logger.info(f"上传请求通过鉴权：user={user['username']}, kb_id={kb_id}, role={access['role']}, files={len(files)}")

    # 0.1 清洗文件名（basename + 扩展名白名单）并记录本次上传文件大小
    raw_names = [f.filename or "" for f in files]
    safe_names = [_sanitize_upload_filename(n) for n in raw_names]
    file_sizes: List[int] = []
    for f in files:
        try:
            f.file.seek(0, os.SEEK_END)
            size = int(f.file.tell())
            f.file.seek(0)
        except Exception:
            size = 0
        file_sizes.append(max(size, 0))

    # 0.2 配额校验 + 文档登记（同一个锁/事务内完成，避免“先检查后登记”被并发绕过）
    #     超限 429 时一个文件都不落盘、不登记
    task_ids = [str(uuid.uuid4()) for _ in files]
    reserve_documents(kb_id, user["tenant_id"], safe_names, file_sizes, task_ids, user["id"])

    # 1. 构建本地存储根目录：项目根目录/output/YYYYMMDD（按日期分层，方便管理）
    date_based_root_dir = os.path.join(PROJECT_ROOT / "output", datetime.now().strftime("%Y%m%d"))

    # 2. 遍历处理每个上传的文件（多文件批量处理，各自独立生成TaskID）
    for idx, file in enumerate(files):
        task_id = task_ids[idx]
        safe_name = safe_names[idx]
        file_size = file_sizes[idx] if idx < len(file_sizes) else 0
        logger.info(f"[{task_id}] 开始处理上传文件，文件名：{safe_name}，文件类型：{file.content_type}，大小：{file_size}B")

        # 3. 标记「文件上传」阶段为「运行中」，前端轮询可查
        add_running_task(task_id, "upload_file")

        # 4. 构建该任务的本地独立目录：output/YYYYMMDD/TaskID，避免多文件重名冲突
        task_local_dir = os.path.join(date_based_root_dir, task_id)
        os.makedirs(task_local_dir, exist_ok=True)  # 目录不存在则创建，存在则不做处理
        # 构建上传文件的本地保存绝对路径（safe_name 已清洗为单层 basename，不会写出任务目录）
        local_file_abs_path = os.path.join(task_local_dir, safe_name)

        # 5. 将上传的文件保存到本地临时目录（后续MinIO上传/文件解析均基于此文件）
        with open(local_file_abs_path, "wb") as file_buffer:
            shutil.copyfileobj(file.file, file_buffer)
        logger.info(f"[{task_id}] 文件已保存至本地，路径：{local_file_abs_path}")

        # 6. 将本地文件上传至MinIO对象存储，做持久化保存
        # 从环境变量获取MinIO的PDF存储目录配置
        minio_pdf_base_dir = os.getenv("MINIO_PDF_DIR", "pdf_files")  # 缺省值：pdf_files
        # 构建MinIO中的文件对象名：pdf_files/kb/<kb_id>/YYYYMMDD/<task_id>/<文件名>
        # 按知识库 + 任务隔离，不同租户/库/上传同名文件不会互相覆盖
        minio_object_name = (
            f"{minio_pdf_base_dir}/kb/{kb_id}/{datetime.now().strftime('%Y%m%d')}/{task_id}/{safe_name}"
        )
        try:
            # 获取MinIO客户端实例
            minio_client = get_minio_client()
            if minio_client is None:
                # MinIO客户端获取失败，抛出500服务异常
                raise HTTPException(status_code=500,
                                    detail="MinIO service connection failed, please check MinIO config")
            # 从环境变量获取MinIO的桶名配置
            minio_bucket_name = os.getenv("MINIO_BUCKET_NAME", "kb-import-bucket")  # 缺省值：kb-import-bucket

            # 本地文件上传至MinIO（同名文件会自动覆盖，保证文件最新）
            minio_client.fput_object(
                bucket_name=minio_bucket_name,
                object_name=minio_object_name,
                file_path=local_file_abs_path,
                content_type=file.content_type  # 传递文件原始MIME类型
            )
            logger.info(f"[{task_id}] 文件已成功上传至MinIO，桶名：{minio_bucket_name}，对象名：{minio_object_name}")
        except Exception as e:
            # MinIO上传失败，记录警告日志（不中断后续流程，本地文件仍可继续处理）
            logger.warning(f"[{task_id}] 文件上传MinIO失败，将继续执行本地处理流程，异常信息：{str(e)}", exc_info=True)

        # 7. 标记「文件上传」阶段为「已完成」，前端轮询可查
        add_done_task(task_id, "upload_file")

        # 8. 将LangGraph全流程处理加入FastAPI后台任务（异步执行，不阻塞当前接口响应）
        #    任务归属登记：后续 /status 轮询校验 task_id 是否属于当前用户；文档已在 0.2 预先登记
        bind_task_owner(task_id, user["id"], kb_id)
        background_tasks.add_task(run_graph_task, task_id, task_local_dir, local_file_abs_path, kb_id)
        logger.info(f"[{task_id}] 已将LangGraph全流程加入后台任务，任务已启动")

    # 9. 所有文件处理完毕，返回上传成功信息和所有TaskID（前端基于TaskID轮询进度）
    logger.info(f"多文件上传处理完毕，共处理{len(files)}个文件，生成TaskID列表：{task_ids}")
    return {
        "code": 200,
        "message": f"Files uploaded successfully, total: {len(files)}",
        "task_ids": task_ids
    }


# --------------------------
# 核心接口：任务状态查询接口
# 前端轮询此接口获取单个任务的处理进度和状态
# 访问地址：http://localhost:8000/status/{task_id} （GET请求）
# --------------------------
@app.get("/status/{task_id}", summary="任务状态查询", description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(
    task_id: str,
    user: Dict[str, Any] = Depends(get_current_user),
    tok: str = Query(default=None, alias="token"),
):
    """
    任务状态查询接口
    前端轮询此接口（如每秒1次），获取任务的实时处理进度
    返回数据均来自内存中的任务管理字典（task_utils.py），高性能无IO
    多租户：仅任务发起人可查询，防止用别人的 task_id 偷看导入进度
    """
    if not check_task_owner(task_id, user["id"]):
        raise HTTPException(status_code=403, detail="无权查看该任务（任务不属于当前用户或已过期）")

    # 构造任务状态返回体
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),  # 任务全局状态：pending/processing/completed/failed
        "done_list": get_done_task_list(task_id),  # 已完成的节点/阶段列表
        "running_list": get_running_task_list(task_id)  # 正在运行的节点/阶段列表
    }
    # 记录状态查询日志，方便追踪前端轮询情况
    logger.info(
        f"[{task_id}] 任务状态查询，当前状态：{task_status_info['status']}，已完成节点：{task_status_info['done_list']}")
    return task_status_info


# --------------------------
# 服务启动入口
# 直接运行此脚本即可启动FastAPI服务，无需额外执行uvicorn命令
# --------------------------
if __name__ == "__main__":
    """服务启动入口：本地开发环境直接运行"""
    logger.info("File Import Service 服务启动中...")
    # 启动uvicorn服务，绑定本地IP和8000端口，关闭自动重载（生产环境建议用workers多进程）
    uvicorn.run(
        app=app,
        host="127.0.0.1",  # 仅本地访问，生产环境改为0.0.0.0（允许所有IP访问）
        port=8010  # 服务端口（8000 被其他项目占用，改用 8010）
    )