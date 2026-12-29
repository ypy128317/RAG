"""本地文件存储的 HTTP 读取服务（替代 MinIO 的 9000 端口访问）。

导入流程会把图片写入 ./local_storage/<bucket>/upload-images/kb/<kb_id>/<文档名>/<图片文件>，
回答里返回形如 http://127.0.0.1:9000/<bucket>/upload-images/kb/<kb_id>/... 的链接，
由对话页在渲染图片/链接时自动追加当前登录 token。

鉴权（多租户）：
1. 必须携带有效登录 token（Authorization: Bearer 或 ?token=），否则 401；
2. bucket 必须在白名单内（只开放 knowledge-base-files）；
3. 对象路径解码后按段校验：不允许空段、"."、".."、含 ":"、控制字符、尾随空格/点，
   也不允许反斜杠（统一转 "/" 后再校验）；
4. 规范化后的路径必须严格形如 upload-images/kb/<kb_id>/<文档>/<文件>，据此取 kb_id；
5. 当前用户必须是该 kb_id 的知识库成员（require_kb_access），否则 403；
6. 解析后的真实路径必须位于 LOCAL_STORAGE_DIR/<bucket>/upload-images/kb/<kb_id>/ 目录内，
   防止符号链接或其它路径技巧逃出本知识库目录。

启动方式：由 start_all.py 作为第三个服务一起拉起，无需单独运行。
"""

import mimetypes
import os
import re
from pathlib import Path
from typing import List

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.core.tenant import get_current_user, require_kb_access

LOCAL_STORAGE_DIR = Path(os.getenv("LOCAL_STORAGE_DIR", "./local_storage")).resolve()
LOCAL_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# 只允许读取知识库图片所在的桶（原始 PDF 不通过 9000 直接暴露）
ALLOWED_BUCKETS = frozenset({"knowledge-base-files"})
# 图片对象路径：upload-images/kb/<kb_id>/<文档目录>/<文件名>
_KB_ID_RE = re.compile(r"^kb_[0-9a-fA-F]{4,32}$")

app = FastAPI(
    title="本地文件存储服务",
    description="替代 MinIO 的 HTTP 读取端口（只读、按知识库鉴权），提供 http://127.0.0.1:9000/<bucket>/upload-images/kb/<kb_id>/...?token=...",
)


def _forbidden(detail: str = "forbidden") -> HTTPException:
    return HTTPException(status_code=403, detail=detail)


def _safe_segments(object_path: str) -> List[str]:
    """把对象路径按 "/" 分段并逐段校验，任何可疑段直接 403。"""
    raw = (object_path or "").replace("\\", "/")
    if not raw or raw.startswith("/"):
        raise _forbidden("非法的对象路径")
    parts = raw.split("/")
    for seg in parts:
        if not seg:
            raise _forbidden("非法的对象路径")
        # Windows 会忽略文件名末尾的空格/点（".. " 等价于 ".."），先拒绝这类段
        if seg != seg.rstrip(" ."):
            raise _forbidden("非法的对象路径")
        if seg in (".", ".."):
            raise _forbidden("非法的对象路径")
        if ":" in seg or any(ord(ch) < 32 for ch in seg):
            raise _forbidden("非法的对象路径")
    return parts


def parse_object_path(object_path: str) -> str:
    """校验对象路径格式并返回归属的 kb_id；不合法直接 403。

    合法格式严格为：upload-images/kb/<kb_id>/<文档目录>/<文件名>
    """
    parts = _safe_segments(object_path)
    if len(parts) < 5 or parts[0] != "upload-images" or parts[1] != "kb" or not _KB_ID_RE.match(parts[2]):
        raise _forbidden("该文件未归属到任何知识库，拒绝访问")
    return parts[2]


@app.get("/health")
def health():
    return {"ok": True, "root": str(LOCAL_STORAGE_DIR)}


@app.get("/{bucket}/{object_path:path}")
def get_object(bucket: str, object_path: str, user: dict = Depends(get_current_user)):
    # 1. 登录鉴权：Depends(get_current_user) 支持 Authorization 头与 ?token=，未登录/过期直接 401
    # 2. bucket 白名单：只开放知识库图片桶
    if bucket not in ALLOWED_BUCKETS:
        raise _forbidden("不允许访问的存储桶")

    # 3. 路径格式校验 + 提取 kb_id（解码后的路径，逐段拒绝 . / .. / 反斜杠等）
    kb_id = parse_object_path(object_path)

    # 4. 归属鉴权：当前用户必须是该知识库成员（跨租户/非成员 403）
    require_kb_access(user, kb_id)

    # 5. 防路径穿越：解析后的真实路径必须严格位于本知识库的图片目录内
    bucket_dir = (LOCAL_STORAGE_DIR / bucket).resolve()
    kb_dir = (bucket_dir / "upload-images" / "kb" / kb_id).resolve()
    target = (bucket_dir / object_path.replace("\\", "/")).resolve()
    try:
        target.relative_to(kb_dir)
    except ValueError:
        raise _forbidden("非法的对象路径")

    if not target.is_file():
        raise HTTPException(status_code=404, detail="object not found")

    media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return FileResponse(target, media_type=media_type)
