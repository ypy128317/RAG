"""上传文件名清洗：只接受单层文件名（basename），防路径穿越；扩展名白名单 pdf / md。"""
import os

from fastapi import HTTPException

ALLOWED_UPLOAD_EXT = {".pdf", ".md"}
_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


def sanitize_upload_filename(raw_name: str) -> str:
    """把客户端传来的文件名清洗成安全的单层文件名。

    - 统一反斜杠后只取最后一段，任何 `..\\..\\x` / `C:\\x` 都被削成 basename；
    - 去掉控制字符与 Windows 非法字符 <>:"|?*，去掉尾随空格/点；
    - 扩展名不在 {.pdf, .md} 白名单内直接 400（不落盘、不入库）。
    """
    raw = (raw_name or "").replace("\\", "/")
    name = raw.split("/")[-1]
    name = "".join(ch for ch in name if ord(ch) >= 32 and ch not in '<>:"|?*')
    name = name.strip().rstrip(" .")
    if not name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="非法的文件名")
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    if ext not in ALLOWED_UPLOAD_EXT:
        raise HTTPException(status_code=400, detail="仅支持上传 PDF 或 MD 文件（.pdf / .md）")
    stem = stem.strip().rstrip(" .")[:100] or "upload"
    if stem.upper() in _WIN_RESERVED:
        stem = "_" + stem
    return f"{stem}{ext}"
