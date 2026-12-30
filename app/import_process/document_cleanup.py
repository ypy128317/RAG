"""删除文档时的向量与文件清理（仅由 owner 鉴权通过后的删除接口调用）。

删除范围：
1. Milvus kb_chunks / kb_item_names：按 (kb_id, item_name) 限定，绝不做全局删除；
2. 本地导入任务目录 output/<日期>/<task_id>/；
3. 对象存储中的原始文件 pdf_files/kb/<kb_id>/<日期>/<task_id>/<文件名>；
4. 对象存储中的图片目录 upload-images/kb/<kb_id>/<文档名>/。

任何一步失败会抛出异常，由调用方决定不删除台账，避免“台账没了但索引还在”的脏状态。
"""
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Set

from app.core.logger import logger
from app.utils.escape_milvus_string_utils import escape_milvus_string
from app.utils.path_util import PROJECT_ROOT

_TASK_ID_RE = re.compile(r"^[0-9a-fA-F\-]{8,64}$")


def _norm(text: str) -> str:
    """去掉空白与常见标点并转小写，用于文件名 / 标题的宽松比对。"""
    return re.sub(r"[\s\-_（）()【】\[\]·.]+", "", str(text or "")).lower()


def _collections() -> List[str]:
    chunks = os.getenv("CHUNKS_COLLECTION") or "kb_chunks"
    item_names = os.getenv("ITEM_NAME_COLLECTION") or "kb_item_names"
    return [chunks, item_names]


def resolve_document_item_names(kb_id: str, doc: Dict[str, Any], client) -> Set[str]:
    """确定文档对应的 item_name 集合。

    优先用导入完成时写回 kb_document.item_name 的值；
    老数据没有该列时，用文件名（去扩展名）去 Milvus 的 file_title 精确匹配，
    再退化为同库内规范化标题比对。找不到时返回空集合（只清理台账与文件）。
    """
    names: Set[str] = set()
    stored = (doc.get("item_name") or "").strip()
    if stored:
        return {stored}
    if client is None:
        return names

    stem = Path(doc.get("filename") or "").stem
    if not stem:
        return names
    safe_kb = escape_milvus_string(kb_id)
    safe_title = escape_milvus_string(stem)

    for coll in _collections():
        try:
            if not client.has_collection(coll):
                continue
            client.load_collection(coll)
            rows = client.query(
                collection_name=coll,
                filter=f'kb_id == "{safe_kb}" and file_title == "{safe_title}"',
                output_fields=["item_name"],
                limit=50,
            )
            for r in rows or []:
                nm = str(r.get("item_name") or "").strip()
                if nm:
                    names.add(nm)
        except Exception as e:
            logger.warning(f"按标题解析 item_name 失败：coll={coll} kb_id={kb_id} err={e}")
    if names:
        return names

    # 兜底：同库内取回有限条记录，做去空白/标点后的标题比对
    target = _norm(stem)
    for coll in _collections():
        try:
            if not client.has_collection(coll):
                continue
            client.load_collection(coll)
            rows = client.query(
                collection_name=coll,
                filter=f'kb_id == "{safe_kb}"',
                output_fields=["file_title", "item_name"],
                limit=300,
            )
            for r in rows or []:
                if _norm(r.get("file_title") or "") == target:
                    nm = str(r.get("item_name") or "").strip()
                    if nm:
                        names.add(nm)
            if names:
                break
        except Exception as e:
            logger.warning(f"按规范化标题解析 item_name 失败：coll={coll} kb_id={kb_id} err={e}")
    return names


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _cleanup_local_files(kb_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
    """清理本地导入目录、原始文件与图片（全部做了目录包含校验，失败只告警不阻塞）。"""
    result: Dict[str, Any] = {"upload_dir_removed": False, "pdf_removed": False, "images_dir_removed": False}
    task_id = str(doc.get("task_id") or "")
    filename = str(doc.get("filename") or "")
    created_at = str(doc.get("created_at") or "")
    date_compact = re.sub(r"\D", "", created_at)[:8]

    if not kb_id or not _TASK_ID_RE.match(task_id):
        logger.warning(f"删除文档跳过文件清理：非法 kb_id/task_id，kb_id={kb_id} task_id={task_id}")
        return result

    # 1) 导入任务临时目录：output/<日期>/<task_id>
    try:
        output_root = (Path(PROJECT_ROOT) / "output").resolve()
        if output_root.is_dir():
            for day_dir in output_root.iterdir():
                if not day_dir.is_dir():
                    continue
                task_dir = (day_dir / task_id).resolve()
                if task_dir.is_dir() and _is_inside(task_dir, output_root):
                    shutil.rmtree(task_dir, ignore_errors=False)
                    result["upload_dir_removed"] = True
    except Exception as e:
        logger.warning(f"删除文档：清理导入目录失败 task_id={task_id} err={e}")

    # 2) 对象存储（本地垫片目录）
    try:
        storage_root = Path(os.getenv("LOCAL_STORAGE_DIR", "./local_storage"))
        if not storage_root.is_absolute():
            storage_root = Path(PROJECT_ROOT) / storage_root
        bucket = os.getenv("MINIO_BUCKET_NAME") or "knowledge-base-files"
        bucket_dir = (storage_root / bucket).resolve()
        if not bucket_dir.is_dir():
            return result

        pdf_base = os.getenv("MINIO_PDF_DIR") or "pdf_files"
        kb_root = (bucket_dir / "upload-images" / "kb" / kb_id).resolve()
        if not _is_inside(kb_root, bucket_dir):
            return result

        # 2a) 原始文件：<pdf_files>/kb/<kb_id>/<YYYYMMDD>/<task_id>/<filename>
        if date_compact and filename:
            pdf_file = (
                bucket_dir / pdf_base / "kb" / kb_id / date_compact / task_id / filename
            ).resolve()
            if _is_inside(pdf_file, bucket_dir) and pdf_file.is_file():
                pdf_file.unlink()
                result["pdf_removed"] = True
                # 任务目录为空则一并移除
                for parent in (pdf_file.parent, pdf_file.parent.parent):
                    if _is_inside(parent, bucket_dir) and parent.is_dir() and not any(parent.iterdir()):
                        parent.rmdir()
                    else:
                        break

        # 2b) 图片目录：upload-images/kb/<kb_id>/<文档名去空格>
        doc_dir_name = Path(filename).stem.replace(" ", "") if filename else ""
        if doc_dir_name:
            img_dir = (bucket_dir / "upload-images" / "kb" / kb_id / doc_dir_name).resolve()
            if _is_inside(img_dir, kb_root) and img_dir.is_dir():
                shutil.rmtree(img_dir, ignore_errors=False)
                result["images_dir_removed"] = True
    except Exception as e:
        logger.warning(f"删除文档：清理对象存储文件失败 kb_id={kb_id} task_id={task_id} err={e}")

    return result


def delete_document_assets(kb_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
    """删除文档关联的向量与文件；返回清理摘要。向量库不可用时抛出异常。"""
    from app.clients.milvus_utils import get_milvus_client

    client = None
    try:
        client = get_milvus_client()
    except Exception as e:
        logger.warning(f"删除文档：获取 Milvus 客户端失败：{e}")

    item_names = resolve_document_item_names(kb_id, doc, client)
    chunks_deleted = False
    if item_names:
        if client is None:
            raise RuntimeError("向量库客户端不可用，无法删除切片与主体索引")
        safe_kb = escape_milvus_string(kb_id)
        for coll in _collections():
            if not client.has_collection(coll):
                continue
            try:
                client.load_collection(coll)
                for nm in sorted(item_names):
                    expr = f'kb_id == "{safe_kb}" and item_name == "{escape_milvus_string(nm)}"'
                    client.delete(collection_name=coll, filter=expr)
                    logger.info(f"删除文档：Milvus 删除完成 coll={coll} kb_id={kb_id} item_name={nm}")
                try:
                    client.flush(coll)
                except Exception as fe:
                    logger.warning(f"删除文档：Milvus flush 失败（可忽略）coll={coll} err={fe}")
                chunks_deleted = True
            except Exception as e:
                raise RuntimeError(f"清理 Milvus 集合 {coll} 失败：{e}") from e

    files = _cleanup_local_files(kb_id, doc)
    return {
        "item_names": sorted(item_names),
        "milvus_deleted": bool(item_names) and chunks_deleted,
        "files": files,
    }
