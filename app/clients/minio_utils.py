# 本地文件存储垫片：兼容 MinIO SDK 常用接口，无需 Docker / 外部服务器
import io
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from app.conf.minio_config import minio_config
from app.core.logger import logger

LOCAL_STORAGE_DIR = Path(os.getenv("LOCAL_STORAGE_DIR", "./local_storage")).resolve()


class LocalMinioClient:
    """用本地目录模拟 MinIO 客户端，接口与项目调用点保持一致"""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _bucket_dir(self, bucket_name: str) -> Path:
        name = str(bucket_name or "").replace("\\", "/").strip("/")
        if not name or "/" in name or name in (".", ".."):
            raise ValueError(f"非法的 bucket 名称：{bucket_name!r}")
        root = self.root.resolve()
        target = (self.root / name).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise ValueError(f"非法的 bucket 名称：{bucket_name!r}")
        return self.root / name

    def _object_path(self, bucket_name: str, object_name: str) -> Path:
        # 统一分隔符并防止路径穿越：对象解析后必须仍在 bucket 目录内
        safe_name = str(object_name).replace("\\", "/").lstrip("/")
        base = self._bucket_dir(bucket_name)
        target = (base / safe_name).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError:
            raise ValueError(f"对象路径越出 bucket 目录：{object_name!r}")
        return base / safe_name

    def bucket_exists(self, bucket_name: str) -> bool:
        return self._bucket_dir(bucket_name).is_dir()

    def make_bucket(self, bucket_name: str):
        self._bucket_dir(bucket_name).mkdir(parents=True, exist_ok=True)

    def set_bucket_policy(self, bucket_name: str, policy: str):
        self.make_bucket(bucket_name)
        (self._bucket_dir(bucket_name) / ".bucket_policy.json").write_text(policy, encoding="utf-8")

    def fput_object(self, bucket_name: str, object_name: str, file_path: str, content_type: str = None):
        dest = self._object_path(bucket_name, object_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file_path, dest)
        return ("local-etag", None)

    def put_object(self, bucket_name: str, object_name: str, data, length=None, content_type: str = None):
        dest = self._object_path(bucket_name, object_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(data, "read"):
            dest.write_bytes(data.read())
        else:
            dest.write_bytes(data)
        return ("local-etag", None)

    def get_object(self, bucket_name: str, object_name: str):
        return io.BytesIO(self._object_path(bucket_name, object_name).read_bytes())

    def fget_object(self, bucket_name: str, object_name: str, file_path: str):
        shutil.copyfile(self._object_path(bucket_name, object_name), file_path)

    def list_objects(self, bucket_name: str, prefix: str = None, recursive: bool = False):
        base = self._bucket_dir(bucket_name)
        if not base.is_dir():
            return iter([])
        prefix = (prefix or "").replace("\\", "/").lstrip("/")
        start = self._object_path(bucket_name, prefix) if prefix else base
        if start.is_file():
            return iter([SimpleNamespace(object_name=prefix, size=start.stat().st_size)])
        if not start.is_dir():
            return iter([])
        pattern = "**/*" if recursive else "*"
        results = []
        for p in start.glob(pattern):
            if p.is_file() and p.name != ".bucket_policy.json":
                results.append(SimpleNamespace(object_name=p.relative_to(base).as_posix(), size=p.stat().st_size))
        return iter(results)

    def remove_objects(self, bucket_name: str, delete_list):
        errors = []
        for obj in delete_list:
            name = getattr(obj, "object_name", obj)
            p = self._object_path(bucket_name, name)
            if p.is_file():
                p.unlink()
        return iter(errors)

    def presigned_get_object(self, bucket_name: str, object_name: str, expires=None):
        return f"http://{minio_config.endpoint}/{bucket_name}/{object_name}"


minio_client = LocalMinioClient(LOCAL_STORAGE_DIR)
minio_client.make_bucket(minio_config.bucket_name)
logger.info(f"本地文件存储已就绪：{LOCAL_STORAGE_DIR / minio_config.bucket_name}（替代 MinIO）")


def get_minio_client():
    """获取全局本地存储客户端实例"""
    return minio_client
