"""
多租户归属隔离：租户(tenant) → 知识库(kb) → 成员(kb_member) → 用户(sys_user)

- 存储：SQLite（默认 <项目根>/data/tenant.db，零新增依赖；可用 TENANT_DB_PATH 覆盖）
- 密码：pbkdf2_hmac(sha256) 加盐哈希；登录凭证：itsdangerous 签名 token，默认 7 天过期
- 签名密钥：优先读环境变量 AUTH_SECRET；未配置时首次自动生成并保存到 data/.auth_secret
- 隔离键：kb_id（形如 kb_1a2b3c4d），贯穿 Milvus 两张集合、Mongo 历史、任务、会话与文件路径
- 角色：owner（所有者，管理成员）/ member（成员，可读写）/ viewer（只读，只能检索提问）
- 权限：require_kb_access(user, kb_id) 校验「租户一致 + kb_member 成员身份」，不通过直接 403
        require_kb_write(user, kb_id) 进一步要求非只读角色（上传/修改知识库）
- 配额：租户级 max_docs（文档数）/ max_storage_mb（存储）/ max_kbs（知识库数）；用量登记在 kb_document 表
"""
import os
import sqlite3
import secrets
import hashlib
import hmac
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from dotenv import load_dotenv

from app.utils.path_util import PROJECT_ROOT
from app.core.logger import logger

load_dotenv()

DB_PATH = os.getenv("TENANT_DB_PATH") or str(PROJECT_ROOT / "data" / "tenant.db")
TOKEN_MAX_AGE = int(os.getenv("AUTH_TOKEN_MAX_AGE", str(7 * 24 * 3600)))  # 默认 7 天

# 租户配额默认值（注册新建租户时写入 tenant 表，之后可按租户单独调整）
QUOTA_MAX_DOCS = int(os.getenv("QUOTA_MAX_DOCS_PER_TENANT", "200"))
QUOTA_MAX_STORAGE_MB = int(os.getenv("QUOTA_MAX_STORAGE_MB_PER_TENANT", "2048"))
QUOTA_MAX_KBS = int(os.getenv("QUOTA_MAX_KBS_PER_TENANT", "10"))

# 可写角色（owner / member）；viewer 只读
WRITE_ROLES = ("owner", "member")
ROLE_LABELS = {"owner": "所有者", "member": "成员", "viewer": "只读"}


def _load_or_create_secret() -> str:
    """AUTH_SECRET 优先取环境变量；未配置时首次自动生成并持久化到 data/.auth_secret。
    不再写死默认密钥：每次部署密钥独立，重启后已签发的 token 仍然有效。"""
    env_secret = (os.getenv("AUTH_SECRET") or "").strip()
    if env_secret:
        return env_secret
    secret_file = Path(DB_PATH).parent / ".auth_secret"
    try:
        if secret_file.exists():
            saved = secret_file.read_text(encoding="utf-8").strip()
            if saved:
                return saved
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        new_secret = secrets.token_urlsafe(48)
        secret_file.write_text(new_secret, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        logger.warning(f"未配置 AUTH_SECRET，已自动生成随机密钥并保存到 {secret_file}（请勿提交到版本库）")
        return new_secret
    except Exception as e:
        logger.error(f"读取/生成 AUTH_SECRET 失败，改用进程内存随机密钥（重启后需重新登录）：{e}")
        return secrets.token_urlsafe(48)


AUTH_SECRET = _load_or_create_secret()

_serializer = URLSafeTimedSerializer(AUTH_SECRET, salt="guizhang-kb-tenant-auth")
_db_lock = threading.RLock()

_PBKDF2_ITERATIONS = 120_000


# --------------------------
# SQLite 基础与迁移
# --------------------------
def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
    """幂等增量迁移：老库缺列时 ALTER TABLE 补上"""
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def init_db() -> None:
    """建表 + 增量迁移（幂等），首次调用自动创建 data/tenant.db"""
    with _db_lock:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tenant (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sys_user (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    tenant_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kb (
                    id TEXT PRIMARY KEY,
                    tenant_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kb_member (
                    kb_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    PRIMARY KEY (kb_id, user_id)
                );
                CREATE TABLE IF NOT EXISTS kb_document (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kb_id TEXT NOT NULL,
                    tenant_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    size INTEGER NOT NULL DEFAULT 0,
                    task_id TEXT NOT NULL,
                    uploaded_by INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_kb_tenant ON kb(tenant_id);
                CREATE INDEX IF NOT EXISTS idx_kb_document_kb ON kb_document(kb_id);
                CREATE INDEX IF NOT EXISTS idx_kb_document_task ON kb_document(task_id);
                CREATE INDEX IF NOT EXISTS idx_kb_document_tenant ON kb_document(tenant_id);
                """
            )
            # 老库升级：tenant 表补邀请码与配额列
            _ensure_column(conn, "tenant", "invite_code", "TEXT")
            _ensure_column(conn, "tenant", "max_docs", "INTEGER")
            _ensure_column(conn, "tenant", "max_storage_mb", "INTEGER")
            _ensure_column(conn, "tenant", "max_kbs", "INTEGER")
            # 租户管理员（创建该租户的用户），邀请码等租户级操作只对他开放
            _ensure_column(conn, "tenant", "owner_user_id", "INTEGER")
            # kb_document 记录识别出的主体名（item_name），删除文档时据此清理 Milvus 切片与主体索引
            _ensure_column(conn, "kb_document", "item_name", "TEXT")
            conn.execute(
                "UPDATE tenant SET owner_user_id = "
                "(SELECT MIN(id) FROM sys_user WHERE sys_user.tenant_id = tenant.id) "
                "WHERE owner_user_id IS NULL"
            )
            conn.execute("UPDATE tenant SET max_docs = ? WHERE max_docs IS NULL", (QUOTA_MAX_DOCS,))
            conn.execute(
                "UPDATE tenant SET max_storage_mb = ? WHERE max_storage_mb IS NULL", (QUOTA_MAX_STORAGE_MB,)
            )
            conn.execute("UPDATE tenant SET max_kbs = ? WHERE max_kbs IS NULL", (QUOTA_MAX_KBS,))
            # 老租户补邀请码（同租户内唯一即可，8 位十六进制）
            rows = conn.execute(
                "SELECT id FROM tenant WHERE invite_code IS NULL OR invite_code = ''"
            ).fetchall()
            for r in rows:
                conn.execute("UPDATE tenant SET invite_code = ? WHERE id = ?", (secrets.token_hex(4), r["id"]))
            conn.commit()
        finally:
            conn.close()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# --------------------------
# 密码与 token
# --------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _PBKDF2_ITERATIONS)
    return f"pbkdf2${_PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt, expected = stored.split("$")
        if algo != "pbkdf2":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), expected)
    except Exception:
        return False


def create_token(user_id: int) -> str:
    return _serializer.dumps({"uid": int(user_id)})


def decode_token(token: str) -> Dict[str, Any]:
    try:
        return _serializer.loads(token, max_age=TOKEN_MAX_AGE)
    except SignatureExpired:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")
    except BadSignature:
        raise HTTPException(status_code=401, detail="无效的登录凭证")


# --------------------------
# 用户 / 知识库查询
# --------------------------
def _get_user_public(user_id: int) -> Optional[Dict[str, Any]]:
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.tenant_id, t.name AS tenant_name,
                   (t.owner_user_id = u.id) AS is_tenant_admin
            FROM sys_user u JOIN tenant t ON t.id = u.tenant_id
            WHERE u.id = ?
            """,
            (user_id,),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["is_tenant_admin"] = bool(data.get("is_tenant_admin"))
        return data
    finally:
        conn.close()


def list_user_kbs(user_id: int) -> List[Dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT k.id AS kb_id, k.name, k.tenant_id, k.created_at, m.role
            FROM kb k JOIN kb_member m ON m.kb_id = k.id
            WHERE m.user_id = ?
            ORDER BY k.created_at ASC, k.id ASC
            """,
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """
    FastAPI 依赖：从 `Authorization: Bearer <token>` 或 `?token=`（EventSource / img 标签用）解析当前用户。
    校验失败统一 401。
    """
    raw = None
    if authorization and authorization.lower().startswith("bearer "):
        raw = authorization[7:].strip()
    elif token:
        raw = token.strip()
    if not raw:
        raise HTTPException(status_code=401, detail="未登录：缺少 token")
    payload = decode_token(raw)
    user = _get_user_public(int(payload.get("uid", 0)))
    if not user:
        raise HTTPException(status_code=401, detail="用户不存在或已被删除")
    return user


def resolve_token_user(raw_token: Optional[str]) -> Optional[Dict[str, Any]]:
    """非依赖场景（如 9000 文件服务）校验 token：有效返回用户，无效/过期返回 None（不抛异常）"""
    raw = (raw_token or "").strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        return None
    try:
        payload = decode_token(raw)
        return _get_user_public(int(payload.get("uid", 0)))
    except HTTPException:
        return None


def require_kb_access(user: Dict[str, Any], kb_id: Optional[str]) -> Dict[str, Any]:
    """
    校验「租户一致 + kb_member 成员身份」；跨租户或非成员一律 403。
    返回 {kb_id, kb_name, role}。
    """
    kb_id = (kb_id or "").strip()
    if not kb_id:
        raise HTTPException(status_code=400, detail="缺少知识库标识（X-KB-Id）")
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT k.id, k.name, k.tenant_id, m.role
            FROM kb k LEFT JOIN kb_member m ON m.kb_id = k.id AND m.user_id = ?
            WHERE k.id = ?
            """,
            (user["id"], kb_id),
        ).fetchone()
    finally:
        conn.close()
    if not row or row["tenant_id"] != user["tenant_id"] or not row["role"]:
        logger.warning(f"越权访问被拒绝：user={user['username']}(tenant={user['tenant_id']}) kb_id={kb_id}")
        raise HTTPException(status_code=403, detail="无权访问该知识库")
    return {"kb_id": row["id"], "kb_name": row["name"], "role": row["role"]}


def require_kb_write(user: Dict[str, Any], kb_id: Optional[str]) -> Dict[str, Any]:
    """写操作鉴权：在 require_kb_access 基础上要求非只读角色（owner / member）"""
    access = require_kb_access(user, kb_id)
    if access["role"] not in WRITE_ROLES:
        logger.warning(
            f"只读成员写操作被拒绝：user={user['username']} kb_id={kb_id} role={access['role']}"
        )
        raise HTTPException(status_code=403, detail="只读成员不能上传或修改知识库")
    return access


def require_kb_owner(user: Dict[str, Any], kb_id: Optional[str]) -> Dict[str, Any]:
    """敏感操作鉴权（删除文档、管理成员等）：必须是知识库 owner"""
    access = require_kb_access(user, kb_id)
    if access["role"] != "owner":
        logger.warning(
            f"非所有者敏感操作被拒绝：user={user['username']} kb_id={kb_id} role={access['role']}"
        )
        raise HTTPException(status_code=403, detail="只有知识库所有者可以执行该操作")
    return access


# --------------------------
# 租户配额
# --------------------------
def get_tenant_quota(tenant_id: int) -> Dict[str, Any]:
    """租户配额与当前用量（文档数以 kb_document 登记为准，failed 任务不计入占用）。
    注意：不返回邀请码；邀请码只通过 get_tenant_invite() 给租户管理员。"""
    conn = _connect()
    try:
        t = conn.execute(
            "SELECT id, name, max_docs, max_storage_mb, max_kbs FROM tenant WHERE id = ?",
            (tenant_id,),
        ).fetchone()
        if not t:
            raise HTTPException(status_code=404, detail="租户不存在")
        used_docs, used_bytes = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(size), 0) FROM kb_document "
            "WHERE tenant_id = ? AND status != 'failed'",
            (tenant_id,),
        ).fetchone()
        used_kbs = conn.execute("SELECT COUNT(*) FROM kb WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]
        return {
            "tenant_id": t["id"],
            "tenant_name": t["name"],
            "max_docs": t["max_docs"],
            "max_storage_mb": t["max_storage_mb"],
            "max_kbs": t["max_kbs"],
            "used_docs": used_docs,
            "used_storage_bytes": used_bytes,
            "used_kbs": used_kbs,
        }
    finally:
        conn.close()


def _check_upload_quota_conn(conn: sqlite3.Connection, tenant_id: int, new_files: int, new_bytes: int) -> None:
    """在给定连接上校验上传配额（调用方需持有 _db_lock），超限抛 429。"""
    t = conn.execute(
        "SELECT max_docs, max_storage_mb FROM tenant WHERE id = ?", (tenant_id,)
    ).fetchone()
    if not t:
        raise HTTPException(status_code=404, detail="租户不存在")
    used_docs, used_bytes = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size), 0) FROM kb_document WHERE tenant_id = ? AND status != 'failed'",
        (tenant_id,),
    ).fetchone()
    max_docs = int(t["max_docs"] if t["max_docs"] is not None else QUOTA_MAX_DOCS)
    max_mb = int(t["max_storage_mb"] if t["max_storage_mb"] is not None else QUOTA_MAX_STORAGE_MB)
    if used_docs + new_files > max_docs:
        raise HTTPException(
            status_code=429,
            detail=f"超出租户文档配额：已用 {used_docs}/{max_docs}，本次新增 {new_files} 个",
        )
    max_bytes = max_mb * 1024 * 1024
    if used_bytes + new_bytes > max_bytes:
        raise HTTPException(
            status_code=429,
            detail=(
                f"超出租户存储配额：已用 {used_bytes / 1048576:.1f}MB / {max_mb}MB，"
                f"本次 {new_bytes / 1048576:.1f}MB"
            ),
        )


def check_upload_quota(tenant_id: int, new_files: int, new_bytes: int) -> None:
    """上传前校验租户配额：文档数 + 存储容量，超限抛 429"""
    conn = _connect()
    try:
        with _db_lock:
            _check_upload_quota_conn(conn, tenant_id, new_files, new_bytes)
    finally:
        conn.close()


def reserve_documents(
    kb_id: str,
    tenant_id: int,
    filenames: List[str],
    sizes: List[int],
    task_ids: List[str],
    user_id: int,
) -> None:
    """上传配额校验 + 文档登记在同一个事务/锁内完成（避免检查后别人插队导致超卖）。
    超限抛 429 且一行都不登记。"""
    if not (len(filenames) == len(sizes) == len(task_ids)):
        raise HTTPException(status_code=400, detail="文档登记参数不一致")
    with _db_lock:
        conn = _connect()
        try:
            _check_upload_quota_conn(conn, tenant_id, len(filenames), sum(int(s or 0) for s in sizes))
            now = _now()
            for name, size, task_id in zip(filenames, sizes, task_ids):
                conn.execute(
                    """
                    INSERT INTO kb_document (kb_id, tenant_id, filename, size, task_id, uploaded_by, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (kb_id, tenant_id, (name or "")[:255], int(size or 0), task_id, user_id, now),
                )
            conn.commit()
        finally:
            conn.close()


def check_kb_quota(tenant_id: int) -> None:
    """新建知识库前校验数量配额，超限抛 429"""
    q = get_tenant_quota(tenant_id)
    if q["used_kbs"] >= q["max_kbs"]:
        raise HTTPException(
            status_code=429, detail=f"超出租户知识库数量配额：{q['used_kbs']}/{q['max_kbs']}"
        )


def register_document(kb_id: str, tenant_id: int, filename: str, size: int, task_id: str, user_id: int) -> None:
    """上传成功后登记文档（配额统计与文档归属依据）"""
    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO kb_document (kb_id, tenant_id, filename, size, task_id, uploaded_by, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (kb_id, tenant_id, (filename or "")[:255], int(size or 0), task_id, user_id, _now()),
            )
            conn.commit()
        finally:
            conn.close()


def update_document_status(task_id: str, status: str, item_name: Optional[str] = None) -> None:
    """导入任务结束时同步文档状态（pending / processing / completed / failed），并记录识别出的主体名"""
    clean_item = (item_name or "").strip() or None
    with _db_lock:
        conn = _connect()
        try:
            if clean_item:
                conn.execute(
                    "UPDATE kb_document SET status = ?, item_name = ? WHERE task_id = ?",
                    (status, clean_item[:255], task_id),
                )
            else:
                conn.execute("UPDATE kb_document SET status = ? WHERE task_id = ?", (status, task_id))
            conn.commit()
        finally:
            conn.close()


def list_kb_documents(kb_id: str) -> List[Dict[str, Any]]:
    """知识库内已上传文档列表（所有成员可见，用于展示与删除入口判断）"""
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT d.task_id, d.filename, d.size, d.status, d.created_at, d.uploaded_by,
                   COALESCE(u.username, '') AS uploaded_by_name, COALESCE(d.item_name, '') AS item_name
            FROM kb_document d LEFT JOIN sys_user u ON u.id = d.uploaded_by
            WHERE d.kb_id = ?
            ORDER BY d.created_at DESC, d.id DESC
            """,
            (kb_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_kb_document(kb_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    """按知识库 + 任务ID取单条文档记录；不存在返回 None"""
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT d.id, d.kb_id, d.tenant_id, d.task_id, d.filename, d.size, d.status,
                   d.created_at, d.uploaded_by, COALESCE(d.item_name, '') AS item_name
            FROM kb_document d
            WHERE d.kb_id = ? AND d.task_id = ?
            """,
            (kb_id, task_id),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_kb_document_records(kb_id: str, task_id: str, item_names: Optional[List[str]] = None) -> int:
    """删除文档台账（释放配额）。同一知识库内相同 item_name 的重复上传记录一并清理，
    与 Milvus 按 (kb_id, item_name) 覆盖写入的模型保持一致。"""
    names = [str(n).strip() for n in (item_names or []) if str(n).strip()]
    with _db_lock:
        conn = _connect()
        try:
            if names:
                marks = ",".join("?" for _ in names)
                cur = conn.execute(
                    f"DELETE FROM kb_document WHERE kb_id = ? AND (task_id = ? OR item_name IN ({marks}))",
                    (kb_id, task_id, *names),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM kb_document WHERE kb_id = ? AND task_id = ?", (kb_id, task_id)
                )
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()


# --------------------------
# 知识库与成员管理
# --------------------------
def create_kb(user: Dict[str, Any], name: str) -> Dict[str, Any]:
    """在当前用户所属租户下新建知识库，并把自己加为 owner"""
    name = (name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="知识库名称不能为空")
    check_kb_quota(user["tenant_id"])
    kb_id = "kb_" + secrets.token_hex(4)
    conn = _connect()
    try:
        with _db_lock:
            conn.execute(
                "INSERT INTO kb (id, tenant_id, name, created_at) VALUES (?, ?, ?, ?)",
                (kb_id, user["tenant_id"], name[:64], _now()),
            )
            conn.execute(
                "INSERT INTO kb_member (kb_id, user_id, role) VALUES (?, ?, 'owner')",
                (kb_id, user["id"]),
            )
            conn.commit()
    finally:
        conn.close()
    return {"kb_id": kb_id, "name": name, "role": "owner", "tenant_id": user["tenant_id"]}


def list_kb_members(kb_id: str) -> List[Dict[str, Any]]:
    """知识库成员列表（owner 在前，其次 member，最后 viewer）"""
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT m.user_id, u.username, m.role, u.created_at
            FROM kb_member m JOIN sys_user u ON u.id = m.user_id
            WHERE m.kb_id = ?
            ORDER BY CASE m.role WHEN 'owner' THEN 0 WHEN 'member' THEN 1 ELSE 2 END, u.id ASC
            """,
            (kb_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_tenant_users(tenant_id: int) -> List[Dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, username, created_at FROM sys_user WHERE tenant_id = ? ORDER BY id ASC", (tenant_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def add_kb_member(kb_id: str, username: str, role: str = "member") -> Dict[str, Any]:
    """把同租户的另一个用户加入知识库；role 可选 member（可读写）/ viewer（只读）。
    已存在的 owner 不会被降级（例如重复把所有者加入为 viewer）。"""
    username = (username or "").strip()
    role = (role or "member").strip() or "member"
    if role not in ("member", "viewer"):
        raise HTTPException(status_code=400, detail="角色只能是 member（可读写）或 viewer（只读）")
    conn = _connect()
    try:
        kb = conn.execute("SELECT id, tenant_id FROM kb WHERE id = ?", (kb_id,)).fetchone()
        if not kb:
            raise HTTPException(status_code=404, detail="知识库不存在")
        u = conn.execute("SELECT id, tenant_id FROM sys_user WHERE username = ?", (username,)).fetchone()
        if not u:
            raise HTTPException(status_code=404, detail="用户不存在")
        if u["tenant_id"] != kb["tenant_id"]:
            raise HTTPException(status_code=403, detail="只能邀请同一租户下的用户")
        with _db_lock:
            conn.execute(
                """
                INSERT INTO kb_member (kb_id, user_id, role) VALUES (?, ?, ?)
                ON CONFLICT(kb_id, user_id) DO UPDATE SET role = excluded.role
                WHERE kb_member.role != 'owner'
                """,
                (kb_id, u["id"], role),
            )
            conn.commit()
        actual = conn.execute(
            "SELECT role FROM kb_member WHERE kb_id = ? AND user_id = ?", (kb_id, u["id"])
        ).fetchone()
        return {"kb_id": kb_id, "user_id": u["id"], "username": username, "role": actual["role"] if actual else role}
    finally:
        conn.close()


def remove_kb_member(kb_id: str, member_user_id: int) -> Dict[str, Any]:
    """把成员移出知识库（owner 不可被移除）"""
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT role FROM kb_member WHERE kb_id = ? AND user_id = ?", (kb_id, int(member_user_id))
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="成员不存在")
        if row["role"] == "owner":
            raise HTTPException(status_code=400, detail="不能移除知识库所有者")
        with _db_lock:
            conn.execute("DELETE FROM kb_member WHERE kb_id = ? AND user_id = ?", (kb_id, int(member_user_id)))
            conn.commit()
        return {"kb_id": kb_id, "user_id": int(member_user_id), "removed": True}
    finally:
        conn.close()


# --------------------------
# 内存归属登记：导入任务 / 会话
# （任务进度和 SSE 队列本身都在内存里，归属登记也放内存；重启即清空，与任务状态生命周期一致）
# --------------------------
_task_owners: Dict[str, Dict[str, Any]] = {}
_session_owners: Dict[str, Dict[str, Any]] = {}
_owner_lock = threading.Lock()


def bind_task_owner(task_id: str, user_id: int, kb_id: str) -> None:
    with _owner_lock:
        _task_owners[task_id] = {"user_id": user_id, "kb_id": kb_id}


def check_task_owner(task_id: str, user_id: int) -> bool:
    with _owner_lock:
        owner = _task_owners.get(task_id)
    return bool(owner) and owner.get("user_id") == user_id


def ensure_session_owner(session_id: str, user_id: int, kb_id: str) -> bool:
    """首次使用则绑定归属；已被其他用户或知识库占用则返回 False（拒绝复用）"""
    with _owner_lock:
        owner = _session_owners.get(session_id)
        if owner is None:
            _session_owners[session_id] = {"user_id": user_id, "kb_id": kb_id}
            return True
        return owner.get("user_id") == user_id and owner.get("kb_id") == kb_id


def check_session_owner(session_id: str, user_id: int, kb_id: str) -> bool:
    with _owner_lock:
        owner = _session_owners.get(session_id)
    return bool(owner) and owner.get("user_id") == user_id and owner.get("kb_id") == kb_id


# --------------------------
# 接口：注册 / 登录 / 我的库 / 建库 / 成员管理
# --------------------------
auth_router = APIRouter(prefix="/api", tags=["多租户与权限"])


class RegisterRequest(BaseModel):
    tenant_name: str = Field(..., description="公司/租户名称")
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")
    invite_code: str = Field("", description="加入已有公司（租户）时需填写的邀请码")


class LoginRequest(BaseModel):
    username: str
    password: str


class KbCreateRequest(BaseModel):
    name: str = Field(..., description="知识库名称")


class KbMemberRequest(BaseModel):
    username: str = Field(..., description="要加入知识库的同租户用户名")
    role: str = Field("member", description="member=可读写，viewer=只读")


@auth_router.post("/auth/register", summary="注册（新公司名=新建租户并自动建默认知识库；已有公司需邀请码）")
def api_register(req: RegisterRequest):
    tenant_name = req.tenant_name.strip()
    username = req.username.strip()
    password = req.password or ""
    invite_code = (req.invite_code or "").strip()
    if not tenant_name or not username:
        raise HTTPException(status_code=400, detail="公司名与用户名不能为空")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")

    with _db_lock:
        conn = _connect()
        try:
            if conn.execute("SELECT 1 FROM sys_user WHERE username = ?", (username,)).fetchone():
                raise HTTPException(status_code=409, detail="用户名已存在")
            tenant = conn.execute(
                "SELECT id, invite_code FROM tenant WHERE name = ?",
                (tenant_name,),
            ).fetchone()
            joining = tenant is not None
            if joining:
                # 安全：加入已有公司必须提供正确的租户邀请码，防止任何人凭公司名混入
                if invite_code.lower() != (tenant["invite_code"] or "").lower():
                    raise HTTPException(
                        status_code=403,
                        detail="该公司已存在：加入需要正确的租户邀请码（可向该公司管理员获取）",
                    )
                tenant_id = tenant["id"]
            else:
                cur = conn.execute(
                    "INSERT INTO tenant (name, created_at, invite_code, max_docs, max_storage_mb, max_kbs) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        tenant_name,
                        _now(),
                        secrets.token_hex(4),
                        QUOTA_MAX_DOCS,
                        QUOTA_MAX_STORAGE_MB,
                        QUOTA_MAX_KBS,
                    ),
                )
                tenant_id = cur.lastrowid
            cur = conn.execute(
                "INSERT INTO sys_user (username, password_hash, tenant_id, created_at) VALUES (?, ?, ?, ?)",
                (username, hash_password(password), tenant_id, _now()),
            )
            user_id = cur.lastrowid
            kb_id = None
            if not joining:
                # 新建租户：注册人即租户管理员，并为其创建默认知识库
                conn.execute("UPDATE tenant SET owner_user_id = ? WHERE id = ?", (user_id, tenant_id))
                kb_id = "kb_" + secrets.token_hex(4)
                conn.execute(
                    "INSERT INTO kb (id, tenant_id, name, created_at) VALUES (?, ?, ?, ?)",
                    (kb_id, tenant_id, f"{tenant_name}·{username}的默认库"[:64], _now()),
                )
                conn.execute(
                    "INSERT INTO kb_member (kb_id, user_id, role) VALUES (?, ?, 'owner')",
                    (kb_id, user_id),
                )
            # 通过邀请码加入已有公司的成员不自动建库：由公司管理员（owner）在成员管理中按需加入具体知识库并分配角色
            conn.commit()
        finally:
            conn.close()

    user = _get_user_public(user_id)
    logger.info(
        f"新用户注册：{username}（租户 {tenant_name}，{'新建租户+默认库 ' + str(kb_id) if kb_id else '加入已有租户，暂未分配知识库'}）"
    )
    return {
        "token": create_token(user_id),
        "user": user,
        "kbs": list_user_kbs(user_id),
        "quota": get_tenant_quota(user["tenant_id"]),
    }


@auth_router.post("/auth/login", summary="登录")
def api_login(req: LoginRequest):
    username = (req.username or "").strip()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, password_hash FROM sys_user WHERE username = ?", (username,)
        ).fetchone()
    finally:
        conn.close()
    if not row or not verify_password(req.password or "", row["password_hash"]):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    user = _get_user_public(row["id"])
    return {
        "token": create_token(row["id"]),
        "user": user,
        "kbs": list_user_kbs(row["id"]),
        "quota": get_tenant_quota(user["tenant_id"]),
    }


@auth_router.get("/auth/me", summary="当前登录用户信息、可访问知识库列表与租户配额")
def api_me(user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": user, "kbs": list_user_kbs(user["id"]), "quota": get_tenant_quota(user["tenant_id"])}


@auth_router.post("/kb", summary="在我所属租户下新建知识库（受租户知识库数量配额限制）")
def api_create_kb(req: KbCreateRequest, user: Dict[str, Any] = Depends(get_current_user)):
    kb = create_kb(user, req.name)
    return {"kb": kb, "kbs": list_user_kbs(user["id"]), "quota": get_tenant_quota(user["tenant_id"])}


@auth_router.get("/kb/{kb_id}/members", summary="查看知识库成员（库成员均可查看）")
def api_list_members(kb_id: str, user: Dict[str, Any] = Depends(get_current_user)):
    access = require_kb_access(user, kb_id)
    return {
        "kb_id": kb_id,
        "my_role": access["role"],
        "members": list_kb_members(kb_id),
    }


@auth_router.post("/kb/{kb_id}/members", summary="把同租户用户加入知识库并指定角色（owner 才能操作）")
def api_add_member(kb_id: str, req: KbMemberRequest, user: Dict[str, Any] = Depends(get_current_user)):
    access = require_kb_access(user, kb_id)
    if access["role"] != "owner":
        raise HTTPException(status_code=403, detail="只有知识库所有者可以管理成员")
    return add_kb_member(kb_id, req.username, req.role)


@auth_router.delete("/kb/{kb_id}/members/{member_user_id}", summary="移除知识库成员（owner 才能操作，owner 不可移除）")
def api_remove_member(kb_id: str, member_user_id: int, user: Dict[str, Any] = Depends(get_current_user)):
    access = require_kb_access(user, kb_id)
    if access["role"] != "owner":
        raise HTTPException(status_code=403, detail="只有知识库所有者可以管理成员")
    if int(member_user_id) == int(user["id"]):
        raise HTTPException(status_code=400, detail="不能移除自己")
    return remove_kb_member(kb_id, member_user_id)


@auth_router.get("/kb/{kb_id}/member_candidates", summary="同租户尚未加入该库的用户（添加成员时的候选，owner 才能查看）")
def api_member_candidates(kb_id: str, user: Dict[str, Any] = Depends(get_current_user)):
    access = require_kb_access(user, kb_id)
    if access["role"] != "owner":
        raise HTTPException(status_code=403, detail="只有知识库所有者可以管理成员")
    joined = {m["user_id"] for m in list_kb_members(kb_id)}
    candidates = [
        {"user_id": u["id"], "username": u["username"]}
        for u in list_tenant_users(user["tenant_id"])
        if u["id"] not in joined
    ]
    return {"kb_id": kb_id, "candidates": candidates}


@auth_router.get("/kb/{kb_id}/documents", summary="知识库文档列表（库成员均可查看）")
def api_list_documents(kb_id: str, user: Dict[str, Any] = Depends(get_current_user)):
    require_kb_access(user, kb_id)
    return {"kb_id": kb_id, "documents": list_kb_documents(kb_id)}


@auth_router.delete("/kb/{kb_id}/documents/{task_id}", summary="删除知识库文档（仅 owner，敏感操作）")
def api_delete_document(kb_id: str, task_id: str, user: Dict[str, Any] = Depends(get_current_user)):
    """删除文档：校验 owner → 清理 Milvus 切片/主体索引与本地文件 → 删除台账并释放配额。
    与上传不同，删除是破坏性操作且不可恢复，所以单独要求 owner 权限。"""
    access = require_kb_owner(user, kb_id)
    doc = get_kb_document(kb_id, task_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在或已删除")
    if doc.get("status") in ("pending", "processing"):
        raise HTTPException(status_code=409, detail="文档仍在导入中，暂不能删除")

    # 延迟导入：避免 tenant 模块在纯鉴权测试/启动时加载 Milvus 等重依赖
    from app.import_process.document_cleanup import delete_document_assets

    try:
        assets = delete_document_assets(kb_id, doc)
    except Exception as e:
        logger.error(
            f"删除文档失败：kb_id={kb_id} task_id={task_id} filename={doc.get('filename')} 原因={e}",
            exc_info=True,
        )
        raise HTTPException(status_code=503, detail=f"清理文档索引或文件失败，未删除台账：{e}")

    item_names = assets.get("item_names") or ([doc["item_name"]] if doc.get("item_name") else [])
    removed = delete_kb_document_records(kb_id, task_id, item_names)
    logger.info(
        f"敏感操作-删除文档：operator={user['username']} kb_id={kb_id} task_id={task_id} "
        f"filename={doc.get('filename')} item_names={item_names} records_removed={removed} "
        f"chunks_deleted={assets.get('chunks_deleted', False)} files={assets.get('files')}"
    )
    return {
        "deleted": True,
        "kb_id": kb_id,
        "task_id": task_id,
        "filename": doc.get("filename"),
        "item_names": item_names,
        "records_removed": removed,
        "assets": assets,
    }


@auth_router.get("/quota", summary="当前租户配额与用量")
def api_quota(user: Dict[str, Any] = Depends(get_current_user)):
    return get_tenant_quota(user["tenant_id"])


@auth_router.get("/tenant/invite", summary="查看本租户邀请码（仅租户管理员，即创建该公司的账号）")
def api_tenant_invite(user: Dict[str, Any] = Depends(get_current_user)):
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT id, name, invite_code, owner_user_id FROM tenant WHERE id = ?", (user["tenant_id"],)
        ).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="租户不存在")
    if row["owner_user_id"] != user["id"]:
        logger.warning(f"非租户管理员查看邀请码被拒绝：user={user['username']} tenant={user['tenant_id']}")
        raise HTTPException(status_code=403, detail="只有租户管理员可以查看邀请码")
    return {"tenant_id": row["id"], "tenant_name": row["name"], "invite_code": row["invite_code"]}


init_db()
