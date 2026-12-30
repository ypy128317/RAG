"""多租户隔离 / 角色 / 配额 / 9000 文件鉴权 自动化测试（不依赖 Milvus、大模型、网络）。

运行：.venv/Scripts/python.exe test/test_tenant_isolation.py

覆盖：
- 注册建租户+默认库；加入已有公司必须邀请码；密码长度与用户名重复校验
- 登录/token；跨租户、非成员一律 403；只读角色（viewer）不能写；owner 不可被降级/移除
- 成员查看/添加/移除/候选，跨租户用户不能加入
- 知识库数量配额、文档数量配额、存储容量配额
- 9000 文件服务：无 token 401、跨库 403、未归属知识库 403、本人库 200
"""
import os
import sys
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TMP_DIR = tempfile.mkdtemp(prefix="tenant_test_")
os.environ["TENANT_DB_PATH"] = os.path.join(TMP_DIR, "tenant.db")
os.environ["AUTH_SECRET"] = "unit-test-secret-for-multi-tenant"
os.environ["LOCAL_STORAGE_DIR"] = os.path.join(TMP_DIR, "local_storage")
os.environ["QUOTA_MAX_DOCS_PER_TENANT"] = "3"
os.environ["QUOTA_MAX_STORAGE_MB_PER_TENANT"] = "1"
os.environ["QUOTA_MAX_KBS_PER_TENANT"] = "3"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.core import tenant
from app.clients import local_file_server

auth_app = FastAPI()
auth_app.include_router(tenant.auth_router)
api = TestClient(auth_app)
files_api = TestClient(local_file_server.app)


def register(tenant_name, username, password="secret1", invite_code=""):
    return api.post(
        "/api/auth/register",
        json={"tenant_name": tenant_name, "username": username, "password": password, "invite_code": invite_code},
    )


def bearer(token, kb_id=None):
    h = {"Authorization": f"Bearer {token}"}
    if kb_id:
        h["X-KB-Id"] = kb_id
    return h


class TenantIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r_a = register("A公司", "alice", "alice123")
        r_b = register("B公司", "bob", "bob123")
        assert r_a.status_code == 200, r_a.text
        assert r_b.status_code == 200, r_b.text
        a, b = r_a.json(), r_b.json()
        cls.alice_token, cls.alice_id, cls.alice_kb = a["token"], a["user"]["id"], a["kbs"][0]["kb_id"]
        cls.alice_tenant = a["user"]["tenant_id"]
        cls.alice_invite = api.get("/api/tenant/invite", headers=bearer(a["token"])).json()["invite_code"]
        cls.bob_token, cls.bob_id, cls.bob_kb = b["token"], b["user"]["id"], b["kbs"][0]["kb_id"]
        cls.bob_tenant = b["user"]["tenant_id"]
        cls.bob_invite = api.get("/api/tenant/invite", headers=bearer(b["token"])).json()["invite_code"]
        assert cls.alice_tenant != cls.bob_tenant

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    # ---------- 注册 / 登录 ----------
    def test_01_register_creates_tenant_and_default_kb(self):
        me = api.get("/api/auth/me", headers=bearer(self.alice_token)).json()
        self.assertEqual(me["user"]["username"], "alice")
        self.assertEqual(me["user"]["tenant_name"], "A公司")
        self.assertEqual(len(me["kbs"]), 1)
        self.assertEqual(me["kbs"][0]["role"], "owner")
        self.assertIn("quota", me)
        self.assertEqual(me["quota"]["max_docs"], 3)
        # 配额里不再携带邀请码；租户管理员标记正确
        self.assertNotIn("invite_code", me["quota"])
        self.assertTrue(me["user"]["is_tenant_admin"])

    def test_02_join_existing_tenant_requires_invite_code(self):
        # 未带邀请码 → 403
        self.assertEqual(register("A公司", "charlie").status_code, 403)
        # 错误邀请码 → 403
        self.assertEqual(register("A公司", "charlie", invite_code="wrong000").status_code, 403)
        # 正确邀请码（不区分大小写） → 200 且与 alice 同租户
        r = register("A公司", "charlie", "charlie123", invite_code=self.alice_invite.upper())
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["user"]["tenant_id"], self.alice_tenant)
        type(self).charlie_token = d["token"]
        type(self).charlie_id = d["user"]["id"]
        # 通过邀请码加入已有公司：不再自动创建默认知识库，需由管理员在成员管理中加入具体库
        self.assertEqual(d["kbs"], [])
        type(self).charlie_kb = None
        # 通过邀请码加入的成员不是租户管理员
        self.assertFalse(d["user"]["is_tenant_admin"])

    def test_03_short_password_rejected(self):
        r = register("C公司", "dave", "123")
        self.assertEqual(r.status_code, 400)

    def test_04_duplicate_username_rejected(self):
        r = register("D公司", "alice", "whatever1")
        self.assertEqual(r.status_code, 409)

    def test_05_login_and_token(self):
        r = api.post("/api/auth/login", json={"username": "alice", "password": "alice123"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("token", r.json())
        self.assertIn("quota", r.json())
        bad = api.post("/api/auth/login", json={"username": "alice", "password": "wrong-pass"})
        self.assertEqual(bad.status_code, 401)
        # 未登录 / 伪造 token → 401
        self.assertEqual(api.get("/api/auth/me").status_code, 401)
        self.assertEqual(api.get("/api/auth/me", headers=bearer("fake.token.value")).status_code, 401)

    # ---------- 跨租户 / 非成员隔离 ----------
    def test_06_cross_tenant_kb_access_denied(self):
        self.assertEqual(api.get(f"/api/kb/{self.alice_kb}/members", headers=bearer(self.bob_token)).status_code, 403)
        r = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.bob_token),
            json={"username": "bob", "role": "member"},
        )
        self.assertEqual(r.status_code, 403)
        # B 公司用户不能加入 A 公司的库（即使由 A 的 owner 发起也不行）
        r2 = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "bob", "role": "member"},
        )
        self.assertEqual(r2.status_code, 403)

    def test_07_non_member_denied_and_add_viewer(self):
        # 同租户但不是该库成员：charlie 访问 alice 的默认库 → 403
        self.assertEqual(
            api.get(f"/api/kb/{self.alice_kb}/members", headers=bearer(self.charlie_token)).status_code, 403
        )
        # 加为只读成员
        r = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "charlie", "role": "viewer"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["role"], "viewer")
        # viewer 可查看成员
        view = api.get(f"/api/kb/{self.alice_kb}/members", headers=bearer(self.charlie_token))
        self.assertEqual(view.status_code, 200)
        self.assertEqual(view.json()["my_role"], "viewer")
        # viewer 不能管理成员 / 查看候选
        self.assertEqual(
            api.post(
                f"/api/kb/{self.alice_kb}/members",
                headers=bearer(self.charlie_token),
                json={"username": "charlie", "role": "member"},
            ).status_code,
            403,
        )
        self.assertEqual(
            api.get(f"/api/kb/{self.alice_kb}/member_candidates", headers=bearer(self.charlie_token)).status_code, 403
        )
        # viewer 写权限校验 → 403
        charlie = tenant._get_user_public(self.charlie_id)
        with self.assertRaises(HTTPException) as ctx:
            tenant.require_kb_write(charlie, self.alice_kb)
        self.assertEqual(ctx.exception.status_code, 403)
        # viewer 读权限校验 → 通过
        self.assertEqual(tenant.require_kb_access(charlie, self.alice_kb)["role"], "viewer")

    def test_08_owner_cannot_be_downgraded(self):
        r = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "alice", "role": "viewer"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["role"], "owner")

    def test_09_add_member_and_remove_member(self):
        r = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "charlie", "role": "member"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["role"], "member")
        # member 角色可写
        charlie = tenant._get_user_public(self.charlie_id)
        self.assertEqual(tenant.require_kb_write(charlie, self.alice_kb)["role"], "member")
        # owner 不能移除自己
        r_self = api.delete(
            f"/api/kb/{self.alice_kb}/members/{self.alice_id}", headers=bearer(self.alice_token)
        )
        self.assertEqual(r_self.status_code, 400)
        # owner 不可被普通函数移除
        with self.assertRaises(HTTPException):
            tenant.remove_kb_member(self.alice_kb, self.alice_id)
        # 移除 charlie
        r_rm = api.delete(
            f"/api/kb/{self.alice_kb}/members/{self.charlie_id}", headers=bearer(self.alice_token)
        )
        self.assertEqual(r_rm.status_code, 200)
        self.assertEqual(
            api.get(f"/api/kb/{self.alice_kb}/members", headers=bearer(self.charlie_token)).status_code, 403
        )

    def test_10_member_candidates(self):
        before = api.get(f"/api/kb/{self.alice_kb}/member_candidates", headers=bearer(self.alice_token)).json()
        names = [c["username"] for c in before["candidates"]]
        self.assertIn("charlie", names)
        self.assertNotIn("alice", names)
        self.assertNotIn("bob", names)

    # ---------- 文档列表与删除（删除仅 owner） ----------
    def test_10b_document_delete_requires_owner(self):
        from unittest.mock import patch

        # charlie 设为 member（test_09 已被移除）
        r = api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "charlie", "role": "member"},
        )
        self.assertEqual(r.status_code, 200, r.text)

        task_id = str(uuid.uuid4())
        conn = tenant._connect()
        try:
            conn.execute(
                "INSERT INTO kb_document (kb_id, tenant_id, filename, size, task_id, uploaded_by, status, created_at, item_name) "
                "VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?)",
                (self.alice_kb, self.alice_tenant, "删除权限测试.pdf", 1234, task_id, self.alice_id, "2026-12-30 09:00:00", "测试主体"),
            )
            conn.commit()
        finally:
            conn.close()

        # 未登录 401；跨租户 403
        self.assertEqual(api.get(f"/api/kb/{self.alice_kb}/documents").status_code, 401)
        self.assertEqual(api.delete(f"/api/kb/{self.alice_kb}/documents/{task_id}").status_code, 401)
        self.assertEqual(
            api.delete(f"/api/kb/{self.alice_kb}/documents/{task_id}", headers=bearer(self.bob_token)).status_code, 403
        )
        # 成员（member）可查看列表，但删除（敏感操作）被拒绝
        lst = api.get(f"/api/kb/{self.alice_kb}/documents", headers=bearer(self.charlie_token))
        self.assertEqual(lst.status_code, 200)
        self.assertIn(task_id, [d["task_id"] for d in lst.json()["documents"]])
        r_member = api.delete(f"/api/kb/{self.alice_kb}/documents/{task_id}", headers=bearer(self.charlie_token))
        self.assertEqual(r_member.status_code, 403)

        # 只读成员同样不可删除
        api.post(
            f"/api/kb/{self.alice_kb}/members",
            headers=bearer(self.alice_token),
            json={"username": "charlie", "role": "viewer"},
        )
        self.assertEqual(
            api.delete(f"/api/kb/{self.alice_kb}/documents/{task_id}", headers=bearer(self.charlie_token)).status_code,
            403,
        )

        # 不存在的文档 → 404
        self.assertEqual(
            api.delete(f"/api/kb/{self.alice_kb}/documents/{uuid.uuid4()}", headers=bearer(self.alice_token)).status_code,
            404,
        )

        # 所有者删除成功：清理向量与文件的动作被调用，台账被删除（隔离 Milvus/文件依赖）
        with patch(
            "app.import_process.document_cleanup.delete_document_assets",
            return_value={"item_names": ["测试主体"], "milvus_deleted": True, "files": {}},
        ) as mocked:
            r_owner = api.delete(
                f"/api/kb/{self.alice_kb}/documents/{task_id}", headers=bearer(self.alice_token)
            )
        self.assertEqual(r_owner.status_code, 200, r_owner.text)
        self.assertTrue(r_owner.json()["deleted"])
        self.assertGreaterEqual(r_owner.json()["records_removed"], 1)
        mocked.assert_called_once()

        # 台账已删除：列表里不再出现，再删返回 404
        lst2 = api.get(f"/api/kb/{self.alice_kb}/documents", headers=bearer(self.alice_token))
        self.assertNotIn(task_id, [d["task_id"] for d in lst2.json()["documents"]])
        self.assertEqual(
            api.delete(f"/api/kb/{self.alice_kb}/documents/{task_id}", headers=bearer(self.alice_token)).status_code,
            404,
        )

        # 导入中的文档不允许删除 → 409
        running_task = str(uuid.uuid4())
        conn = tenant._connect()
        try:
            conn.execute(
                "INSERT INTO kb_document (kb_id, tenant_id, filename, size, task_id, uploaded_by, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)",
                (self.alice_kb, self.alice_tenant, "导入中.pdf", 1, running_task, self.alice_id, "2026-12-30 09:05:00"),
            )
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(
            api.delete(
                f"/api/kb/{self.alice_kb}/documents/{running_task}", headers=bearer(self.alice_token)
            ).status_code,
            409,
        )
        # 清掉本用例插入的“导入中”台账，避免影响后续配额统计
        conn = tenant._connect()
        try:
            conn.execute("DELETE FROM kb_document WHERE task_id = ?", (running_task,))
            conn.commit()
        finally:
            conn.close()

    # ---------- 配额 ----------
    def test_11_kb_quota(self):
        # A 租户只有 alice 注册时的默认库 1 个（charlie 加入不再自动建库），配额 3：还能建 2 个，再建 429
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_kbs"], 1)
        r1 = api.post("/api/kb", headers=bearer(self.alice_token), json={"name": "A公司第二个库"})
        self.assertEqual(r1.status_code, 200, r1.text)
        r2 = api.post("/api/kb", headers=bearer(self.alice_token), json={"name": "A公司第三个库"})
        self.assertEqual(r2.status_code, 200, r2.text)
        r3 = api.post("/api/kb", headers=bearer(self.alice_token), json={"name": "A公司第四个库"})
        self.assertEqual(r3.status_code, 429)
        q = tenant.get_tenant_quota(self.alice_tenant)
        self.assertEqual(q["used_kbs"], 3)

    def test_11b_join_existing_tenant_does_not_create_kb(self):
        # 知识库配额 3/3 已满时，新成员凭正确邀请码仍可加入公司，但不会自动建库（kbs 为空）
        r = register("A公司", "erin", "erin123", invite_code=self.alice_invite)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["user"]["tenant_id"], self.alice_tenant)
        self.assertEqual(d["kbs"], [])
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_kbs"], 3)
        # 未分配库的成员访问 A 公司现有库仍是 403，需管理员手动加入
        self.assertEqual(
            api.get(f"/api/kb/{self.alice_kb}/members", headers=bearer(d["token"])).status_code, 403
        )

    def test_12_document_and_storage_quota(self):
        # A 租户登记 3 个文档（达到 max_docs=3）后再传 1 个 → 429
        type(self).doc_task_ids = []
        for i in range(3):
            tid = str(uuid.uuid4())
            type(self).doc_task_ids.append(tid)
            tenant.register_document(
                self.alice_kb, self.alice_tenant, f"doc{i}.pdf", 100, tid, self.alice_id
            )
        with self.assertRaises(HTTPException) as ctx:
            tenant.check_upload_quota(self.alice_tenant, 1, 0)
        self.assertEqual(ctx.exception.status_code, 429)
        q = tenant.get_tenant_quota(self.alice_tenant)
        self.assertEqual(q["used_docs"], 3)
        # B 租户不受 A 租户配额影响
        tenant.register_document(self.bob_kb, self.bob_tenant, "b.pdf", 100, str(uuid.uuid4()), self.bob_id)
        tenant.check_upload_quota(self.bob_tenant, 2, 200)  # 1 + 2 <= 3 且很小 → 通过
        # 存储配额 1MB：单次 2MB → 429
        with self.assertRaises(HTTPException) as ctx2:
            tenant.check_upload_quota(self.bob_tenant, 0, 2 * 1024 * 1024)
        self.assertEqual(ctx2.exception.status_code, 429)

    def test_12b_failed_doc_not_counted_and_reserve_atomic(self):
        # 失败任务不计入配额：登记后标 failed，占用回到 0
        bad_task = str(uuid.uuid4())
        tenant.register_document(self.alice_kb, self.alice_tenant, "bad.pdf", 500, bad_task, self.alice_id)
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_docs"], 4)
        tenant.update_document_status(bad_task, "failed")
        q = tenant.get_tenant_quota(self.alice_tenant)
        self.assertEqual(q["used_docs"], 3)
        self.assertEqual(q["used_storage_bytes"], 300)  # 3 * 100，失败的 500 不算
        with self.assertRaises(HTTPException) as ctx:
            tenant.check_upload_quota(self.alice_tenant, 1, 0)
        self.assertEqual(ctx.exception.status_code, 429)

        # 把一个已完成文档标记 failed，释放一个名额
        tenant.update_document_status(self.doc_task_ids[0], "failed")
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_docs"], 2)

        # reserve_documents：校验 + 登记同一个锁内完成；超限时一行都不插入
        ok_task = str(uuid.uuid4())
        tenant.reserve_documents(
            self.alice_kb, self.alice_tenant, ["ok.pdf"], [10], [ok_task], self.alice_id
        )
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_docs"], 3)
        over_tasks = [str(uuid.uuid4()), str(uuid.uuid4())]
        with self.assertRaises(HTTPException) as ctx2:
            tenant.reserve_documents(
                self.alice_kb, self.alice_tenant, ["x.pdf", "y.pdf"], [10, 10], over_tasks, self.alice_id
            )
        self.assertEqual(ctx2.exception.status_code, 429)
        self.assertEqual(tenant.get_tenant_quota(self.alice_tenant)["used_docs"], 3)

    # ---------- 9000 文件服务鉴权 ----------
    def test_13_file_server_auth(self):
        base = Path(os.environ["LOCAL_STORAGE_DIR"]) / "knowledge-base-files" / "upload-images" / "kb"
        a_file = base / self.alice_kb / "doc-a" / "a.png"
        b_file = base / self.bob_kb / "doc-b" / "b.png"
        a_file.parent.mkdir(parents=True, exist_ok=True)
        b_file.parent.mkdir(parents=True, exist_ok=True)
        a_file.write_bytes(b"PNG-A")
        b_file.write_bytes(b"PNG-B")
        no_kb = Path(os.environ["LOCAL_STORAGE_DIR"]) / "knowledge-base-files" / "pdf_files" / "x.pdf"
        no_kb.parent.mkdir(parents=True, exist_ok=True)
        no_kb.write_bytes(b"PDF")

        url_a = f"/knowledge-base-files/upload-images/kb/{self.alice_kb}/doc-a/a.png"
        url_b = f"/knowledge-base-files/upload-images/kb/{self.bob_kb}/doc-b/b.png"
        url_no_kb = "/knowledge-base-files/pdf_files/x.pdf"

        # 未登录 401
        self.assertEqual(files_api.get(url_a).status_code, 401)
        # 伪造 token 401
        self.assertEqual(files_api.get(url_a, params={"token": "bad.token"}).status_code, 401)
        # 本人库带 token（query）→ 200
        r_ok = files_api.get(url_a, params={"token": self.alice_token})
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.content, b"PNG-A")
        # 本人库带 Authorization 头 → 200
        self.assertEqual(files_api.get(url_a, headers=bearer(self.alice_token)).status_code, 200)
        # 跨租户取别人库的文件 → 403
        self.assertEqual(files_api.get(url_b, params={"token": self.alice_token}).status_code, 403)
        self.assertEqual(files_api.get(url_a, params={"token": self.bob_token}).status_code, 403)
        # 未归属任何知识库的路径 → 403
        self.assertEqual(files_api.get(url_no_kb, params={"token": self.alice_token}).status_code, 403)

    def test_14_resolve_token_user(self):
        self.assertEqual(tenant.resolve_token_user(self.alice_token)["username"], "alice")
        self.assertIsNone(tenant.resolve_token_user(""))
        self.assertIsNone(tenant.resolve_token_user("not-a-token"))

    # ---------- 路径穿越 / 邀请码 / 文件名清洗 ----------
    def test_15_file_server_traversal_rejected(self):
        # 1) 解析函数单元断言：解码后的各种穿越形态一律 403
        bad_paths = [
            # 同一 bucket 内跨库（最危险的绕过：alice 的目录 .. 到 bob 的目录）
            f"upload-images/kb/{self.alice_kb}/../{self.bob_kb}/doc-b/b.png",
            f"upload-images/kb/{self.alice_kb}/doc-a/../../{self.bob_kb}/doc-b/b.png",
            # 点段、反斜杠、多级回退
            f"upload-images/kb/{self.alice_kb}/doc/./a.png",
            f"upload-images/kb/{self.alice_kb}/doc-a/../a.png",
            f"upload-images/kb/{self.alice_kb}/doc-a/../../../../knowledge-base-files/pdf_files/x.pdf",
            f"upload-images\\kb\\{self.alice_kb}\\doc-a\\..\\..\\{self.bob_kb}\\doc-b\\b.png",
            # Windows 特有：尾随空格（".. " 被系统当成 ".."）、备用数据流冒号
            f"upload-images/kb/{self.alice_kb}/doc-a/.. /{self.bob_kb}/b.png",
            f"upload-images/kb/{self.alice_kb}/doc-a/a.png:stream",
            # 非 upload-images 前缀 / 空段
            f"pdf_files/kb/{self.alice_kb}/x.pdf",
            f"upload-images//kb/{self.alice_kb}/doc-a/a.png",
            "upload-images/kb/kb_aaaa/doc-a/a.png/",
        ]
        for p in bad_paths:
            with self.assertRaises(HTTPException) as ctx:
                local_file_server.parse_object_path(p)
            self.assertEqual(ctx.exception.status_code, 403, p)

        # 2) HTTP 层：编码后的穿越请求返回 403，绝不能返回 B 的图片内容
        token = self.alice_token
        cases = [
            f"/knowledge-base-files/upload-images/kb/{self.alice_kb}/%2e%2e/{self.bob_kb}/doc-b/b.png",
            f"/knowledge-base-files/upload-images/kb/{self.alice_kb}/doc-a/%2e%2e/%2e%2e/{self.bob_kb}/doc-b/b.png",
            f"/knowledge-base-files/upload-images/kb/{self.alice_kb}/doc-a%5c%2e%2e%5c%2e%2e%5c{self.bob_kb}%5cdoc-b%5cb.png",
            f"/knowledge-base-files/%2e/upload-images/kb/{self.alice_kb}/doc-a/a.png",
            f"/%2e%2e/upload-images/kb/{self.alice_kb}/doc-a/a.png",  # bucket = ..
            f"/other-bucket/upload-images/kb/{self.alice_kb}/doc-a/a.png",  # 非白名单 bucket
        ]
        for url in cases:
            r = files_api.get(url, params={"token": token})
            self.assertEqual(r.status_code, 403, f"{url} -> {r.status_code}")
            self.assertNotEqual(r.content, b"PNG-B", url)

        # 3) 正常路径仍可访问（对照）
        ok = files_api.get(f"/knowledge-base-files/upload-images/kb/{self.alice_kb}/doc-a/a.png", params={"token": token})
        self.assertEqual(ok.status_code, 200)

    def test_16_invite_code_visibility(self):
        # quota / 登录 / me 都不再返回邀请码
        me = api.get("/api/auth/me", headers=bearer(self.alice_token)).json()
        self.assertNotIn("invite_code", me["quota"])
        login = api.post("/api/auth/login", json={"username": "alice", "password": "alice123"}).json()
        self.assertNotIn("invite_code", login["quota"])
        # 租户管理员（alice / bob）可以查看各自的邀请码，且互不相同
        ra = api.get("/api/tenant/invite", headers=bearer(self.alice_token))
        self.assertEqual(ra.status_code, 200)
        self.assertEqual(ra.json()["invite_code"], self.alice_invite)
        rb = api.get("/api/tenant/invite", headers=bearer(self.bob_token))
        self.assertEqual(rb.status_code, 200)
        self.assertEqual(rb.json()["invite_code"], self.bob_invite)
        self.assertNotEqual(self.alice_invite, self.bob_invite)
        # charlie 是 A 公司成员、还是自己默认库的 owner，但不是租户管理员 → 看不到邀请码
        rc = api.get("/api/tenant/invite", headers=bearer(self.charlie_token))
        self.assertEqual(rc.status_code, 403)
        cm = api.get("/api/auth/me", headers=bearer(self.charlie_token)).json()
        self.assertFalse(cm["user"]["is_tenant_admin"])
        self.assertNotIn("invite_code", cm["quota"])
        # 未登录 401
        self.assertEqual(api.get("/api/tenant/invite").status_code, 401)

    def test_17_upload_filename_sanitize_and_minio_guard(self):
        from app.utils.upload_safety import sanitize_upload_filename
        # 穿越/绝对路径被削成 basename，扩展名统一小写
        self.assertEqual(sanitize_upload_filename("..\\..\\.env.pdf"), ".env.pdf")
        self.assertEqual(sanitize_upload_filename("../../手册.md"), "手册.md")
        self.assertEqual(sanitize_upload_filename("C:\\Users\\x\\报告 v2.PDF"), "报告 v2.pdf")
        self.assertEqual(sanitize_upload_filename("CON.pdf"), "_CON.pdf")
        long_name = sanitize_upload_filename("a" * 130 + ".pdf")
        self.assertLessEqual(len(long_name), 104)
        self.assertTrue(long_name.endswith(".pdf"))
        for bad in ("..", ".", "", "a.exe", "x.pdf.exe", "noext"):
            with self.assertRaises(HTTPException) as ctx:
                sanitize_upload_filename(bad)
            self.assertEqual(ctx.exception.status_code, 400, bad)

        # 本地对象存储垫片：对象名/bucket 名不能逃出桶目录
        from app.clients.minio_utils import LocalMinioClient
        client = LocalMinioClient(Path(os.environ["LOCAL_STORAGE_DIR"]) / "guard_test")
        client.put_object("knowledge-base-files", "upload-images/kb/kb_aaaa/doc/a.png", b"ok")
        for evil in ("../escape.txt", "upload-images/../../escape.txt", "..\\escape.txt", "/../escape.txt"):
            with self.assertRaises(ValueError, msg=evil):
                client.put_object("knowledge-base-files", evil, b"x")
        for evil_bucket in ("..", "../x", "a/b", ""):
            with self.assertRaises(ValueError, msg=evil_bucket):
                client.put_object(evil_bucket, "x.txt", b"x")


if __name__ == "__main__":
    unittest.main(verbosity=2)
