"""服务器端端到端验证脚本（登录 -> 知识库 -> 云端向量检索 -> 精排 -> 生成答案 -> 图片访问）。

用法（在服务器项目根目录）：
    .venv/bin/python deploy/verify.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8001"


def post(path, payload, token=None, kb_id=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if kb_id:
        headers["X-KB-Id"] = kb_id
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get(path, token=None, kb_id=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if kb_id:
        headers["X-KB-Id"] = kb_id
    req = urllib.request.Request(BASE + path, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    t0 = time.time()
    login = post("/api/auth/login", {"username": "alice", "password": "alice123"})
    token = login["token"]
    me = get("/api/auth/me", token=token)
    kbs = me.get("kbs") or []
    print(f"[1] 登录成功：{me.get('user', {}).get('username')}，可见知识库 {len(kbs)} 个")
    for kb in kbs:
        print(f"    - {kb['kb_id']}  {kb['name']}  ({kb.get('role')})")

    kb_id = next((k["kb_id"] for k in kbs if k["kb_id"] == "kb_ff535e17"), kbs[0]["kb_id"])
    question = "Aolynk CB304n 如何配置无线中继？"
    t1 = time.time()
    res = post("/query", {
        "query": question,
        "session_id": "verify_cloud_" + str(int(time.time())),
        "is_stream": False,
    }, token=token, kb_id=kb_id)
    elapsed = time.time() - t1
    answer = res.get("answer") or ""
    images = res.get("image_urls") or []
    print(f"[2] 提问耗时 {elapsed:.1f}s，答案 {len(answer)} 字，引用图片 {len(images)} 张")
    print("    答案摘要：", answer[:220].replace("\n", " "))
    if not answer or "未找到相关产品" in answer:
        print("[WARN] 答案可能未命中知识库，请检查云端向量与日志")
        return 1

    if images:
        parts = urllib.parse.urlsplit(images[0])
        img_url = urllib.parse.urlunsplit((
            parts.scheme, parts.netloc, urllib.parse.quote(parts.path, safe="/"),
            (parts.query + "&" if parts.query else "") + "token=" + token, parts.fragment
        ))
        req = urllib.request.Request(img_url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"[3] 图片访问：HTTP {resp.status}，{len(resp.read())} 字节")
    print(f"[OK] 端到端验证通过，总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
