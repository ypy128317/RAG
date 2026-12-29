"""一键启动三个本地服务（导入服务 8010 + 查询服务 8001 + 本地文件服务 9000）。

重要：Milvus Lite 是嵌入式单进程数据库，同一个 ./milvus_lite.db 不能被两个
独立进程同时打开（否则查询服务会报 Open local milvus failed）。
因此本脚本在【同一个 Python 进程】里用多个线程分别跑各个 uvicorn 服务，
让导入与查询共享同一个 MilvusClient 单例。

9000 端口是本地文件服务（替代 MinIO 的 HTTP 读取），让回答里的图片链接
http://127.0.0.1:9000/knowledge-base-files/... 能在浏览器里直接打开。

在 PyCharm 里只需要右键本文件 -> Run 即可，按 Ctrl+C 或点红色 Stop 会同时停掉所有服务。
"""

import os
import socket
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("PYTHONPATH", ROOT)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
# 固定工作目录为项目根，保证 ./local_storage 等相对路径一致
os.chdir(ROOT)

import uvicorn

# (名称, 端口, FastAPI app 导入路径, 浏览器入口路径)
SERVICES = [
    ("导入服务", 8010, "app.import_process.api.file_import_service:app", "/import.html"),
    ("查询服务", 8001, "app.query_process.api.query_service:app", "/chat.html"),
    ("本地文件服务", 9000, "app.clients.local_file_server:app", "/health"),
]


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    for name, port, _, _ in SERVICES:
        if port_in_use(port):
            print(f"[启动失败] {name} 端口 {port} 已被占用，请先关闭占用该端口的进程。")
            return 1

    servers = []
    threads = []
    try:
        # 逐个导入并启动，避免多个服务同时 import 造成日志交错
        for name, port, target, entry in SERVICES:
            print(f"[启动] {name} -> http://127.0.0.1:{port}{entry}", flush=True)
            module_name, attr = target.split(":")
            module = __import__(module_name, fromlist=[attr])
            fastapi_app = getattr(module, attr)
            bind_host = os.getenv("BIND_HOST", "127.0.0.1")
            config = uvicorn.Config(fastapi_app, host=bind_host, port=port, log_level="info")
            server = uvicorn.Server(config)
            t = threading.Thread(target=server.run, name=name, daemon=True)
            t.start()
            servers.append(server)
            threads.append(t)
            # 等前一个服务启动完成后再起下一个（导入服务依赖较重，约 30~60 秒）
            deadline = time.time() + 120
            while time.time() < deadline and not server.started:
                time.sleep(0.3)

        print(
            "\n全部服务已启动（首次请求会懒加载模型，稍等 2~3 秒）：\n"
            "  导入页  http://127.0.0.1:8010/import.html\n"
            "  对话页  http://127.0.0.1:8001/chat.html\n"
            "  图片访问 http://127.0.0.1:9000/<bucket>/<object>\n"
            "按 Ctrl+C 全部停止。\n",
            flush=True,
        )
        while True:
            for (name, port, _, _), t in zip(SERVICES, threads):
                if not t.is_alive():
                    print(f"[退出] {name} 线程已退出，正在停止其余服务...", flush=True)
                    return 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n正在停止服务...", flush=True)
        return 0
    finally:
        for server in servers:
            server.should_exit = True
        for t in threads:
            t.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
