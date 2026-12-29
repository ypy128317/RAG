"""本地执行：从 Milvus Lite 只读导出演示切片元数据（不含向量），供云端重建向量使用。

用法（在项目根目录）：
    .venv/Scripts/python.exe deploy/export_demo_chunks.py
输出：
    deploy/demo_chunks.json  —— 每条含 content/title/parent_title/part/file_title/item_name/kb_id
"""
import json
import os
import sqlite3
from pathlib import Path

from pymilvus import MilvusClient

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "tenant.db"
MILVUS_URI = os.getenv("MILVUS_URL", str(ROOT / "milvus_lite.db"))
OUT_PATH = ROOT / "deploy" / "demo_chunks.json"

FIELDS = ["content", "title", "parent_title", "part", "file_title", "item_name", "kb_id"]


def main():
    conn = sqlite3.connect(str(DB_PATH))
    kb_ids = [r[0] for r in conn.execute("SELECT id FROM kb")]
    conn.close()
    if not kb_ids:
        raise RuntimeError("tenant.db 中没有知识库，无法导出演示数据")

    client = MilvusClient(uri=MILVUS_URI)
    collection = os.getenv("CHUNKS_COLLECTION", "kb_chunks")
    client.load_collection(collection_name=collection)
    quoted = ", ".join(f'"{k}"' for k in kb_ids)
    rows = client.query(
        collection_name=collection,
        filter=f"kb_id in [{quoted}]",
        output_fields=FIELDS,
        limit=10000,
    )
    clean = []
    for row in rows:
        item = {k: row.get(k) for k in FIELDS}
        item["part"] = int(item.get("part") or 0)
        for k in ("content", "title", "parent_title", "file_title", "item_name", "kb_id"):
            item[k] = str(item.get(k) or "")
        clean.append(item)
    OUT_PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已导出 {len(clean)} 条切片元数据 -> {OUT_PATH}")
    print("分布：", {kb: sum(1 for r in clean if r["kb_id"] == kb) for kb in kb_ids})


if __name__ == "__main__":
    main()
