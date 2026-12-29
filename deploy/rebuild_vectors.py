"""云端执行：用 DashScope 云端混合向量重建 Milvus Lite 演示数据。

必须在服务停止后运行（Milvus Lite 单进程文件锁）。
用法（在项目根目录，且已激活 .venv）：
    .venv/bin/python deploy/rebuild_vectors.py

输入：deploy/demo_chunks.json（本地 export_demo_chunks.py 导出的切片元数据）
输出：按 kb_id 重建 kb_chunks / kb_item_names 两张集合，并清理旧的无 kb_id 集合
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

from app.core.logger import logger
from app.lm.embedding_utils import generate_embeddings

load_dotenv(ROOT / ".env")

CHUNKS_COLLECTION = os.getenv("CHUNKS_COLLECTION", "kb_chunks")
ITEM_NAME_COLLECTION = os.getenv("ITEM_NAME_COLLECTION", "kb_item_names")
ENTITY_COLLECTION = os.getenv("ENTITY_NAME_COLLECTION", "kb_graph_entity_names")
DIM = int(os.getenv("DASHSCOPE_EMBEDDING_DIM", "1024"))
MILVUS_URI = os.getenv("MILVUS_URL", str(ROOT / "milvus_lite.db"))
CHUNKS_FILE = ROOT / "deploy" / "demo_chunks.json"
EMBED_BATCH = 5


def _index_params(client):
    params = client.prepare_index_params()
    params.add_index(
        field_name="dense_vector",
        index_name="dense_vector_index",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    params.add_index(
        field_name="sparse_vector",
        index_name="sparse_vector_index",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
    )
    return params


def _create_chunks_collection(client):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="kb_id", datatype=DataType.VARCHAR, max_length=128)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=DIM)
    client.create_collection(
        collection_name=CHUNKS_COLLECTION, schema=schema, index_params=_index_params(client)
    )


def _create_item_name_collection(client):
    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="kb_id", datatype=DataType.VARCHAR, max_length=64)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    client.create_collection(
        collection_name=ITEM_NAME_COLLECTION, schema=schema, index_params=_index_params(client)
    )


def main():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"缺少切片元数据文件：{CHUNKS_FILE}")
    rows = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if not rows:
        raise RuntimeError("demo_chunks.json 为空")

    logger.info(f"开始云端重建向量：{len(rows)} 条切片，dim={DIM}，uri={MILVUS_URI}")
    client = MilvusClient(uri=MILVUS_URI)
    for name in (CHUNKS_COLLECTION, ITEM_NAME_COLLECTION, ENTITY_COLLECTION):
        if client.has_collection(collection_name=name):
            client.drop_collection(collection_name=name)
            logger.info(f"已清理旧集合：{name}")

    _create_chunks_collection(client)
    _create_item_name_collection(client)

    chunk_data = []
    for i in range(0, len(rows), EMBED_BATCH):
        batch = rows[i:i + EMBED_BATCH]
        texts = [
            f"商品：{r.get('item_name') or ''}，介绍：{r.get('content') or ''}".strip("，介绍：")
            for r in batch
        ]
        emb = generate_embeddings(texts)
        for r, d, s in zip(batch, emb["dense"], emb["sparse"]):
            if len(d) != DIM:
                raise RuntimeError(f"云端向量维度不符：期望 {DIM}，实际 {len(d)}")
            chunk_data.append({
                "content": str(r.get("content") or ""),
                "title": str(r.get("title") or ""),
                "parent_title": str(r.get("parent_title") or ""),
                "part": int(r.get("part") or 0),
                "file_title": str(r.get("file_title") or ""),
                "item_name": str(r.get("item_name") or ""),
                "kb_id": str(r.get("kb_id") or ""),
                "dense_vector": d,
                "sparse_vector": s,
            })
        logger.info(f"切片向量化进度：{len(chunk_data)}/{len(rows)}")

    client.insert(collection_name=CHUNKS_COLLECTION, data=chunk_data)
    logger.success(f"已写入 {len(chunk_data)} 条切片 -> {CHUNKS_COLLECTION}")

    # 主体名集合：按 (kb_id, item_name, file_title) 去重生成向量
    seen = {}
    for r in rows:
        key = (r.get("kb_id") or "", r.get("item_name") or "", r.get("file_title") or "")
        if key[1] and key not in seen:
            seen[key] = r
    item_rows = list(seen.values())
    if item_rows:
        emb = generate_embeddings([r["item_name"] for r in item_rows])
        item_data = [
            {
                "file_title": str(r.get("file_title") or ""),
                "item_name": str(r.get("item_name") or ""),
                "kb_id": str(r.get("kb_id") or ""),
                "dense_vector": d,
                "sparse_vector": s,
            }
            for r, d, s in zip(item_rows, emb["dense"], emb["sparse"])
        ]
        client.insert(collection_name=ITEM_NAME_COLLECTION, data=item_data)
        logger.success(f"已写入 {len(item_data)} 条主体名 -> {ITEM_NAME_COLLECTION}")

    for name in (CHUNKS_COLLECTION, ITEM_NAME_COLLECTION):
        client.load_collection(collection_name=name)
        logger.info(f"{name} 统计：{client.get_collection_stats(name)}")


if __name__ == "__main__":
    main()
