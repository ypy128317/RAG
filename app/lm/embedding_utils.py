import json
import math
import os
import time
import urllib.error
import urllib.request

from app.core.logger import logger
from app.conf.embedding_config import embedding_config

# 后端模式：local=本地 BGE-M3（默认，保持原有行为）；cloud=DashScope 云端 text-embedding-v4
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()

# 云端默认配置（可通过 .env 覆盖）
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_HTTP_BASE_URL", "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
DASHSCOPE_EMBEDDING_MODEL = os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
DASHSCOPE_EMBEDDING_DIM = int(os.getenv("DASHSCOPE_EMBEDDING_DIM", "1024"))
CLOUD_EMBEDDING_BATCH_SIZE = 10  # DashScope text-embedding-v3/v4 单次最多 10 条
CLOUD_EMBEDDING_MAX_CHARS = 6000  # 保守截断，避免单条超过 8192 token 触发 400

# 模型单例对象，避免重复初始化
_bge_m3_ef = None


class _CloudEmbeddingFunction:
    """云端向量化占位对象：满足 node_bge_embedding.step_2_init_model 的单例校验，不加载本地权重。"""

    def __init__(self, model: str, dimension: int):
        self.model = model
        self.dimension = dimension
        self.backend = "dashscope-cloud"


def _get_dashscope_api_key() -> str:
    key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    if not key:
        raise ValueError("云端向量化需要配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
    return key


def _dashscope_post(path: str, payload: dict, timeout: int = 30, retries: int = 3) -> dict:
    """调用 DashScope 原生 API，带指数退避重试。"""
    url = f"{DASHSCOPE_BASE_URL}{path}"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {_get_dashscope_api_key()}",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"DashScope 请求失败（重试 {retries} 次）: {last_err}")


def _l2_normalize_sparse(sparse_items) -> dict:
    """DashScope 返回的稀疏向量未做 L2 归一化，这里归一化后转为 Milvus 需要的 {index: weight}。"""
    if not sparse_items:
        return {}
    weights = {int(item["index"]): float(item["value"]) for item in sparse_items}
    norm = math.sqrt(sum(v * v for v in weights.values()))
    if norm <= 0:
        return {}
    return {k: v / norm for k, v in weights.items()}


def _generate_embeddings_cloud(texts) -> dict:
    """通过 DashScope text-embedding-v4 生成稠密+稀疏混合向量，输出格式与本地 BGE-M3 完全一致。"""
    dense_all, sparse_all = [], []
    endpoint = "/services/embeddings/text-embedding/text-embedding"
    for i in range(0, len(texts), CLOUD_EMBEDDING_BATCH_SIZE):
        batch = [str(t or "")[:CLOUD_EMBEDDING_MAX_CHARS] for t in texts[i:i + CLOUD_EMBEDDING_BATCH_SIZE]]
        payload = {
            "model": DASHSCOPE_EMBEDDING_MODEL,
            "input": {"texts": batch},
            "parameters": {
                "dimension": DASHSCOPE_EMBEDDING_DIM,
                "output_type": "dense&sparse",
                "text_type": "document",
            },
        }
        resp = _dashscope_post(endpoint, payload)
        embeddings = (resp.get("output") or {}).get("embeddings") or []
        if len(embeddings) != len(batch):
            raise RuntimeError(f"DashScope 返回向量条数不符：期望 {len(batch)}，实际 {len(embeddings)}")
        for emb in embeddings:
            dense_all.append([float(x) for x in emb.get("embedding") or []])
            sparse_all.append(_l2_normalize_sparse(emb.get("sparse_embedding") or []))
        logger.debug(f"云端向量化批次完成：{i + len(batch)}/{len(texts)}")
    return {"dense": dense_all, "sparse": sparse_all}


def get_bge_m3_ef():
    """
    获取向量化模型单例对象。
    - local 模式：返回初始化完成的 BGEM3EmbeddingFunction 实例
    - cloud 模式：返回轻量占位对象，不加载本地权重
    """
    global _bge_m3_ef
    if _bge_m3_ef is not None:
        logger.debug("向量化模型单例已存在，直接返回实例")
        return _bge_m3_ef

    if EMBEDDING_BACKEND == "cloud":
        _get_dashscope_api_key()
        _bge_m3_ef = _CloudEmbeddingFunction(DASHSCOPE_EMBEDDING_MODEL, DASHSCOPE_EMBEDDING_DIM)
        logger.info(f"云端向量化已就绪：{DASHSCOPE_EMBEDDING_MODEL} (dim={DASHSCOPE_EMBEDDING_DIM}, dense&sparse)")
        return _bge_m3_ef

    model_name = embedding_config.bge_m3_path or "BAAI/bge-m3"
    device = embedding_config.bge_device or "cpu"
    use_fp16 = embedding_config.bge_fp16 or False

    logger.info(
        "开始初始化BGE-M3模型",
        extra={
            "model_name": model_name,
            "device": device,
            "use_fp16": use_fp16,
            "normalize_embeddings": True
        }
    )

    try:
        from pymilvus.model.hybrid import BGEM3EmbeddingFunction  # 仅本地模式加载（含 torch）
        _bge_m3_ef = BGEM3EmbeddingFunction(
            model_name=model_name,
            device=device,
            use_fp16=use_fp16,
            normalize_embeddings=True
        )
        logger.success("BGE-M3模型初始化成功，已开启原生L2归一化")
        return _bge_m3_ef
    except Exception as e:
        logger.error(f"BGE-M3模型初始化失败：{str(e)}", exc_info=True)
        raise


def generate_embeddings(texts):
    """
    为文本列表生成稠密+稀疏混合向量嵌入（L2 归一化）
    :param texts: 要生成嵌入的文本列表，单文本也需封装为列表
    :return: {"dense": [[float, ...], ...], "sparse": [{int: float}, ...]}
    """
    if not isinstance(texts, list) or len(texts) == 0:
        logger.warning("生成向量入参不合法，texts必须为非空列表")
        raise ValueError("参数texts必须是包含文本的非空列表")

    logger.info(f"开始为{len(texts)}条文本生成混合向量嵌入（backend={EMBEDDING_BACKEND}）")
    try:
        if EMBEDDING_BACKEND == "cloud":
            result = _generate_embeddings_cloud(texts)
            logger.success(f"{len(texts)}条文本云端向量生成完成")
            return result

        model = get_bge_m3_ef()
        embeddings = model.encode_documents(texts)
        logger.debug(f"模型编码完成，开始解析稀疏向量格式，共{len(texts)}条")

        processed_sparse = []
        for i in range(len(texts)):
            sparse_indices = embeddings["sparse"].indices[
                embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i + 1]
            ].tolist()
            sparse_data = embeddings["sparse"].data[
                embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i + 1]
            ].tolist()
            sparse_dict = {int(k): float(v) for k, v in zip(sparse_indices, sparse_data)}
            processed_sparse.append(sparse_dict)

        result = {
            "dense": [emb.tolist() for emb in embeddings["dense"]],
            "sparse": processed_sparse
        }
        logger.success(f"{len(texts)}条文本向量生成完成，格式已适配工业级使用")
        return result

    except Exception as e:
        logger.error(f"文本向量生成失败：{str(e)}", exc_info=True)
        raise
