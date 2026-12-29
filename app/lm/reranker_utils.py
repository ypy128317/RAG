import json
import os
import time
import urllib.error
import urllib.request

from app.conf.reranker_config import reranker_config
from app.core.logger import logger

# 后端模式：local=本地 FlagReranker（默认）；cloud=DashScope 云端 qwen3-rerank
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "local").strip().lower()

DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_HTTP_BASE_URL", "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
DASHSCOPE_RERANK_MODEL = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")
CLOUD_RERANK_MAX_DOCS = 100  # 单次请求文档数，远小于 qwen3-rerank 上限 500
CLOUD_RERANK_MAX_CHARS = 6000  # 保守截断，避免单条超过 4000 token 触发 400

_reranker_model = None


class _CloudReranker:
    """云端精排封装：保持与 FlagReranker.compute_score 完全一致的调用接口。"""

    def __init__(self, model: str):
        self.model = model
        self.backend = "dashscope-cloud"

    @staticmethod
    def _api_key() -> str:
        key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if not key:
            raise ValueError("云端精排需要配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
        return key

    def _post(self, payload: dict, timeout: int = 30, retries: int = 3) -> dict:
        url = f"{DASHSCOPE_BASE_URL}/services/rerank/text-rerank/text-rerank"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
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
        raise RuntimeError(f"DashScope Rerank 请求失败（重试 {retries} 次）: {last_err}")

    def compute_score(self, sentence_pairs):
        """
        :param sentence_pairs: [[query, passage], ...]，与 FlagReranker 一致
        :return: 与输入等长的相关性分数列表（分数越高越相关）
        """
        if not sentence_pairs:
            return []
        query = str(sentence_pairs[0][0] or "")[:CLOUD_RERANK_MAX_CHARS]
        docs = [str(pair[1] or "")[:CLOUD_RERANK_MAX_CHARS] for pair in sentence_pairs]
        scores = [0.0] * len(docs)

        for i in range(0, len(docs), CLOUD_RERANK_MAX_DOCS):
            batch = docs[i:i + CLOUD_RERANK_MAX_DOCS]
            payload = {
                "model": self.model,
                "input": {"query": query, "documents": batch},
                "parameters": {"return_documents": False},
            }
            resp = self._post(payload)
            results = (resp.get("output") or {}).get("results") or []
            for item in results:
                idx = int(item.get("index", -1))
                if 0 <= idx < len(batch):
                    scores[i + idx] = float(item.get("relevance_score") or 0.0)
        return scores


def get_reranker_model():
    """获取重排序模型单例：local 返回 FlagReranker，cloud 返回 _CloudReranker。"""
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model

    if RERANK_BACKEND == "cloud":
        _CloudReranker._api_key()
        _reranker_model = _CloudReranker(DASHSCOPE_RERANK_MODEL)
        logger.info(f"云端精排已就绪：{DASHSCOPE_RERANK_MODEL}")
        return _reranker_model

    from FlagEmbedding import FlagReranker  # 仅本地模式加载（含 torch）
    _reranker_model = FlagReranker(
        model_name_or_path=reranker_config.bge_reranker_large,
        device=reranker_config.bge_reranker_device,
        use_fp16=reranker_config.bge_reranker_fp16
    )
    return _reranker_model
