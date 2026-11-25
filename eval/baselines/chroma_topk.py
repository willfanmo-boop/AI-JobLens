"""Baseline: the pre-rebuild retrieval (OpenAI text-embedding-3-small + Chroma top-k
over full Job Descriptions), exactly as core/agent.py's chroma_job_retriever did.

Requires the old `vector_db/` Chroma store. After Phase 4 deletes it, this baseline
can no longer be re-run; its numbers stay recorded in eval/RESULTS.md.
"""
# =============================================================================
# 中文说明：基线（Baseline）检索方案 —— 重构之前的老方案
#
# 老方案 = OpenAI text-embedding-3-small 向量 + Chroma 向量库，对「完整职位描述」
#          做相似度 top-k 检索（和原来 core/agent.py 里 chroma_job_retriever 的做法一致）。
#
# 作用：在评测中作为“对照组”，用来证明新方案（BGE-M3 + Milvus 混合检索）确实更好。
#
# 注意：依赖项目根目录下老的 vector_db/ Chroma 数据。重构 Phase 4 删除它之后，
#      这个基线就跑不了了（运行评测时加 --no-baseline 跳过），
#      它的历史分数已经记录在 eval/RESULTS.md 里。
# =============================================================================
from pathlib import Path

# 老的 Chroma 数据目录：本文件往上两级（eval/baselines -> eval -> 项目根）下的 vector_db/
_VECTOR_DB = Path(__file__).resolve().parents[2] / "vector_db"


class ChromaBaseline:
    def __init__(self, url_to_job_id: dict[str, int]):
        """
        url_to_job_id：职位 URL -> 数据库职位 id 的映射。
        为什么需要它：老的 Chroma 库里只存了职位的 url（在 metadata 里），没有存数据库 id；
        而评测集的正确答案是用数据库 id 表示的，所以要靠 URL 把两边对应起来。
        """
        # 在函数内部 import：只有真正要跑基线时才加载 langchain_chroma 等依赖
        from langchain_chroma import Chroma
        from langchain_openai import OpenAIEmbeddings

        # 打开已经持久化在磁盘上的 Chroma 集合 "job"，
        # 查询时用同一个 OpenAI 模型把查询文本转成向量
        self._store = Chroma(
            collection_name="job",
            embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=str(_VECTOR_DB),
        )
        self._url_to_job_id = url_to_job_id

    def search(self, query: str, k: int) -> list[int]:
        """检索与 query 最相似的 k 个职位，返回按相似度排序的职位 id 列表。"""
        docs = self._store.similarity_search(query, k=k)
        # 把每个结果的 url 转成数据库 id。
        # 如果某个 url 在当前数据库里已经不存在（职位过期被删了），就直接丢弃，
        # 所以返回的列表长度可能小于 k。
        return [self._url_to_job_id[d.metadata["url"]] for d in docs if d.metadata.get("url") in self._url_to_job_id]
