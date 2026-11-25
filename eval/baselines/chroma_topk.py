"""Baseline: the pre-rebuild retrieval (OpenAI text-embedding-3-small + Chroma top-k
over full Job Descriptions), as the old core/agent.py chroma_job_retriever did it.

Phase 4 deleted Chroma and the `vector_db/` store, so this baseline can no longer be
re-run. Its top-10 rankings from the last live run (2026-11-03) are frozen in
chroma_topk_rankings.json and replayed here, so eval.run_job_search keeps the baseline
row and eval.ragas_job_search can still judge it. See README.md next to this file.
"""
# =============================================================================
# 中文说明：基线（Baseline）检索方案 —— 重构之前的老方案
#
# 老方案 = OpenAI text-embedding-3-small 向量 + Chroma 向量库，对「完整职位描述」
#          做相似度 top-k 检索。作用是在评测中当“对照组”。
#
# Phase 4 已经删除了 Chroma 和 vector_db/，这个基线不能再重新跑了。
# 最后一次实际运行（2026-11-03）的排序结果冻结在 chroma_topk_rankings.json 里，
# 这里按 qid 原样回放，评测表格和 Ragas 评估仍然能带上基线这一行。
# =============================================================================
import json
from pathlib import Path

RANKINGS = Path(__file__).resolve().parent / "chroma_topk_rankings.json"
CONFIG_LABEL = "baseline (OpenAI + Chroma top-k)"


class FrozenBaseline:
    def __init__(self, path: Path = RANKINGS):
        self._rankings: dict[str, list[int]] = json.loads(path.read_text())

    def search(self, qid: str) -> list[int]:
        """Recorded ranking (job ids, best first) for an Evaluation Set query."""
        return self._rankings[qid]
