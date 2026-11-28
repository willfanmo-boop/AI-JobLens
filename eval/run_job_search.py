"""Compare retrieval configurations on the Job Search Evaluation Set.

Metrics are deterministic (no LLM judge). Each query has one relevant job
(plus its cross-posted duplicates), so we report:
  Hit@5 / Hit@10: share of queries whose relevant job appears in the top k
  MRR@10:         mean of 1/rank of the first relevant job (0 if not in top 10)

Configurations:
  baseline      old pipeline: OpenAI embedding + Chroma top-k over full descriptions
                (replayed from rankings frozen before Phase 4 deleted Chroma)
  dense / sparse   one BGE-M3 leg only, over denoised Chunks (frozen eval_job_postings snapshot)
  hybrid d/s       WeightedRanker with dense weight d, sparse weight s
  raw-hybrid       best hybrid weights over FULL descriptions (ablation: does denoising help?)

    uv run python -m eval.run_job_search [--build-raw] [--no-baseline]
"""
# =============================================================================
# 中文说明：在「职位搜索评测集」上对比多种检索配置的效果
#
# 【评测指标】—— 全部是确定性计算，不用 LLM 打分（结果稳定、可复现、不花钱）
#   每条查询只有一个正确职位（外加它的重复帖），所以用以下指标：
#   - Hit@5  ：正确职位出现在前 5 名的查询占比（越高越好，0~1）
#   - Hit@10 ：正确职位出现在前 10 名的查询占比
#   - MRR@10 ：Mean Reciprocal Rank，平均倒数排名。
#              第 1 名得 1 分，第 2 名得 1/2，第 3 名得 1/3……前 10 名外得 0，再求平均。
#              它不只看“找没找到”，还看“排得多靠前”。
#   - ms/query：平均每条查询耗时（毫秒）
#
# 【参与对比的配置】
#   baseline     老方案：OpenAI 向量 + Chroma top-k，对完整描述检索（对照组）
#                Phase 4 删除 Chroma 后不能再实际运行，改为回放冻结的排序结果
#   dense only   只用 BGE-M3 的稠密向量（语义相似）检索去噪后的 Chunk
#   sparse only  只用 BGE-M3 的稀疏向量（类似关键词匹配）检索
#   hybrid d/s   稠密 + 稀疏混合检索，用 WeightedRanker 按权重 d/s 融合分数
#                会网格搜索 5 组权重，找出 MRR 最高的那组
#   raw-hybrid   消融实验：用最佳权重，但检索「未去噪」的完整描述，
#                用来回答“去噪这一步到底有没有帮助？”
#
# 【运行方式】（需要先 docker compose up -d 启动 Milvus）
#   uv run python -m eval.run_job_search [--build-raw] [--no-baseline] [--snapshot]
# =============================================================================
import argparse
import json
import time

from pymilvus import MilvusClient

from core.embedding import BGEM3Embedder, Embedding
from core.ingest.job_sections import split_units
from core.vectorstore.milvus import (
    JOB_COLLECTION,
    _DENSE_SEARCH_PARAM,     # 稠密向量检索参数：COSINE 相似度，HNSW 的 ef=128
    _SPARSE_SEARCH_PARAM,    # 稀疏向量检索参数：IP（内积）
    create_job_collection,
    get_client,
    hybrid_search,
)
from eval.baselines import chroma_topk
from eval.common import DATA_DIR, JOB_SEARCH_SET, RESULTS_MD, load_jobs, read_jsonl

# 消融实验用的 Milvus 集合名：里面存的是「未去噪」的完整职位描述
RAW_COLLECTION = "eval_job_postings_raw"
# Frozen copy of job_postings at Evaluation Set creation time: the live collection
# loses Expired Job Postings after every scrape, which would break the set's job ids.
# 评测专用的「冻结快照」集合：
#   线上的 job_postings 集合每次爬虫后都会删掉过期职位，
#   如果直接在线上集合上评测，评测集里的“正确答案” id 可能已经不存在了，分数会莫名下降。
#   所以在生成评测集时复制一份快照，之后评测都在快照上跑，保证结果可比。
SNAPSHOT_COLLECTION = "eval_job_postings"
# 混合检索的权重网格：(dense 权重, sparse 权重)，每组都会跑一遍
GRID = [(0.3, 0.7), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3)]
# 每次检索取前 K 个结果（对应 Hit@10 / MRR@10 里的 10）
K = 10


def _single_leg(client: MilvusClient, collection: str, q: Embedding, leg: str, k: int) -> list[int]:
    """只用一条“腿”检索：leg="dense" 用稠密向量，否则用稀疏向量。
    返回按得分排序的前 k 个职位 id。"""
    # 根据 leg 选择用哪个查询向量和对应的检索参数
    data, param = ([q.dense], _DENSE_SEARCH_PARAM) if leg == "dense" else ([q.sparse], _SPARSE_SEARCH_PARAM)
    # anns_field=leg：在集合里名为 "dense" 或 "sparse" 的向量字段上做近似最近邻搜索
    res = client.search(collection, data=data, anns_field=leg, search_params=param, limit=k)
    # res[0]：因为只传了一个查询向量，所以取第一个查询的结果
    return [int(h.id) for h in res[0]]


def _hybrid(client, collection, q, w, k) -> list[int]:
    """混合检索：稠密 + 稀疏两路分别检索，再按权重 w=(dense, sparse) 融合排序。
    output_fields=[]：只要 id，不取其它字段，减少传输开销。"""
    return [int(h.id) for h in hybrid_search(client, collection, q, w, limit=k, output_fields=[])]


def build_raw_collection(client: MilvusClient, embedder: BGEM3Embedder) -> None:
    """Same schema, but each Chunk is the full cleaned description (no denoising)."""
    # 中文：构建消融实验用的集合。schema 和正式集合一样，
    # 但每条记录的文本是“完整的清洗后描述”，而不是去噪后只保留关键部分的 Chunk。

    # 如果已存在就先删掉重建，保证数据是最新的
    if client.has_collection(RAW_COLLECTION):
        client.drop_collection(RAW_COLLECTION)
    create_job_collection(client, RAW_COLLECTION)
    df = load_jobs()
    rows = []
    # 每 16 个职位一批做向量化（BGE-M3 模型较大，分批可以控制内存/显存占用）
    for start in range(0, len(df), 16):
        part = df.iloc[start:start + 16]
        # 拼接文本格式与正式流水线保持一致：标题 + 公司 + 描述（split_units 只做基础清洗和分行）
        texts = [f"Job Title: {r.title}\nCompany: {r.company or ''}\n\n" + "\n".join(split_units(r.description))
                 for r in part.itertuples()]
        for r, t, e in zip(part.itertuples(), texts, embedder.embed(texts)):
            rows.append({"job_id": str(r.id), "dense": e.dense, "sparse": e.sparse,
                         # Milvus VARCHAR 字段有长度上限，这里按 UTF-8 字节截断到 65000，
                         # errors="ignore" 防止把一个多字节字符截成半个导致解码报错
                         "text": t.encode()[:65000].decode(errors="ignore"), "title": r.title[:1000],
                         # 下面这些过滤用的元数据字段评测里用不到，填空值即可
                         "company": None, "location": None, "level": None, "is_remote": None,
                         "source": None, "posted_at": 0})
        print(f"  raw collection: embedded {len(rows)}/{len(df)}")
    client.insert(RAW_COLLECTION, rows)
    # Milvus 的集合必须 load 到内存后才能被检索
    client.load_collection(RAW_COLLECTION)


def build_snapshot(client: MilvusClient) -> None:
    """Copy job_postings (vectors included, no re-embedding) into the frozen eval collection."""
    # 中文：把线上 job_postings 集合整个复制到评测快照集合里。
    # 连同向量一起复制，不需要重新跑 embedding 模型，所以很快。
    if client.has_collection(SNAPSHOT_COLLECTION):
        client.drop_collection(SNAPSHOT_COLLECTION)
    create_job_collection(client, SNAPSHOT_COLLECTION)
    # query_iterator：分批遍历整个集合（每批 200 条），避免一次性把所有数据读进内存
    # filter="" 表示不过滤；output_fields=["*"] 表示取出所有字段（包括向量）
    it = client.query_iterator(JOB_COLLECTION, filter="", output_fields=["*"], batch_size=200)
    total = 0
    # 海象运算符 :=  ——  取下一批赋值给 batch，batch 为空列表时循环结束
    while batch := it.next():
        client.insert(SNAPSHOT_COLLECTION, batch)
        total += len(batch)
    it.close()
    client.load_collection(SNAPSHOT_COLLECTION)
    print(f"  snapshot: copied {total} Job Postings into {SNAPSHOT_COLLECTION}")


def score(ranked: list[int], relevant: set[int]) -> tuple[int, int, float]:
    """给单条查询打分。
    ranked：检索返回的职位 id（按排名）；relevant：正确答案 id 集合。
    返回 (是否命中前5, 是否命中前10, 倒数排名) —— 前两个是 0/1，便于后面累加求平均。"""
    # 找到前 K 个结果里第一个正确答案的排名（从 1 开始计）；找不到则为 None
    rank = next((i + 1 for i, j in enumerate(ranked[:K]) if j in relevant), None)
    # Hit@5：排名存在且 <= 5；Hit@10：排名存在（已限定在前 K=10 内）；RR：1/排名 或 0
    return int(rank is not None and rank <= 5), int(rank is not None), (1 / rank if rank else 0.0)


def main(build_raw: bool, baseline: bool, snapshot: bool) -> None:
    # ---- 1. 准备：读评测集、连接 Milvus、准备快照集合 ----------------------------
    queries = read_jsonl(JOB_SEARCH_SET)
    client = get_client()
    # 显式要求重建（--snapshot），或者快照还不存在时，才复制线上集合
    # 注意：只有“重新生成评测集”时才应该 --snapshot，否则会让旧评测集的 id 对不上
    if snapshot or not client.has_collection(SNAPSHOT_COLLECTION):
        build_snapshot(client)
    client.load_collection(SNAPSHOT_COLLECTION)
    embedder = BGEM3Embedder()
    if build_raw:
        build_raw_collection(client, embedder)

    # ---- 2. 预先把所有查询向量化 -------------------------------------------------
    # 一次性批量 embed 所有查询，得到 qid -> Embedding 的字典。
    # 这样后面每个配置都复用同一份向量，计时只反映检索耗时，不含模型推理耗时。
    q_emb = dict(zip([q["qid"] for q in queries], embedder.embed([q["query"] for q in queries])))

    # ---- 3. 注册要对比的各个检索配置 ---------------------------------------------
    # systems：配置名 -> 检索函数（输入一条查询 dict，输出排序后的职位 id 列表）
    systems: dict[str, callable] = {}
    if baseline:
        # 老方案已经不能实际运行，按 qid 回放冻结的排序结果（ms/query 只反映读字典的耗时）
        frozen = chroma_topk.FrozenBaseline()
        systems[chroma_topk.CONFIG_LABEL] = lambda q: frozen.search(q["qid"])
    systems["dense only"] = lambda q: _single_leg(client, SNAPSHOT_COLLECTION, q_emb[q["qid"]], "dense", K)
    systems["sparse only"] = lambda q: _single_leg(client, SNAPSHOT_COLLECTION, q_emb[q["qid"]], "sparse", K)
    for w in GRID:
        # 注意这里的“双层 lambda”写法 (lambda w: lambda q: ...)(w)：
        # Python 的闭包是“延迟绑定”的，如果直接写 lambda q: _hybrid(..., w, ...)，
        # 循环结束后所有 lambda 里的 w 都会变成最后一个值 (0.7, 0.3)。
        # 外层 lambda 立刻以当前 w 调用一次，把这一轮的 w 固定下来。
        systems[f"hybrid {w[0]}/{w[1]}"] = (lambda w: lambda q: _hybrid(client, SNAPSHOT_COLLECTION, q_emb[q["qid"]], w, K))(w)

    # ---- 4. 逐个配置跑完整个评测集并计算指标 --------------------------------------
    # results：配置名 -> (Hit@5, Hit@10, MRR@10, 平均毫秒)
    # per_query：qid -> {配置名: 排序结果}，保存下来方便事后逐条分析 bad case
    results, per_query = {}, {}
    for name, fn in systems.items():
        t0 = time.perf_counter()
        hits5 = hits10 = 0
        mrr = 0.0
        for q in queries:
            ranked = fn(q)
            h5, h10, rr = score(ranked, set(q["relevant_job_ids"]))
            hits5, hits10, mrr = hits5 + h5, hits10 + h10, mrr + rr
            per_query.setdefault(q["qid"], {})[name] = ranked
        n = len(queries)
        # 累加值除以查询数得到平均值；耗时换算成“每条查询多少毫秒”
        ms = (time.perf_counter() - t0) / n * 1000
        # 回放的基线没有真实检索耗时，记为 NaN（历史耗时见 eval/RESULTS.md）
        results[name] = (hits5 / n, hits10 / n, mrr / n, float("nan") if name == chroma_topk.CONFIG_LABEL else ms)

    # ---- 5. 消融实验：最佳混合权重 + 未去噪数据 -----------------------------------
    # 在所有 hybrid 配置里选 MRR（results[k][2]）最高的那个
    best_hybrid = max((k for k in results if k.startswith("hybrid")), key=lambda k: results[k][2])
    # 只有 raw 集合存在（之前用 --build-raw 建过）时才跑
    if client.has_collection(RAW_COLLECTION):
        # 从名字 "hybrid 0.6/0.4" 里解析出权重元组 (0.6, 0.4)
        w = tuple(float(x) for x in best_hybrid.split()[1].split("/"))
        name = f"raw-hybrid {w[0]}/{w[1]} (no denoising)"
        client.load_collection(RAW_COLLECTION)
        hits5 = hits10 = 0
        mrr = 0.0
        for q in queries:
            ranked = _hybrid(client, RAW_COLLECTION, q_emb[q["qid"]], w, K)
            per_query[q["qid"]][name] = ranked
            h5, h10, rr = score(ranked, set(q["relevant_job_ids"]))
            hits5, hits10, mrr = hits5 + h5, hits10 + h10, mrr + rr
        n = len(queries)
        # 消融实验不关心速度，耗时记为 NaN（表格里显示为 nan）
        results[name] = (hits5 / n, hits10 / n, mrr / n, float("nan"))

    # ---- 6. 输出结果 -------------------------------------------------------------
    # 生成 Markdown 表格，最佳混合配置后面加 “← best hybrid” 标记
    table = ["| Configuration | Hit@5 | Hit@10 | MRR@10 | ms/query |", "|---|---|---|---|---|"]
    for name, (h5, h10, mrr, ms) in results.items():
        mark = " **← best hybrid**" if name == best_hybrid else ""
        table.append(f"| {name}{mark} | {h5:.2f} | {h10:.2f} | {mrr:.3f} | {ms:.0f} |")
    # f"{K=}" 是 Python 3.8+ 的调试写法，会输出 "K=10"
    report = f"Job Search Evaluation Set: {len(queries)} queries, {K=}\n\n" + "\n".join(table)
    print(report)
    # 保存逐条查询的排序结果（用于分析哪些查询失败了）和汇总表格
    (DATA_DIR / "job_search_runs.json").write_text(json.dumps(per_query, indent=1))
    (DATA_DIR / "job_search_table.md").write_text(report + "\n")
    print(f"\nper-query rankings -> {DATA_DIR / 'job_search_runs.json'}; paste the table into {RESULTS_MD}")


if __name__ == "__main__":
    # 命令行参数：
    #   --build-raw    （重新）构建未去噪的消融实验集合（要跑 embedding，比较慢）
    #   --no-baseline  不回放老的 Chroma 基线
    #   --snapshot     重新复制线上集合到评测快照（只在重新生成评测集时使用）
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-raw", action="store_true", help="(re)build the no-denoising ablation collection")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--snapshot", action="store_true",
                    help="re-copy job_postings into the frozen eval collection (only when regenerating the set)")
    a = ap.parse_args()
    main(a.build_raw, not a.no_baseline, a.snapshot)
