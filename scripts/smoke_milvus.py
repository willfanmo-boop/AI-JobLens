"""Phase 0 smoke test: BGE-M3 -> Milvus -> hybrid search.

Uses throwaway collections (smoke_*) built with the real schemas, then drops them.
Run with storage up:   docker compose up -d && uv run python -m scripts.smoke_milvus
"""
# =============================================================================
# 中文说明：冒烟测试（Smoke Test）—— 验证 “BGE-M3 向量化 -> 写入 Milvus -> 混合检索”
#          这条链路端到端能跑通。
#
# 【什么是冒烟测试】
#   不追求覆盖所有情况，只用极少量数据快速确认“核心流程没坏”。
#   适合在改了环境（Docker、模型、Milvus 版本、schema）之后第一时间跑一下。
#
# 【做法】
#   1. 用和正式代码完全相同的 schema 创建两个临时集合（名字以 smoke_ 开头）；
#   2. 插入 3 条假职位 + 2 条假简历；
#   3. 跑若干条查询，检查排第一的结果是否符合预期（含过滤条件的情况）；
#   4. 无论成功失败，最后都删除临时集合，不污染正式数据。
#
# 【运行方式】（需要先启动 Milvus）
#   docker compose up -d && uv run python -m scripts.smoke_milvus
#   退出码 0 = 全部通过，1 = 有失败（可用于 CI 判断）
# =============================================================================
import logging
import sys
import time

from core.embedding import load_embedder_from_env
from core.retrieval_config import load_retrieval_config
from core.vectorstore.milvus import (
    create_job_collection,
    create_resume_collection,
    get_client,
    hybrid_search,
)

# 配置日志格式：只打印 “级别 消息”，例如 "INFO PASS ..."
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("smoke")

# 测试用的假职位数据：job_id -> (标题, 地点, 是否远程, 描述)
# 三个职位的技能领域刻意区分开（后端/运维、前端、数据分析），方便判断检索是否正确
JOBS = {
    "1": ("Backend Engineer", "Toronto, ON, Canada", True,
          "Build gRPC microservices in Go. Operate Kubernetes clusters and manage infra with Terraform."),
    "2": ("Frontend Developer", "Vancouver, BC, Canada", False,
          "Develop React and TypeScript user interfaces. Collaborate with designers on accessibility."),
    "3": ("Data Analyst", "Toronto, ON, Canada", False,
          "Write SQL queries, build Tableau dashboards and present insights to business stakeholders."),
}

# (query, expected top job_id, filter, filter_params)
# 测试用例：(查询文本, 期望排第一的 job_id, Milvus 过滤表达式, 过滤参数)
CASES = [
    # --- 纯语义检索：不加过滤，看能否找到最相关的职位 ---
    ("Kubernetes and Terraform experience", "1", None, None),   # 应命中后端职位
    ("jobs building web UIs with React", "2", None, None),      # 应命中前端职位
    ("SQL dashboard reporting role", "3", None, None),          # 应命中数据分析职位
    # Job Filter: data role excluded by is_remote, backend must win
    # --- 带过滤条件的检索 ---
    # 同样搜 SQL，但限定 is_remote == True。只有职位 1 是远程的，
    # 所以即使数据分析职位语义更相关，也必须被过滤掉，结果应该是 1。
    # {remote} 是参数占位符，由 filter_params 安全地填入（类似 SQL 的参数化查询，防注入）
    ("SQL dashboard reporting role", "1", "is_remote == {remote}", {"remote": True}),
    # 查询很宽泛，但过滤条件限定 “地点包含 Toronto 且标题以 Data 开头”，
    # 只有职位 3 满足（like 里的 % 是通配符）
    ("software role", "3", 'location like {loc} and title like {t}', {"loc": "%Toronto%", "t": "Data%"}),
]


def main() -> int:
    """执行冒烟测试，返回进程退出码：0 全部通过，1 有失败。"""
    # ---- 1. 加载 embedding 模型并计时 -------------------------------------------
    t0 = time.perf_counter()
    # 根据环境变量决定用哪个 embedding 模型/设备（CPU / GPU / Apple MPS）
    embedder = load_embedder_from_env()
    log.info("model load: %.1fs (device=%s)", time.perf_counter() - t0, getattr(embedder, "device", "?"))

    # ---- 2. 创建临时集合（先删旧的，防止上次异常退出残留） --------------------------
    client = get_client()
    job_col, resume_col = "smoke_job_postings", "smoke_resume_chunks"
    for name in (job_col, resume_col):
        if client.has_collection(name):
            client.drop_collection(name)
    # 用正式代码的建表函数，这样也顺便测试了 schema 定义本身是否正确
    create_job_collection(client, job_col)
    create_resume_collection(client, resume_col)

    # try/finally：无论中间是否出错，都保证最后删除临时集合
    try:
        # ---- 3. 向量化并检查向量形状 ---------------------------------------------
        texts = [f"Job Title: {t}\n{d}" for t, _, _, d in JOBS.values()]
        t0 = time.perf_counter()
        vecs = embedder.embed(texts)
        log.info("embed %d passages: %.2fs", len(texts), time.perf_counter() - t0)
        # BGE-M3 的稠密向量是 1024 维；稀疏向量应该非空（dict: token_id -> 权重）
        assert len(vecs[0].dense) == 1024 and vecs[0].sparse, "unexpected embedding shape"

        # ---- 4. 插入测试数据 -----------------------------------------------------
        # 职位：字段和正式 job_postings 集合一致，用不到的字段填 None
        client.insert(job_col, [
            {"job_id": jid, "dense": v.dense, "sparse": v.sparse, "text": text, "title": title,
             "company": None, "location": loc, "level": None, "is_remote": remote,
             "source": "smoke", "posted_at": int(time.time())}
            for (jid, (title, loc, remote, _)), v, text in zip(JOBS.items(), vecs, texts)
        ])
        # Resume schema: partition key + versioned resume_id round-trip
        # 简历：同一个用户 (owner_id="a:smoke") 有新旧两个版本的简历 r-old 和 r-new。
        # owner_id 是分区键（partition key），用于多用户数据隔离；
        # 这里测试的是：能否通过过滤只检索到“当前激活版本”的简历。
        client.insert(resume_col, [
            {"owner_id": "a:smoke", "resume_id": "r-old", "h1": "Skills", "h2": None, "h3": None,
             "text": texts[0], "dense": vecs[0].dense, "sparse": vecs[0].sparse},
            {"owner_id": "a:smoke", "resume_id": "r-new", "h1": "Skills", "h2": None, "h3": None,
             "text": texts[1], "dense": vecs[1].dense, "sparse": vecs[1].sparse},
        ])
        # 集合必须 load 进内存后才能检索
        client.load_collection(job_col)
        client.load_collection(resume_col)

        # ---- 5. 职位检索测试 -----------------------------------------------------
        # 使用 config 里 job_search 的正式权重（dense/sparse），测试的就是线上实际配置
        weights = load_retrieval_config()["job_search"].weights
        failures = 0
        for query, expected, flt, params in CASES:
            q = embedder.embed([query])[0]
            hits = hybrid_search(client, job_col, q, weights, limit=3,
                                 output_fields=["title", "location"], filter=flt, filter_params=params)
            # 取排名第一的 id，和期望值比较
            top = hits[0].id if hits else None
            ok = top == expected
            # 布尔值可以直接参与加法：not ok 为 True 时等于 +1
            failures += not ok
            # 打印每条用例的结果：PASS/FAIL、查询、过滤条件、前 3 名的 (id, 分数, 标题)
            log.info("%s %-40r filter=%-40s -> %s",
                     "PASS" if ok else "FAIL", query, flt,
                     [(h.id, round(h.score, 3), h.fields.get("title")) for h in hits])

        # ---- 6. 简历过滤测试 -----------------------------------------------------
        # 查询 "React"：语义上和 r-new（前端文本）最相关，但这里的重点是过滤——
        # 限定 owner_id 和 resume_id == "r-new" 后，结果里必须“只有” r-new，
        # 不能混入旧版本 r-old。
        q = embedder.embed(["React"])[0]
        hits = hybrid_search(client, resume_col, q, (0.7, 0.3), limit=5, output_fields=["resume_id"],
                             filter="owner_id == {o} and resume_id == {r}",
                             filter_params={"o": "a:smoke", "r": "r-new"})
        ok = [h.fields["resume_id"] for h in hits] == ["r-new"]
        failures += not ok
        log.info("%s resume filter by active resume_id -> %s", "PASS" if ok else "FAIL",
                 [h.fields for h in hits])
    finally:
        # ---- 7. 清理：删除临时集合 -----------------------------------------------
        client.drop_collection(job_col)
        client.drop_collection(resume_col)

    log.info("%s", "ALL PASSED" if not failures else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    # 把 main() 的返回值作为进程退出码，方便 shell / CI 判断测试是否通过
    sys.exit(main())
