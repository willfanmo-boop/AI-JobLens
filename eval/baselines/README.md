# 基线：旧的 Chroma top-k（不再重跑）

重构前的检索方案是 OpenAI `text-embedding-3-small` 加 Chroma top-k，对完整的 Job Description 做检索。Phase 4 已经删除了 Chroma 的代码、依赖和 `vector_db/` 数据目录，所以**这个基线以后不能再实际运行**。

- **结果**：保存在 [`eval/RESULTS.md`](../RESULTS.md) 的 Job Search 对比表里。
- **排序结果**：最后一次实际运行（2026-11-03）里，每条问题的 top-10 职位 id 冻结在 `chroma_topk_rankings.json`。这份数据取自 `eval/data/job_search_runs.json`，那次运行的分数在 `eval/data/job_search_table.md`。
- **回放**：`chroma_topk.py` 的 `FrozenBaseline` 按 `qid` 原样返回冻结的排序。`eval.run_job_search` 用它在表格里保留基线这一行（耗时一栏记为 `nan`），重跑之后 `eval.ragas_job_search` 也还能评估基线。`tests/test_frozen_baseline.py` 检查回放结果和那次运行的分数一致。

冻结的排序只对当前这份评估集（`eval/data/job_search.jsonl`）有效。如果重新生成评估集，基线就没有可比的数据了，需要用 `--no-baseline` 运行。
