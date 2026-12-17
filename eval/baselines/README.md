# 基线：旧的 Chroma top-k（不再重跑）

重构前的检索方案是 OpenAI `text-embedding-3-small` 加 Chroma top-k，对完整的 Job Description 做检索。Phase 4 已经删除了 Chroma 的代码、依赖和 `vector_db/` 数据目录，所以**这个基线以后不能再实际运行**。

- **结果**：保存在 [`eval/RESULTS.md`](../RESULTS.md) 的 Job Search 对比表里。
- **排序结果**：最后一次实际运行（2026-11-03）里，每条问题的 top-10 职位 id 冻结在 `chroma_topk_rankings.json`。这份数据取自 `eval/data/job_search_runs.json`，那次运行的分数在 `eval/data/job_search_table.md`。
- **回放**：`chroma_topk.py` 的 `FrozenBaseline` 按 `qid` 原样返回冻结的排序。`eval.run_job_search` 用它在表格里保留基线这一行（耗时一栏记为 `nan`），重跑之后 `eval.ragas_job_search` 也还能评估基线。`tests/test_frozen_baseline.py` 检查回放结果和那次运行的分数一致。

冻结的排序只对当前这份评估集（`eval/data/job_search.jsonl`）有效。如果重新生成评估集，基线就没有可比的数据了，需要用 `--no-baseline` 运行。

# 基线：单 Intent 分类器（Tasks 之前）

`single_intent_classifier.py` 冻结了 ADR 0005 之前的分类器：每条消息只给出一个 Intent。prompt 和输出结构取自提交 `dc98a18^`，没有改动；只改了 transcript，使它能读取 Tasks 之后保存的回合记录（取第一个 Task）。它返回只含一个 Task 的 `MessageDecision`，这样和当前分类器用同一套打分函数。

它只在 `eval.run_compound_messages` 里作为回归门槛使用：拆分成多个 Task 之后，单 Task 消息的 Intent 准确率不能比这个基线低（#14）。它要调用 OpenAI，所以和 Chroma 基线不同，可以实际重跑。
