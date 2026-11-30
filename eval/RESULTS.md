# 检索评估结果

## Job Search（2026-11-03）

**评估集**：`eval/data/job_search.jsonl`，共 50 条问题，由 gpt-4o-mini 根据**原始的** Job Description 生成，并要求用求职者的口吻改写。每条问题的正确答案是它对应的源职位；如果有标题和公司都相同的职位（跨平台重复发布），也一并算作正确。
**职位库**：797 个 Job Posting，评估跑在冻结的快照 `eval_job_postings` 上。
**指标**：Hit@k 表示正确职位出现在前 k 条结果里的问题占比；MRR@10 是正确职位排名倒数的平均值，排在前 10 之外记为 0。

| Configuration | Hit@5 | Hit@10 | MRR@10 | ms/query |
|---|---|---|---|---|
| baseline（OpenAI 3-small + Chroma top-k，完整描述） | 0.54 | 0.58 | 0.439 | 319 |
| 只用 dense（BGE-M3，去噪后的 Chunk） | 0.86 | 0.94 | 0.698 | 3 |
| 只用 sparse（BGE-M3，去噪后的 Chunk） | 0.80 | 0.90 | 0.717 | 3 |
| hybrid 0.3/0.7 | 0.94 | 0.96 | 0.776 | 4 |
| hybrid 0.4/0.6 | 0.94 | 0.94 | 0.798 | 3 |
| hybrid 0.5/0.5 | 0.94 | 0.94 | 0.813 | 3 |
| **hybrid 0.6/0.4（已选用）** | **0.94** | **0.94** | **0.822** | 3 |
| hybrid 0.7/0.3 | 0.94 | 0.94 | 0.793 | 4 |
| hybrid 0.6/0.4，**不去噪**（完整描述） | 0.90 | 0.92 | 0.792 | – |

baseline 的耗时包含调用 OpenAI embedding API 的网络往返，BGE-M3 是在本地 MPS 上算的，所以两者不可直接比较。

**配对 bootstrap 检验**（MRR 差值，5000 次重采样，95% 置信区间）

| 对比 | 差值 | 95% 置信区间 |
|---|---|---|
| hybrid 0.6/0.4 vs baseline | +0.383 | [0.269, 0.500] |
| hybrid 0.6/0.4 vs 只用 dense | +0.124 | [0.062, 0.197] |
| hybrid 0.6/0.4 vs 只用 sparse | +0.105 | [0.020, 0.197] |
| hybrid 0.6/0.4 vs hybrid 0.4/0.6 | +0.023 | [−0.022, 0.075] |
| hybrid 0.6/0.4 vs hybrid 0.5/0.5 | +0.008 | [−0.005, 0.030] |

### 结论

1. **新方案明显优于旧方案**：MRR 从 0.44 提升到 0.82，Hit@10 从 0.58 提升到 0.94。
2. **hybrid 显著优于单独用任何一路**。dense 和 sparse 各自错过的职位不一样，融合之后起到了互补作用。
3. **权重在 0.4/0.6 到 0.6/0.4 之间几乎没有差别**，50 条问题区分不出来。选 0.6/0.4 只是因为它的点估计最好；Phase 0 凭经验设的初始值 0.4/0.6 偏向 sparse，同样落在这个区间里。
4. **去噪有帮助，但贡献不大**：在同样的 0.6/0.4 权重下，MRR 是 0.822 对 0.792。提升主要来自换成 BGE-M3 和使用 hybrid。去噪的另一个好处是让 Chunk 平均缩短了约一半，后面交给 LLM 的上下文也更干净。

### 局限

- 每条问题只标了一个正确职位，库里其他同样合适的职位被检索出来时会被算作错误。所以这些数字**只适合用来比较不同配置**，不能当作真实的准确率。
- 问题是 LLM 生成的，生成时允许保留技术名词，这会让 sparse 一路略占便宜。
- 那 10 条（约 20%）用于人工抽查的问题（`eval/data/job_search_review.md`）**还没有审核**。审完删掉不合格的问题后，需要重跑 `uv run python -m eval.run_job_search`。
- baseline 同时混合了三个变量：embedding 模型、是否去噪、是否用 hybrid。各自的贡献要看上面单独拆开的那几行。

### 复现

```
uv run python -m eval.run_job_search              # 在冻结快照上运行（baseline 回放冻结的排序，见 eval/baselines/README.md）
uv run python -m eval.run_job_search --no-baseline
uv run python -m eval.run_job_search --build-raw  # 重建"不去噪"的对照 collection
```

## Job Search：Ragas 评估（2026-11-03）

上面的 Hit/MRR 只认"出题的那条职位"。Ragas 改用 LLM 当裁判，判断检索结果和问题、和目标职位的内容对不对得上，所以内容相近的其他职位也能拿到部分分。

**设置**
- 50 条问题和每个配置的排序结果都和上面一样（`eval/data/job_search_runs.json`），只取前 5 条，也就是聊天时真正交给 LLM 的数量。
- 各配置检索到的 job id 统一换成冻结快照里同一份去噪 Chunk 文本。这样裁判比较的是排序本身，而不是文本格式。
- **回答**：faithfulness 和 answer_correctness 需要有一个回答。所以每个"问题 × 配置"都会用 gpt-4o-mini（temperature 0）根据前 5 条结果生成一段推荐回答，用来模拟聊天的最后一步（prompt 见 `ANSWER_PROMPT`）。
- **参考回答**：用同一个 prompt，但只给出题那条职位的 Chunk，相当于"检索完全正确时助手会怎么回答"（`eval/data/ragas_reference_answers.json`）。
- 裁判：gpt-4o-mini（`ragas.metrics.collections`，ragas 0.4.3）。answer_correctness 里的语义相似度部分用的是 text-embedding-3-small。2250 次打分中有 2 次失败，记为 NaN，计算均值时排除。

**指标**

| 指标 | 衡量什么 | 需要什么 |
|---|---|---|
| context_relevance | 这 5 条结果和用户的问题相关吗 | 只需要问题 |
| context_precision | 逐条判断每个结果对得到参考职位有没有用，排名越靠前权重越高 | 参考职位 Chunk |
| context_recall | 参考职位里的信息点，有多大比例能在前 5 条中找到 | 参考职位 Chunk |
| faithfulness | 回答里的说法，有多大比例能在前 5 条中找到依据，也就是幻觉检查 | 回答 + 前 5 条 |
| answer_correctness | 回答和参考回答一致到什么程度（0.75 × 事实 F1 + 0.25 × 语义相似度） | 回答 + 参考回答 |

| Configuration | context_relevance | context_precision | context_recall | faithfulness | answer_correctness |
|---|---|---|---|---|---|
| baseline (OpenAI + Chroma top-k) | 0.960 | 0.733 | 0.634 | 0.838 | 0.612 |
| dense only | 0.975 | 0.809 | 0.772 | 0.865 | 0.708 |
| sparse only | 0.970 | 0.837 | 0.801 | 0.861 | 0.688 |
| hybrid 0.3/0.7 | 0.970 | 0.862 | 0.882 | 0.901 | 0.692 |
| hybrid 0.4/0.6 | 0.970 | 0.864 | 0.899 | 0.873 | 0.707 |
| hybrid 0.5/0.5 | 0.970 | 0.882 | 0.886 | 0.861 | 0.704 |
| hybrid 0.6/0.4 | 0.975 | 0.864 | 0.890 | 0.880 | 0.733 |
| hybrid 0.7/0.3 | 0.980 | 0.865 | 0.895 | 0.878 | 0.732 |
| raw-hybrid 0.6/0.4 (no denoising) | 0.980 | 0.854 | 0.861 | 0.846 | 0.715 |

hybrid 0.6/0.4 减去其他配置的差值，配对 bootstrap，格式为均值 [95% CI]：

| vs | context_relevance | context_precision | context_recall | faithfulness | answer_correctness |
|---|---|---|---|---|---|
| baseline (OpenAI + Chroma top-k) | +0.015 [-0.015, +0.045] | +0.130 [+0.059, +0.213] | +0.261 [+0.144, +0.384] | +0.042 [-0.008, +0.090] | +0.121 [+0.066, +0.174] |
| dense only | +0.000 [-0.030, +0.020] | +0.055 [+0.014, +0.104] | +0.118 [+0.035, +0.211] | +0.015 [-0.027, +0.054] | +0.025 [-0.031, +0.082] |
| sparse only | +0.005 [-0.010, +0.025] | +0.027 [-0.032, +0.089] | +0.090 [+0.017, +0.178] | +0.019 [-0.028, +0.066] | +0.045 [-0.007, +0.098] |
| hybrid 0.3/0.7 | +0.005 [+0.000, +0.015] | +0.002 [-0.026, +0.031] | +0.010 [-0.022, +0.041] | -0.022 [-0.061, +0.017] | +0.040 [-0.014, +0.095] |
| hybrid 0.4/0.6 | +0.005 [+0.000, +0.015] | +0.000 [-0.026, +0.028] | -0.007 [-0.030, +0.009] | +0.007 [-0.022, +0.038] | +0.026 [-0.014, +0.067] |
| hybrid 0.5/0.5 | +0.005 [+0.000, +0.015] | -0.018 [-0.033, -0.003] | +0.004 [-0.021, +0.033] | +0.019 [-0.007, +0.050] | +0.029 [+0.001, +0.061] |
| hybrid 0.7/0.3 | -0.005 [-0.015, +0.000] | -0.002 [-0.016, +0.013] | -0.003 [-0.039, +0.030] | +0.002 [-0.035, +0.033] | +0.001 [-0.034, +0.038] |
| raw-hybrid 0.6/0.4 (no denoising) | -0.005 [-0.035, +0.025] | +0.009 [-0.049, +0.062] | +0.025 [-0.037, +0.100] | +0.034 [-0.011, +0.075] | +0.018 [-0.038, +0.077] |

### 结论

1. **新方案 vs 旧方案**：检索三项指标里，precision 和 recall 显著提升，recall 从 0.63 到 0.89。回答质量 answer_correctness 也显著提升，从 0.61 到 0.73。faithfulness 从 0.84 到 0.88，有提升趋势但还不显著。
2. **hybrid vs 只用一路**：在检索指标（precision/recall）上显著更好。但到了回答层面（faithfulness/correctness），优势缩小到不显著。原因是生成回答的 LLM 会自己挑出相关职位，排序上的小差距被它抹平了一部分。
3. **权重**：0.3/0.7 到 0.7/0.3 之间，各指标基本区分不开。唯一显著的差异是 0.5/0.5 的 precision 略高于 0.6/0.4，而 answer_correctness 又略低于 0.6/0.4，两者互相抵消。**继续使用 0.6/0.4**：它在 MRR 和 answer_correctness 上最好，在其余指标上也不显著落后。
4. **context_relevance 已经接近满分，区分不出各配置的好坏**（所有配置都在 0.96–0.98）。旧方案找回来的也都是"看起来相关"的职位，真正的差别在于能不能把用户要的职位找全、排在前面。
5. **去噪**：在 5 项指标上都没有显著贡献，与 MRR 的结论一致。

### 局限

- **answer_correctness 偏向"只推荐一个职位"的回答。** 参考回答只推荐了出题那一条，所以回答里多推荐的其他合适职位，都会被算作参考里没有的说法，拉低事实 F1。这项指标适合在配置之间做相对比较，不能当作绝对的回答质量。
- 回答、参考回答、打分全都出自 gpt-4o-mini，存在同一模型自评的偏差。
- 聊天里真正的生成节点到 Phase 3 才会实现。这里的 `ANSWER_PROMPT` 只是模拟，到时候应该换成真实的 generate prompt 重跑一次。

### 复现

```
uv run python -m eval.run_job_search --build-raw   # 先生成各配置的排序（含 raw-hybrid）
uv run python -m eval.ragas_job_search             # 9 个配置 × 5 项指标；判分和回答都缓存在 eval/.ragas_cache
uv run python -m eval.ragas_job_search --limit 2   # 冒烟测试
uv run python -m eval.ragas_job_search --metrics faithfulness answer_correctness --configs "hybrid 0.6/0.4"
```

注：重跑 `run_job_search` 时，baseline 的 Hit@10 从 0.58 变成了 0.60，原因是 OpenAI embedding 有轻微的不确定性。表格里保留的是首次运行的数字。Phase 4 删除 Chroma 时冻结的是重跑那次的排序（Hit@10 0.60，MRR@10 0.441），所以之后再跑 `run_job_search`，基线显示的都是这组数字（见 `eval/baselines/README.md`）。

## 简历解析验证（Phase 2.3，2026-11-16）

10 份 Synthetic Resume（`eval/gen_resumes.py`），渲染成 4 种排版：docx（Word 的 Heading 样式）、docx（用加粗段落当标题）、PDF 单栏、PDF 双栏。全部通过 MinerU agent API 解析，再和生成时的 ground truth 对比（`eval/validate_resume_parsing.py`）。

**MinerU 输出的标题层级不能直接用：**
- 用加粗段落当标题的 docx，MinerU 输出里**一个 `#` 都没有**，标题全是 `**加粗行**`。
- PDF 里，章节名（WORK EXPERIENCE）和职位名被输出成同一级 `##`，有些条目（项目、第二个学位）还完全没标成标题。
- 用 Heading 样式的 docx：章节是 `#`，条目是 `##`。

所以在切块之前加了一步**基于规则的标题规整**（`core/ingest/resume_markdown.py`，不调用 LLM）：
- 已知的简历章节名统一改成 `##`；
- 姓名统一改成 `#`；
- 章节内的其他标题，包括 docx 里"**职位**  日期"这种行，统一改成 `###`。

| 方法 | 完全正确（章节、每段工作经历各成一块、bullet 无丢失） |
|---|---|
| 直接用 MinerU 的标题切块（原计划） | 0 / 10 |
| **先规整标题，再切块** | **10 / 10** |

- 4 种排版都通过了，包括双栏 PDF：MinerU 能正确拆开两栏，bullet 文本没有丢失，也没有串栏。
- 另外修了一个切块问题：`MarkdownHeaderTextSplitter` 会把 metadata 相同的相邻块合并，同名职位（比如两段 "AI/ML Developer Intern"）会被合成一块。现在在重复标题后面加一个临时标记，切完再去掉。
- 局限：合成简历的排版比真实简历规整；真实简历目前只测过 2 份（PDF 和 docx 各一份）。

## Resume Match（Phase 2.6，2026-11-16）

- **查询**：整份简历（MinerU 输出，去掉联系方式），也就是 Resume Match 实际会用的查询。
- **检索范围**：冻结快照 `eval_job_postings`，共 797 个职位。
- **相关性标注**：把每份简历在所有配置下的 top-10 合并成候选池（pooling），共 222 对"简历 + 职位"，由 gpt-4o-mini 按 0/1/2 打分。不在候选池里的职位一律算 0 分。
- **指标**：nDCG@10。（`eval/run_resume_match.py`）

| 配置 | nDCG@10 | P@10（得分 ≥1） | 前 5 名里的强匹配数 |
|---|---|---|---|
| dense only | **0.648** | 0.72 | 1.1 |
| sparse only | 0.497 | 0.55 | 0.8 |
| hybrid 0.3/0.7 | 0.600 | 0.68 | 1.2 |
| hybrid 0.4/0.6 | 0.595 | 0.68 | 1.4 |
| hybrid 0.5/0.5 | 0.609 | 0.70 | 1.4 |
| hybrid 0.6/0.4 | 0.619 | 0.72 | 1.2 |
| **hybrid 0.7/0.3（现配置）** | 0.622 | 0.72 | 1.2 |
| hybrid 0.8/0.2 | 0.612 | 0.71 | 1.3 |
| hybrid 0.9/0.1 | 0.585 | 0.69 | 1.1 |

配对 bootstrap：dense only 相比所有 hybrid 配置，95% 置信区间**都跨过 0**（例如对 0.7/0.3 是 +0.026 [−0.079, +0.155]）；相比 sparse only 是 +0.151 [−0.004, +0.337]，接近显著。

### 结论

1. **用整份简历做查询时，dense 更重要。**sparse 单独使用明显偏弱，原因是长查询里关键词很多、很杂，词匹配的信号被稀释。这和 Job Search 的情况正好相反：Job Search 的短查询里 sparse 很有用。
2. **0.6/0.4 到纯 dense 之间分不出好坏。**`resume_match` 保持 0.7/0.3：它是 hybrid 里分数最高的，和纯 dense 的差距在噪声范围内，也和整体的 hybrid 设计保持一致。
3. **职位库覆盖少的方向分数低**（new-grad 0.40、data-analyst 0.43、PM 0.50）。原因是职位库里本来就几乎没有对口的职位，不是检索本身的问题。

### 局限

- 只有 10 份简历，置信区间很宽，只能看出大致趋势。
- 裁判是 gpt-4o-mini，**人工抽查还没做**：20 对样本在 `eval/data/resume_match_review.md`。
- 合成简历由 LLM 生成，比真实简历更"标准"。

### 复现

```
uv run python -m eval.gen_resumes                # 生成并渲染 10 份合成简历
uv run python -m eval.validate_resume_parsing    # MinerU 解析 + 规整验证（结果缓存在 *.mineru.md）
uv run python -m eval.run_resume_match           # pooling + LLM 打分 + nDCG@10（打分结果有缓存）
```

## Resume Match：Target Role 与候选池大小 N（#8，2026-11-29）

ADR 0004 规定，带 Target Role 的 Resume Match 分两步：先用 Target Role 文本做一次 Job Search 式的 hybrid 检索（Job Search 权重 0.6/0.4），取前 N 个职位作为候选池；再用整份简历做查询（Resume Match 权重 0.7/0.3，k = 10），只在候选池里排序。这里评估这道硬约束是否有效、是否损害简历匹配度，并确定 N。（`eval/run_target_role.py`）

- **问题集**：10 份 Synthetic Resume，每份配 2 条 Target Role 问题，由 gpt-4o-mini 生成，共 20 条（`eval/data/target_role_questions.jsonl`）。一条问的是简历本身的方向（own，如 data-eng → data engineering），一条问的是一个合理的相邻方向（adjacent，如 data-analyst → data engineering）。问题里不带地点、remote、级别等 Job Filter。
- **检索范围**：冻结快照 `eval_job_postings`，797 个职位。每条问题跑 4 个配置：N = 30 / 50 / 100，加上"无候选池"（不带 Target Role 的 Resume Match，作参照）。候选池的限制走生产代码的 filter 构造函数（`job_id in {job_ids}`，参数传值）。
- **Role conformance**：top-10 中被 LLM 裁判判为属于该 Target Role 的比例。365 对"Target Role + 职位"，gpt-4o-mini 逐对判断"属于 / 不属于"，缓存在 `eval/data/target_role_judgments.jsonl`。
- **nDCG@10**：沿用 Phase 2.6 的 0/1/2 简历匹配打分（同一 prompt、同一缓存 `eval/data/resume_match_judgments.jsonl`）。原有打分是从不受限的排序里 pooling 得来的，候选池会捞出没打过分的职位，所以先补打了 142 对，缓存从 222 对增加到 364 对。**排序里出现任何没打过分的职位，脚本会直接报错**，不会按 0 分计算。理想排序取该问题 4 个配置 top-10 的并集。
- **nDCG@10 in role**：同上，但不属于 Target Role 的职位一律记 0 分，即"在 Target Role 允许的职位里，排序对简历匹配得好不好"。普通 nDCG@10 会奖励"简历很匹配、但不属于所问方向"的职位，而这正是 Target Role 要排除的东西，所以选 N 时主要看这一列和 Role conformance。

| 配置 | Role conformance | nDCG@10 | nDCG@10 in role |
|---|---|---|---|
| 无候选池（不带 Target Role） | 0.510 | **0.691** | 0.504 |
| **N = 30（已选用）** | **0.675** | 0.532 | 0.554 |
| N = 50（原默认值） | 0.645 | 0.553 | 0.547 |
| N = 100 | 0.615 | 0.611 | **0.584** |

所有配置每条问题都返回满 10 条（问题不带 Job Filter，候选池不会不足 10 个）。

配对 bootstrap（20 条问题，4000 次重采样），前者减后者，格式为均值 [95% CI]：

| 对比 | Δ Role conformance | Δ nDCG@10 | Δ nDCG@10 in role |
|---|---|---|---|
| N=50 − N=30 | −0.030 [−0.075, +0.010] | +0.021 [−0.007, +0.050] | −0.007 [−0.063, +0.058] |
| N=100 − N=50 | −0.030 [−0.075, +0.005] | +0.057 [+0.003, +0.115] | +0.036 [−0.027, +0.101] |
| N=100 − N=30 | −0.060 [−0.125, +0.000] | +0.078 [+0.020, +0.140] | +0.030 [−0.050, +0.114] |
| N=30 − 无候选池 | +0.165 [+0.080, +0.270] | −0.159 [−0.243, −0.078] | +0.050 [−0.065, +0.183] |
| N=50 − 无候选池 | +0.135 [+0.045, +0.235] | −0.138 [−0.219, −0.060] | +0.043 [−0.058, +0.152] |
| N=100 − 无候选池 | +0.105 [+0.015, +0.200] | −0.081 [−0.158, −0.008] | +0.079 [−0.016, +0.183] |

### 结论

1. **硬约束有效。**三个 N 的 Role conformance 都显著高于无候选池，N=30 从 0.51 提升到 0.68。提升主要来自 adjacent 问题：无候选池时，排序完全跟着简历走，问相邻方向基本拿到的还是简历本身方向的职位（如 mobile → platform engineering 0.0 → 0.7，data-analyst → data engineering 0.2 → 1.0）。
2. **普通 nDCG@10 下降是预期中的代价，不是排序变差。**下降的部分正是被排除掉的"简历很匹配、但不属于所问方向"的职位。只算属于 Target Role 的职位时（nDCG@10 in role），三个 N 都不低于无候选池（点估计高 0.04–0.08，CI 跨 0）。也就是说，在用户要的方向里，排序对简历的匹配没有变差。
3. **N 越大，Role conformance 越低，普通 nDCG 越高。**候选池越大，越多不属于该方向、但和简历更像的职位能进到 top-10。N=100 比 N=30 的 conformance 低 0.06（CI 上界正好是 0），普通 nDCG 显著高 0.078，而 in-role nDCG 两者区分不开。
4. **选 N = 30。**Target Role 这一功能存在的目的就是"不给用户看没问的方向"（ADR 0004 否决 RRF 的理由），所以优先看 Role conformance。N=30 的点估计最好，in-role nDCG 也不比 50、100 差。30 和 50 在三项指标上都区分不开，选 30 只是因为 conformance 的点估计更高，方向也与第 3 条一致。

### 局限

- **conformance 的上限被职位库限制。**797 个职位里有些方向本来就很少（mobile、product management、UI/UX design、hardware engineering），Target Role 检索的前 30 名里已经混进了别的方向，所以这些问题在任何 N 下的 conformance 都只有 0.0–0.3。职位库变大后，同样的 N 会更"纯"，届时应重跑这个评估。这也是 ADR 0004 里暂缓的"索引时给职位打方向标签"方案的一个论据。
- 只有 20 条问题，而且来自 10 份简历，同一份简历的两条问题不独立，置信区间偏乐观。30 和 50 的差别在噪声以内。
- 问题和 Target Role 由 LLM 生成，措辞很统一（"Can you find X jobs that fit my resume?"），也没有带 Job Filter。评估直接使用生成时的 Target Role，不经过分类器提取，所以只衡量检索，不衡量提取。
- 问题集、出题、两种打分全部由 gpt-4o-mini 完成。**人工抽查还没做**：20 条问题和 20 对 Role conformance 判断在 `eval/data/target_role_review.md`。
- 简历匹配打分沿用 Phase 2.6 的 prompt，那 20 对的人工抽查同样还没做。

### 复现

```
uv run python -m eval.run_target_role                    # 问题集、两种打分都有缓存，再跑不调用 LLM
uv run python -m eval.run_target_role --regen-questions  # 重新生成问题集（之后新职位会自动补打分）
```

需要先 `docker compose up -d` 启动 Milvus，并且已有 `eval/data/resumes/*.mineru.md`（`eval.validate_resume_parsing` 的输出）。
