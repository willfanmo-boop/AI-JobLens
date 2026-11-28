# Graph Report - my_project  (2026-11-26)

## Corpus Check
- 136 files · ~70,096 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 5 file(s) not represented in the graph (top: (none) 3, .example 1, .lock 1)

## Summary
- 1099 nodes · 2430 edges · 74 communities (62 shown, 12 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 189 edges (avg confidence: 0.89)
- Token cost: 145,470 input · 0 output

## Community Hubs (Navigation)
- Market Analysis Planner
- Frontend Component Runtime
- MinerU Parsing Client
- Auth Routes & Login
- Eval Results & Frontend Pages
- Identity & Chat Routes
- Job Scrape & Indexing
- Chat Graph Nodes
- Chat Graph Tests & State
- Milvus Retriever
- DB Models & Setup
- Eval Common Utilities
- Ragas Job Search Eval
- Milvus Collections & Embedding
- Identity Merge & Storage
- Auth Modal Controller
- Resume Ingestion Pipeline
- Job Filters
- BGE-M3 & Job Search Eval
- Job Section Extraction
- Skill Main Flow & Grilling
- Synthetic Resume Generator
- Domain Modeling & ADRs
- Intent Classifier
- Deep Module Vocabulary
- Issue Trackers & Wayfinding
- Domain Docs & Teaching
- Retrieval Weight Config
- Frozen Chroma Baseline
- Resume Match Eval
- Context & Phase Boundaries
- DB Session & Migrations
- Resume Upload Routes
- Compose: Milvus Service
- Compose: App Service
- Compose Healthchecks
- Prototyping Guides
- Spec & Ticket Skills
- Compose: MinIO Service
- TDD Practices
- Compose Volumes
- Compose: MySQL Service
- ask-matt Agent Config
- grill-me Agent Config
- grill-with-docs Agent Config
- handoff Agent Config
- implement Agent Config
- implement-spec Agent Config
- improve-arch Agent Config
- setup-skills Agent Config
- teach Agent Config
- to-questionnaire Agent Config
- to-spec Agent Config
- to-tickets Agent Config
- wayfinder Agent Config
- Compose Dependencies
- Compose: etcd Service
- code-review Agent Config
- codebase-design Agent Config
- domain-modeling Agent Config
- grilling Agent Config
- prototype Agent Config
- research Agent Config
- tdd Agent Config
- Triage Labels
- Project Metadata

## God Nodes (most connected - your core abstractions)
1. `JobFilters` - 27 edges
2. `JobFilter` - 26 edges
3. `run()` - 24 edges
4. `Identity` - 23 edges
5. `IntentDecision` - 23 edges
6. `AI Job Platform Glossary` - 23 edges
7. `build_chat_graph()` - 21 edges
8. `get_client()` - 21 edges
9. `to_milvus_filter()` - 18 edges
10. `chunk_resume()` - 18 edges

## Surprising Connections (you probably didn't know these)
- `Rule-based Heading Normalization` --references--> `normalize_headings()`  [INFERRED]
  eval/RESULTS.md → core/ingest/resume_markdown.py
- `Use the Glossary's Vocabulary` --references--> `AI Job Platform Glossary`  [INFERRED]
  .agents/skills/setup-matt-pocock-skills/domain.md → GLOSSARY.md
- `owner_id()` --uses--> `Identity`  [INFERRED]
  core/rag/resume_indexer.py → api/deps.py
- `get_resumes()` --uses--> `Identity`  [INFERRED]
  db/crud.py → api/deps.py
- `upload_resume()` --indirect_call--> `process_resume()`  [INFERRED]
  api/routes/resume.py → core/rag/resume_indexer.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Main idea-to-ship skill chain** — _agents_skills_grill_with_docs_skill, _agents_skills_grilling_skill, _agents_skills_prototype_skill, _agents_skills_implement_skill, _agents_skills_implement_spec_skill, _agents_skills_code_review_skill [EXTRACTED 1.00]
- **Phase boundary context options** — _agents_skills_ask_matt_phase_boundaries_phase_boundary_decision_tree, _agents_skills_handoff_skill, _agents_skills_ask_matt_phase_boundaries_compact_default, _agents_skills_ask_matt_phase_boundaries_primary_vs_secondary_sources [EXTRACTED 1.00]
- **Deep-module vocabulary** — _agents_skills_codebase_design_skill_deep_module, _agents_skills_codebase_design_skill_seam, _agents_skills_codebase_design_skill_adapter, _agents_skills_codebase_design_skill_leverage, _agents_skills_codebase_design_skill_locality [EXTRACTED 1.00]
- **Interchangeable issue tracker backends for wayfinding** — _agents_skills_setup_matt_pocock_skills_issue_tracker_github_wayfinding_operations, _agents_skills_setup_matt_pocock_skills_issue_tracker_gitlab_wayfinding_operations, _agents_skills_setup_matt_pocock_skills_issue_tracker_local_wayfinding_operations, _agents_skills_wayfinder_skill_the_map [INFERRED 0.85]
- **Four chat Intents routing retrieval** — glossary_intent, glossary_resume_lookup, glossary_job_search, glossary_resume_match, glossary_market_analysis [EXTRACTED 1.00]
- **Teaching workspace state files** — _agents_skills_teach_skill_teaching_workspace, _agents_skills_teach_mission_format_mission_format, _agents_skills_teach_resources_format_resources_format, _agents_skills_teach_learning_record_format_learning_record_format, _agents_skills_teach_glossary_format_glossary_format [EXTRACTED 1.00]

## Communities (74 total, 12 thin omitted)

### Community 0 - "Market Analysis Planner"
Cohesion: 0.05
Nodes (44): answer_market_question(), _Cache, MarketQuery, _Op, _pandas_fallback(), plan(), _compile(), compiled() (+36 more)

### Community 1 - "Frontend Component Runtime"
Cohesion: 0.06
Nodes (56): boot(), collectProps(), compileAttr(), compileTemplate(), createComponentFactory(), getDC(), createExternalModules(), ensureBabel() (+48 more)

### Community 2 - "MinerU Parsing Client"
Cohesion: 0.07
Nodes (30): MinerUClient, poll(), poll(), MinerUError, ParseResult, chunk_resume(), _heading_candidate(), _is_contact() (+22 more)

### Community 3 - "Auth Routes & Login"
Cohesion: 0.08
Nodes (33): get_user_id(), check_email(), login(), logout(), me(), _merge(), register(), get_history() (+25 more)

### Community 4 - "Eval Results & Frontend Pages"
Cohesion: 0.08
Nodes (49): Denoising ablation, eval_job_postings frozen snapshot (797 postings), Job Search Evaluation (Hit@k / MRR@10), Paired Bootstrap Test, Job Search Ragas Evaluation (LLM judge), Resume Match Evaluation (nDCG@10), Resume Parsing Validation (Phase 2.3), Retrieval Evaluation Results (+41 more)

### Community 5 - "Identity & Chat Routes"
Cohesion: 0.14
Nodes (21): get_identity(), Identity, chat(), clear_all_sessions(), clear_session(), list_sessions(), _apply_filters(), count_jobs() (+13 more)

### Community 6 - "Job Scrape & Indexing"
Cohesion: 0.14
Nodes (15): _job_urls(), fetch_and_store_jobs(), delete_expired_jobs(), _fit(), index_pending_jobs(), IndexReport, _posted_at(), _to_milvus_row() (+7 more)

### Community 7 - "Chat Graph Nodes"
Cohesion: 0.10
Nodes (12): AnswerModel, build_chat_graph(), job_search(), _jobs(), resume_lookup(), resume_match(), Classifier, _no_resume_reply() (+4 more)

### Community 8 - "Chat Graph Tests & State"
Cohesion: 0.16
Nodes (17): ActiveResume, IntentDecision, _context_text(), FakeClassifier, FakeLLM, FakeMarket, _run(), test_answer_records_how_the_turn_was_resolved_for_follow_ups() (+9 more)

### Community 9 - "Milvus Retriever"
Cohesion: 0.13
Nodes (7): MilvusRetriever, JobHit, ResumeSnippet, Retriever, RetrievalSettings, RecordingRetriever, FakeRetriever

### Community 10 - "DB Models & Setup"
Cohesion: 0.14
Nodes (10): load_embedder_from_env(), owner_id(), ensure_collections(), Base, Resume, main(), health(), lifespan() (+2 more)

### Community 11 - "Eval Common Utilities"
Cohesion: 0.12
Nodes (7): load_jobs(), load_jobs_async(), norm_key(), read_jsonl(), write_jsonl(), generate(), _Query

### Community 12 - "Ragas Job Search Eval"
Cohesion: 0.11
Nodes (8): AnswerCache, bootstrap_diff(), load_chunk_texts(), main(), answer(), one(), score(), _patch_ragas_import()

### Community 13 - "Milvus Collections & Embedding"
Cohesion: 0.18
Nodes (9): Embedding, _add_vector_fields(), create_job_collection(), create_resume_collection(), get_client(), hybrid_search(), SearchHit, _vector_index_params() (+1 more)

### Community 14 - "Identity Merge & Storage"
Cohesion: 0.14
Nodes (7): merge_identity(), move_resume_chunks(), FileStore, get_storage(), resume_file_key(), delete_resume_rows(), get_resumes()

### Community 15 - "Auth Modal Controller"
Cohesion: 0.16
Nodes (8): clearSession(), Controller, getAnonId(), headers(), readSession(), request(), uuid(), writeSession()

### Community 16 - "Resume Ingestion Pipeline"
Cohesion: 0.18
Nodes (11): Embedder, ResumeChunk, chunk_text(), cleanup_resumes(), delete_resume_chunks(), index_resume_chunks(), process_resume(), search_resume() (+3 more)

### Community 17 - "Job Filters"
Cohesion: 0.20
Nodes (14): _clean_location(), JobFilters, to_milvus_filter(), test_accepts_a_plain_dict_from_graph_state(), test_all_clauses_are_anded(), test_blank_location_after_cleaning_is_ignored(), test_invalid_level_is_rejected(), test_location_is_a_substring_match_passed_as_a_param() (+6 more)

### Community 18 - "BGE-M3 & Job Search Eval"
Cohesion: 0.16
Nodes (8): BGEM3Embedder, _default_device(), build_raw_collection(), build_snapshot(), main(), score(), bootstrap_diff(), main()

### Community 19 - "Job Section Extraction"
Cohesion: 0.17
Nodes (13): _as_heading(), classify_heading(), _clean_line(), compose_chunk_text(), extract_job_sections(), Extraction, _get_llm(), llm_fallback_extraction() (+5 more)

### Community 20 - "Skill Main Flow & Grilling"
Cohesion: 0.15
Nodes (8): Ask Matt Skill, Code Review Skill, Grill Me Skill, Grill With Docs Skill, Grilling Skill, Implement Skill, Implement Spec Skill, Prototype Skill

### Community 21 - "Synthetic Resume Generator"
Cohesion: 0.20
Nodes (11): _contact(), Degree, _html(), Job, main(), Project, render_docx(), render_pdf() (+3 more)

### Community 22 - "Domain Modeling & ADRs"
Cohesion: 0.13
Nodes (5): ADR Format, Glossary Format, Domain Modeling Skill, HTML Report Format, Improve Codebase Architecture Skill

### Community 23 - "Intent Classifier"
Cohesion: 0.17
Nodes (4): format_transcript(), LLMClassifier, build_default_chat_graph(), _market()

### Community 24 - "Deep Module Vocabulary"
Cohesion: 0.20
Nodes (4): Deepening Guide, Design It Twice, John Ousterhout, Codebase Design Skill

### Community 25 - "Issue Trackers & Wayfinding"
Cohesion: 0.15
Nodes (14): Issue Tracker: GitHub, PRs as a Request Surface flag, GitHub Wayfinding Operations (map issue + child issues), Issue Tracker: GitLab, MRs as a Request Surface flag, GitLab Wayfinding Operations, Issue Tracker: Local Markdown, Local Markdown Wayfinding Operations (map file + child files) (+6 more)

### Community 26 - "Domain Docs & Teaching"
Cohesion: 0.16
Nodes (11): Domain Docs, Multi-context Repo (GLOSSARY-MAP.md), GLOSSARY.md Format, Learning Record Format, Learning Record Supersession, MISSION.md Format, RESOURCES.md Format, Knowledge vs Wisdom (+3 more)

### Community 27 - "Retrieval Weight Config"
Cohesion: 0.15
Nodes (12): job_search, dense, k, sparse, resume_lookup, dense, k, sparse (+4 more)

### Community 28 - "Frozen Chroma Baseline"
Cohesion: 0.21
Nodes (3): FrozenBaseline, Frozen Chroma top-k Baseline, test_frozen_baseline_replays_recorded_mrr()

### Community 29 - "Resume Match Eval"
Cohesion: 0.23
Nodes (6): _hybrid(), _single_leg(), bootstrap(), Judgment, main(), ndcg()

### Community 30 - "Context & Phase Boundaries"
Cohesion: 0.22
Nodes (3): Phase Boundaries, Handoff Skill, Research Skill

### Community 32 - "Resume Upload Routes"
Cohesion: 0.18
Nodes (3): resume_status(), _summary(), upload_resume()

### Community 33 - "Compose: Milvus Service"
Cohesion: 0.18
Nodes (11): ETCD_ENDPOINTS, MINIO_ADDRESS, MQ_TYPE, command, depends_on, environment, image, ports (+3 more)

### Community 34 - "Compose: App Service"
Cohesion: 0.20
Nodes (10): build, env_file, environment, ports, profiles, volumes, MILVUS_URI, MINIO_ENDPOINT (+2 more)

### Community 35 - "Compose Healthchecks"
Cohesion: 0.47
Nodes (9): healthcheck, healthcheck, interval, retries, start_period, test, timeout, healthcheck (+1 more)

### Community 37 - "Spec & Ticket Skills"
Cohesion: 0.29
Nodes (4): Setup Matt Pocock Skills, Spec Template (Problem, Solution, User Stories, Decisions), To Spec skill, To Tickets skill

### Community 38 - "Compose: MinIO Service"
Cohesion: 0.25
Nodes (8): MINIO_ACCESS_KEY, MINIO_SECRET_KEY, command, environment, image, ports, volumes, minio

### Community 39 - "TDD Practices"
Cohesion: 0.33
Nodes (5): When to Mock, TDD Anti-patterns, Seams: where tests go, Test-Driven Development skill, Good and Bad Tests

### Community 40 - "Compose Volumes"
Cohesion: 0.29
Nodes (6): services, volumes, etcd_data, milvus_data, minio_data, mysql_data

### Community 41 - "Compose: MySQL Service"
Cohesion: 0.29
Nodes (7): environment, image, profiles, volumes, MYSQL_DATABASE, MYSQL_ROOT_PASSWORD, db

### Community 42 - "ask-matt Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 43 - "grill-me Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 44 - "grill-with-docs Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 45 - "handoff Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 46 - "implement Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 47 - "implement-spec Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 48 - "improve-arch Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 49 - "setup-skills Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 50 - "teach Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 51 - "to-questionnaire Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 52 - "to-spec Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 53 - "to-tickets Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 54 - "wayfinder Agent Config"
Cohesion: 0.33
Nodes (5): interface, display_name, short_description, policy, allow_implicit_invocation

### Community 55 - "Compose Dependencies"
Cohesion: 0.40
Nodes (5): depends_on, condition, db, milvus, condition

### Community 56 - "Compose: etcd Service"
Cohesion: 0.40
Nodes (5): command, environment, image, volumes, etcd

### Community 57 - "code-review Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 58 - "codebase-design Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 59 - "domain-modeling Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 60 - "grilling Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 61 - "prototype Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 62 - "research Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

### Community 63 - "tdd Agent Config"
Cohesion: 0.50
Nodes (3): interface, display_name, short_description

## Knowledge Gaps
- **18 isolated node(s):** `ai-job-platform`, `Multi-context Repo (GLOSSARY-MAP.md)`, `Triage Labels`, `TDD Anti-patterns`, `Good and Bad Tests` (+13 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 381 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Job Search Evaluation (Hit@k / MRR@10)` connect `Eval Results & Frontend Pages` to `BGE-M3 & Job Search Eval`, `Frozen Chroma Baseline`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `JobFilters` (e.g. with `build_chat_graph()` and `MilvusRetriever`) actually correct?**
  _`JobFilters` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `ai-job-platform`, `Multi-context Repo (GLOSSARY-MAP.md)`, `Triage Labels` to the rest of the system?**
  _18 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Market Analysis Planner` be split into smaller, more focused modules?**
  _Cohesion score 0.05268414481897628 - nodes in this community are weakly interconnected._
- **Why does `chunk_resume()` connect `MinerU Parsing Client` to `Resume Ingestion Pipeline`, `DB Models & Setup`, `Intent Classifier`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `Identity` (e.g. with `resume_status()` and `upload_resume()`) actually correct?**
  _`Identity` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Should `Frontend Component Runtime` be split into smaller, more focused modules?**
  _Cohesion score 0.05707762557077625 - nodes in this community are weakly interconnected._