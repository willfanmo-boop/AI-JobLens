"""The pre-rebuild Chroma baseline can no longer be re-run (vector_db/ is gone), so its
recorded rankings are replayed. Replaying them must reproduce the scores of that last
live run (eval/data/job_search_table.md) and cover every query of the Evaluation Set."""
import pytest

from eval.baselines.chroma_topk import FrozenBaseline
from eval.common import JOB_SEARCH_SET, read_jsonl
from eval.run_job_search import score


# eval/data/ is matched by the `data/` rule in .gitignore, so a fresh clone has no eval set
@pytest.mark.skipif(not JOB_SEARCH_SET.exists(), reason="eval/data/job_search.jsonl not present")
def test_frozen_baseline_replays_recorded_mrr():
    queries = read_jsonl(JOB_SEARCH_SET)
    baseline = FrozenBaseline()
    scores = [score(baseline.search(q["qid"]), set(q["relevant_job_ids"])) for q in queries]
    hit5, hit10, mrr = (sum(col) / len(scores) for col in zip(*scores))
    assert len(queries) == 50
    # eval/data/job_search_table.md, baseline row of the last live run
    assert (round(hit5, 2), round(hit10, 2), round(mrr, 3)) == (0.54, 0.60, 0.441)
