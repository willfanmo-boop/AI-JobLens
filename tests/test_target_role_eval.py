"""Scoring for the Target Role evaluation (#8): a ranked posting that was never judged
must stop the evaluation, never count as 0 (pool-restricted rankings surface postings the
unrestricted Resume Match pool never judged)."""
import pytest

from eval.run_target_role import Unjudged, role_conformance, strict_ndcg


def test_role_conformance_is_share_of_top_10_judged_in_role():
    ranked = [str(i) for i in range(12)]
    belongs = {str(i): i % 2 == 0 for i in range(12)}  # 0,2,4,6,8 of the top 10 belong
    assert role_conformance(ranked, belongs) == 0.5


def test_role_conformance_refuses_an_unjudged_posting():
    with pytest.raises(Unjudged):
        role_conformance(["1", "2"], {"1": True})


def test_strict_ndcg_scores_judged_rankings():
    # DCG = 0 + 3/log2(3) = 1.893; ideal (2, 2) = 3 + 1.893 = 4.893
    assert strict_ndcg(["a", "b"], {"a": 0, "b": 2, "c": 2}) == pytest.approx(0.387, abs=1e-3)


def test_strict_ndcg_refuses_an_unjudged_posting():
    with pytest.raises(Unjudged):
        strict_ndcg(["a", "new"], {"a": 2})
