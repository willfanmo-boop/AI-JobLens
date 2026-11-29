"""Job Filter -> Milvus expression (core/graph/filters.py). Pure, no Milvus."""
import pytest

from core.graph.filters import JobFilters, to_milvus_filter

CUTOFF = 1_700_000_000


def test_no_filters_only_excludes_expired():
    expr, params = to_milvus_filter(JobFilters(), CUTOFF)
    assert expr == "posted_at >= {cutoff}"
    assert params == {"cutoff": CUTOFF}


def test_location_is_a_substring_match_passed_as_a_param():
    expr, params = to_milvus_filter(JobFilters(location="Toronto"), CUTOFF)
    assert "location like {location}" in expr
    assert params["location"] == "%Toronto%"


def test_lowercase_location_is_title_cased_because_milvus_like_is_case_sensitive():
    _, params = to_milvus_filter(JobFilters(location="new york"), CUTOFF)
    assert params["location"] == "%New York%"


def test_location_wildcards_and_quotes_never_reach_the_pattern():
    expr, params = to_milvus_filter(JobFilters(location='To%ron_to" or 1==1 \\'), CUTOFF)
    assert params["location"] == "%Toronto or 1==1%"
    # the value only travels in params; the expression is fixed text
    assert "1==1" not in expr


def test_blank_location_after_cleaning_is_ignored():
    expr, params = to_milvus_filter(JobFilters(location=" %_ "), CUTOFF)
    assert "location" not in expr and "location" not in params


def test_remote_and_level_are_exact_matches():
    expr, params = to_milvus_filter(JobFilters(is_remote=False, level="senior"), CUTOFF)
    assert "is_remote == {is_remote}" in expr and params["is_remote"] is False
    assert "level == {level}" in expr and params["level"] == "senior"


def test_all_clauses_are_anded():
    expr, _ = to_milvus_filter(JobFilters(location="Toronto", is_remote=True, level="entry"), CUTOFF)
    assert expr.count(" and ") == 3


def test_accepts_a_plain_dict_from_graph_state():
    expr, params = to_milvus_filter({"location": "Vancouver", "is_remote": None}, CUTOFF)
    assert params["location"] == "%Vancouver%" and "is_remote" not in expr


def test_unknown_filter_field_is_rejected():
    with pytest.raises(ValueError):
        to_milvus_filter({"company": "Acme"}, CUTOFF)


def test_invalid_level_is_rejected():
    with pytest.raises(ValueError):
        to_milvus_filter({"level": "senior or 1==1"}, CUTOFF)


def test_uppercase_location_is_title_cased_too():
    _, params = to_milvus_filter(JobFilters(location="TORONTO"), CUTOFF)
    assert params["location"] == "%Toronto%"


def test_job_id_set_is_anded_and_travels_only_as_a_param():
    ids = ["12", '3" or 1==1']
    expr, params = to_milvus_filter(JobFilters(is_remote=True), CUTOFF, job_ids=ids)
    assert expr == "posted_at >= {cutoff} and is_remote == {is_remote} and job_id in {job_ids}"
    assert params["job_ids"] == ["12", '3" or 1==1']
    assert "1==1" not in expr


@pytest.mark.parametrize("ids", [None, []])
def test_absent_or_empty_job_id_set_adds_no_clause(ids):
    expr, params = to_milvus_filter(JobFilters(), CUTOFF, job_ids=ids)
    assert expr == "posted_at >= {cutoff}" and "job_ids" not in params
