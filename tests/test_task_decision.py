from core.graph.filters import JobFilters
from core.graph.state import MessageDecision, TaskDecision

def test_null_filters_from_the_llm_mean_no_filters():
    # the classifier prompt tells the LLM to leave filters null for non-retrieval intents
    d = TaskDecision.model_validate(
        {"intent": "market_analysis", 
         "search_query": "how many jobs in Toronto?", 
         "filters": None})
    assert d.filters == JobFilters() 

def test_blank_target_role_from_the_llm_means_no_target_role():
    d = TaskDecision.model_validate({"intent": "resume_match", "search_query": "jobs for me", "target_role": "  "})
    assert d.target_role is None


def test_target_role_defaults_to_none_when_unstated():
    assert TaskDecision(intent="resume_match", search_query="jobs for me").target_role is None


def test_a_message_decision_without_unanswered_parts_has_none():
    tasks = [{"intent": "job_search", "search_query": "backend jobs"}]
    assert MessageDecision.model_validate({"tasks": tasks}).unanswered == []
    assert MessageDecision.model_validate({"tasks": tasks, "unanswered": None}).unanswered == []
