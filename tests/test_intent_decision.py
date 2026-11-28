from core.graph.filters import JobFilters
from core.graph.state import IntentDecision

def test_null_filters_from_the_llm_mean_no_filters():
    # the classifier prompt tells the LLM to leave filters null for non-retrieval intents
    d = IntentDecision.model_validate(
        {"intent": "market_analysis", 
         "search_query": "how many jobs in Toronto?", 
         "filters": None})
    assert d.filters == JobFilters() 