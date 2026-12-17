"""Scoring for the compound-message Evaluation Set (#14): what counts as a correct split,
a recalled dependent part, and a correct single-Task Intent."""
from core.graph.filters import JobFilters
from core.graph.state import MessageDecision, TaskDecision, UnansweredPartDecision
from eval.run_compound_messages import dependent_recalled, single_task_intent_correct, task_exact_match


def _decision(*tasks, unanswered=()):
    return MessageDecision(tasks=[TaskDecision(intent=i, search_query="q", filters=JobFilters(**f))
                                  for i, f in tasks],
                           unanswered=[UnansweredPartDecision(text=t) for t in unanswered])


TWO_TASKS = [{"intent": "resume_lookup", "filters": {}},
             {"intent": "job_search", "filters": {"location": "Toronto", "is_remote": True}}]


def test_exact_match_needs_the_same_intents_and_job_filters_in_message_order():
    assert task_exact_match(TWO_TASKS, _decision(("resume_lookup", {}),
                                                 ("job_search", {"location": "Toronto", "is_remote": True})))


def test_exact_match_fails_on_a_missing_or_extra_task():
    assert not task_exact_match(TWO_TASKS, _decision(("resume_lookup", {})))
    assert not task_exact_match(TWO_TASKS[:1], _decision(("resume_lookup", {}), ("job_search", {})))


def test_exact_match_fails_when_tasks_are_out_of_order():
    assert not task_exact_match(TWO_TASKS, _decision(("job_search", {"location": "Toronto", "is_remote": True}),
                                                     ("resume_lookup", {})))


def test_exact_match_fails_when_a_job_filter_lands_on_the_wrong_task():
    expected = [{"intent": "job_search", "filters": {"is_remote": True}},
                {"intent": "job_search", "filters": {"location": "Toronto"}}]
    assert not task_exact_match(expected, _decision(("job_search", {"is_remote": True}),
                                                    ("job_search", {"location": "Toronto", "is_remote": True})))


def test_exact_match_ignores_location_case_and_spacing():
    expected = [{"intent": "job_search", "filters": {"location": "New York"}}]
    assert task_exact_match(expected, _decision(("job_search", {"location": " new york"})))


def test_dependent_part_is_recalled_when_the_classifier_finds_at_least_as_many_as_labelled():
    one_dependent = _decision(("resume_match", {}), unanswered=["which skills do those jobs need?"])
    assert dependent_recalled(1, one_dependent)
    assert dependent_recalled(1, _decision(("resume_match", {}), unanswered=["a", "b"]))
    assert not dependent_recalled(2, one_dependent)


def test_a_dependent_part_turned_into_a_task_is_not_recalled():
    # the text of a dependent part is not compared, only whether the classifier held it back
    assert not dependent_recalled(1, _decision(("resume_match", {}), ("market_analysis", {})))


def test_single_task_intent_is_correct_with_exactly_one_task_of_that_intent():
    assert single_task_intent_correct("job_search", _decision(("job_search", {"location": "Paris"})))
    assert not single_task_intent_correct("job_search", _decision(("resume_match", {})))


def test_splitting_a_single_task_message_counts_as_a_wrong_intent():
    assert not single_task_intent_correct("job_search", _decision(("job_search", {}), ("job_search", {})))
    assert not single_task_intent_correct("job_search", _decision())
