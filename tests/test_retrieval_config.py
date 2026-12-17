"""config/retrieval.yaml: per-Intent retrieval settings and the answer step's batch size and hard Task limit."""
import pytest

from core.retrieval_config import AnswerSettings, load_answer_config, load_retrieval_config

INTENTS_YAML = """
job_search: {dense: 0.6, sparse: 0.4, k: 5}
resume_match: {dense: 0.7, sparse: 0.3, k: 10, pool_size: 30}
resume_lookup: {dense: 0.7, sparse: 0.3, k: 3}
"""


def _write(tmp_path, text):
    path = tmp_path / "retrieval.yaml"
    path.write_text(text)
    return path


def test_answer_settings_default_to_batch_size_5_and_task_limit_15_when_unset(tmp_path):
    assert load_answer_config(_write(tmp_path, INTENTS_YAML)) == AnswerSettings(batch_size=5, task_limit=15)


def test_answer_settings_are_read_from_the_config_file(tmp_path):
    path = _write(tmp_path, INTENTS_YAML + "answer: {batch_size: 2, task_limit: 3}\n")
    assert load_answer_config(path) == AnswerSettings(batch_size=2, task_limit=3)
    # the answer section is not mistaken for an Intent's retrieval settings
    assert set(load_retrieval_config(path)) == {"job_search", "resume_match", "resume_lookup"}


def test_the_shipped_config_uses_batch_size_5_and_task_limit_15():
    assert load_answer_config() == AnswerSettings(batch_size=5, task_limit=15)


@pytest.mark.parametrize("answer", ["{batch_size: 0}", "{task_limit: 0}"])
def test_non_positive_answer_settings_are_rejected(tmp_path, answer):
    with pytest.raises(ValueError):
        load_answer_config(_write(tmp_path, INTENTS_YAML + f"answer: {answer}\n"))
