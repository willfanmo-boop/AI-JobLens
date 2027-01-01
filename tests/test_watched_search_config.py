"""config/watched_searches.yaml (#31): the Watched Searches Fetch Runs go over, the daily quota, the per-board
caps, the pause range between two pairs on one board, the pause range before each LinkedIn detail page (#40),
and per job board the refresh interval, the most pairs one Fetch Run takes (#41) and the Board Pause ladder, a
non-empty increasing list of hours (#45). An invalid file fails startup."""
from datetime import timedelta

import pytest

from core.watched_search_config import WatchedSearch, WatchedSearchConfig, load_watched_search_config

VALID_YAML = """
daily_quota: 25
board_caps: {linkedin: 100, indeed: 300}
pause_seconds: {min: 15, max: 30}
detail_pause_seconds: {linkedin: {min: 3, max: 7}}
indeed_country: Canada
refresh_interval_hours: {linkedin: 12, indeed: 6}
pairs_per_fetch_run: {linkedin: 2, indeed: 4}
block_pause_hours: {linkedin: [2, 6, 12, 24], indeed: [1]}
watched_searches:
  # Software engineering
  - {search_term: software engineer, location: Canada, boards: [linkedin, indeed]}
  # Data
  - {search_term: data engineer, location: Canada, boards: [indeed]}
"""


def _write(tmp_path, text):
    path = tmp_path / "watched_searches.yaml"
    path.write_text(text)
    return path


def test_a_valid_file_is_read_into_watched_searches_quota_caps_and_pause_range(tmp_path):
    assert load_watched_search_config(_write(tmp_path, VALID_YAML)) == WatchedSearchConfig(
        watched_searches=(WatchedSearch("software engineer", "Canada", ("linkedin", "indeed")),
                          WatchedSearch("data engineer", "Canada", ("indeed",))),
        daily_quota=25, board_caps={"linkedin": 100, "indeed": 300}, pause_seconds=(15.0, 30.0),
        detail_pause_seconds={"linkedin": (3.0, 7.0)}, indeed_country="Canada",
        refresh_interval={"linkedin": timedelta(hours=12), "indeed": timedelta(hours=6)},
        pairs_per_fetch_run={"linkedin": 2, "indeed": 4},
        block_pause={"linkedin": tuple(timedelta(hours=h) for h in (2, 6, 12, 24)), "indeed": (timedelta(hours=1),)})


def test_the_shipped_config_watches_the_cs_roles_in_canada_on_linkedin_and_indeed():
    config = load_watched_search_config()

    assert config.daily_quota == 25
    assert config.board_caps == {"linkedin": 30, "indeed": 300}
    assert config.pause_seconds == (15.0, 30.0)
    assert config.detail_pause_seconds == {"linkedin": (3.0, 7.0)}
    assert config.refresh_interval == {"linkedin": timedelta(hours=12), "indeed": timedelta(hours=12)}
    assert config.pairs_per_fetch_run == {"linkedin": 1, "indeed": 4}
    ladder = tuple(timedelta(hours=h) for h in (2, 6, 12, 24))
    assert config.block_pause == {"linkedin": ladder, "indeed": ladder}
    terms = [w.search_term for w in config.watched_searches]
    assert terms == [
        "software engineer", "software developer", "backend engineer", "frontend developer",
        "full stack developer", "data engineer", "machine learning engineer", "AI engineer", "data scientist",
        "devops", "site reliability engineer", "cloud engineer", "software engineer intern", "new grad software"]
    assert {(w.location, w.boards) for w in config.watched_searches} == {("Canada", ("linkedin", "indeed"))}


@pytest.mark.parametrize("old, new", [
    ("daily_quota: 25", "daily_quota: 0"),
    ("linkedin: 100", "linkedin: -1"),
    ("{min: 15, max: 30}", "{min: 30, max: 15}"),
    ("{min: 15, max: 30}", "{min: -1, max: 30}"),
    ("boards: [indeed]", "boards: []"),
    ("boards: [indeed]", "boards: [glassdoor]"),  # a board with no cap
    ("boards: [indeed]", "boards: indeed"),  # a scalar, not a list
    ("search_term: data engineer", "search_term: ''"),
    ("location: Canada, boards: [indeed]", "boards: [indeed]"),
    ("daily_quota: 25\n", ""),
    ("{linkedin: {min: 3, max: 7}}", "{linkedin: {min: 7, max: 3}}"),
    ("{linkedin: {min: 3, max: 7}}", "{linkedin: {min: 3, max: 7}, indeed: {min: 3, max: 7}}"),  # no detail pages
    ("detail_pause_seconds: {linkedin: {min: 3, max: 7}}\n", ""),  # LinkedIn is named but not paced
    ("{linkedin: 12, indeed: 6}", "{linkedin: 12}"),  # a board with a cap but no refresh interval
    ("{linkedin: 12, indeed: 6}", "{linkedin: 12, indeed: 0}"),
    ("{linkedin: 2, indeed: 4}", "{linkedin: 2}"),  # a board with a cap but no per-Fetch-Run cap
    ("{linkedin: 2, indeed: 4}", "{linkedin: 0, indeed: 4}"),
    ("[2, 6, 12, 24]", "[-1, 6, 12, 24]"),
    ("[2, 6, 12, 24]", "[]"),  # an empty ladder
    ("[2, 6, 12, 24]", "[2, 6, 6, 24]"),  # not increasing
    ("[2, 6, 12, 24]", "[6, 2]"),
    ("[2, 6, 12, 24]", "2"),  # a number, not a ladder
    ("[2, 6, 12, 24]", "[2, six]"),
    ("[2, 6, 12, 24]", "[2, .inf]"),
    ("[2, 6, 12, 24]", "[.nan]"),
    ("[2, 6, 12, 24]", "['2', 6]"),  # a string, not hours
    ("[2, 6, 12, 24]", "[true]"),
    ("indeed: [1]}", "glassdoor: [1]}"),  # a board with no cap
])
def test_an_invalid_file_is_rejected(tmp_path, old, new):
    assert old in VALID_YAML
    with pytest.raises(ValueError):
        load_watched_search_config(_write(tmp_path, VALID_YAML.replace(old, new)))


def test_a_file_without_watched_searches_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_watched_search_config(_write(tmp_path, VALID_YAML.split("watched_searches:")[0]
                                          + "watched_searches: []\n"))


def test_block_pause_hours_may_be_left_out_and_then_no_board_pauses(tmp_path):
    config = load_watched_search_config(_write(tmp_path, VALID_YAML.replace(
        "block_pause_hours: {linkedin: [2, 6, 12, 24], indeed: [1]}\n", "")))

    assert config.block_pause == {}
