"""The Watched Search config (`config/watched_searches.yaml`, #31): what Fetch Runs go over and how hard
they may hit each job board.

- `watched_searches`: one search term each, with its location and job boards (JobSpy site names);
- `daily_quota`: Job Postings requested per Watched Search × job board per day of look-back;
- `board_caps`: the most a single pair may request from that board. Every board a Watched Search names
  needs a cap, so a typo in a board name fails here rather than inside a Fetch Run;
- `pause_seconds`: the range a random pause between two pairs on one job board in a Fetch Run is drawn from;
- `detail_pause_seconds`: per job board whose detail pages the Fetch Run fetches one by one (LinkedIn only,
  `core/linkedin_scrape.py`, #40), the range a random pause before each detail page is drawn from. Required
  for LinkedIn when a Watched Search names it, refused for any other board, where it would do nothing;
- `indeed_country`: the country Indeed searches in (JobSpy's `country_indeed`);
- `refresh_interval_hours` and `pairs_per_fetch_run`, each required for every board in `board_caps` (#41): how
  long after it was last tried a Watched Search on that board is due again, and the most pairs on that board
  one Fetch Run takes;
- `block_pause_hours`, optional per board in `board_caps`: the ladder of that board's Board Pause (#45), a
  non-empty, strictly increasing list of hours. After the n-th Fetch Run in a row in which the board answered
  HTTP 429, no pair on it is fetched for the n-th step, or the last step past the ladder
  (`core/fetch_run.py`). A board left out is never paused.

Loaded once and validated at startup (`main.py`), like `config/retrieval.yaml`: a file that does not
validate raises `ValueError` and the app does not start.
"""
import math
from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "watched_searches.yaml"
# The job boards whose detail pages a Fetch Run fetches one request at a time
DETAIL_PAGE_BOARDS = ("linkedin",)


@dataclass(frozen=True)
class WatchedSearch:
    search_term: str
    location: str
    boards: tuple[str, ...]


@dataclass(frozen=True)
class WatchedSearchConfig:
    watched_searches: tuple[WatchedSearch, ...]
    daily_quota: int
    board_caps: dict[str, int]
    pause_seconds: tuple[float, float]
    # The loader requires it from the file; a config built in code (tests) gets JobSpy's own pause between
    # LinkedIn search pages.
    detail_pause_seconds: dict[str, tuple[float, float]] = field(default_factory=lambda: {"linkedin": (3.0, 7.0)})
    indeed_country: str = "Canada"
    # Required from the file for every board in board_caps; a config built in code (tests) gets the shipped values.
    refresh_interval: dict[str, timedelta] = field(
        default_factory=lambda: {"linkedin": timedelta(hours=12), "indeed": timedelta(hours=12)})
    pairs_per_fetch_run: dict[str, int] = field(default_factory=lambda: {"linkedin": 1, "indeed": 4})
    # Per board with a Board Pause, its ladder: the n-th Fetch Run blocked in a row pauses for the n-th step
    block_pause: dict[str, tuple[timedelta, ...]] = field(default_factory=lambda: {
        board: tuple(timedelta(hours=h) for h in (2, 6, 12, 24)) for board in ("linkedin", "indeed")})


def _watched_search(raw: dict, caps: dict[str, int], path: Path) -> WatchedSearch:
    term, location = str(raw.get("search_term") or "").strip(), str(raw.get("location") or "").strip()
    boards = raw.get("boards") or ()
    if not isinstance(boards, list | tuple):
        raise ValueError(f"{path}: Watched Search {term!r} needs boards as a list, got {boards!r}")
    boards = tuple(boards)
    if not term or not location or not boards:
        raise ValueError(f"{path}: a Watched Search needs a search_term, a location and boards: {raw}")
    unknown = [b for b in boards if b not in caps]
    if unknown:
        raise ValueError(f"{path}: Watched Search {term!r} names boards without a cap in board_caps: {unknown}")
    return WatchedSearch(term, location, boards)


def _pause_range(raw, what: str, path: Path) -> tuple[float, float]:
    try:
        pause = (float(raw["min"]), float(raw["max"]))
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path}: {what} needs {{min, max}}, got {raw!r}") from e
    if not 0 <= pause[0] <= pause[1]:
        raise ValueError(f"{path}: {what} needs 0 <= min <= max, got {pause}")
    return pause


def _per_board(raw, what: str, caps: dict[str, int], path: Path, *, required: bool) -> dict[str, float]:
    """A positive number per job board, from `{board: number}`; every board in `caps` when `required`."""
    if raw is None and not required:
        return {}
    try:
        values = {str(board): float(v) for board, v in (raw or {}).items()}
    except (AttributeError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: {what} needs {{board: number}}, got {raw!r}") from e
    if unknown := [b for b in values if b not in caps]:
        raise ValueError(f"{path}: {what} names boards without a cap in board_caps: {unknown}")
    if required and (missing := [b for b in caps if b not in values]):
        raise ValueError(f"{path}: {what} needs a value for {missing}")
    if not_positive := [b for b, v in values.items() if v <= 0]:
        raise ValueError(f"{path}: {what} must be positive, not for {not_positive}")
    return values


def _ladders(raw, caps: dict[str, int], path: Path) -> dict[str, tuple[float, ...]]:
    """A non-empty, strictly increasing list of positive hours per job board, from `{board: [hours, …]}`."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: block_pause_hours needs {{board: [hours, …]}}, got {raw!r}")
    ladders = {}
    for board, steps in raw.items():
        try:
            if not isinstance(steps, list) or not all(isinstance(h, int | float) and not isinstance(h, bool)
                                                      for h in steps):
                raise TypeError
            ladder = tuple(float(h) for h in steps)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path}: block_pause_hours.{board} needs a list of hours, got {steps!r}") from e
        if not ladder or not all(map(math.isfinite, ladder)) or ladder[0] <= 0 \
                or any(a >= b for a, b in zip(ladder, ladder[1:])):
            raise ValueError(f"{path}: block_pause_hours.{board} must be non-empty, positive and increasing, "
                             f"got {steps!r}")
        ladders[str(board)] = ladder
    if unknown := [b for b in ladders if b not in caps]:
        raise ValueError(f"{path}: block_pause_hours names boards without a cap in board_caps: {unknown}")
    return ladders


@lru_cache
def load_watched_search_config(path: Path = _CONFIG_PATH) -> WatchedSearchConfig:
    raw = yaml.safe_load(path.read_text()) or {}
    try:
        quota = int(raw["daily_quota"])
        caps = {str(board): int(cap) for board, cap in (raw["board_caps"] or {}).items()}
        raw_pause = raw["pause_seconds"]
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path}: needs daily_quota, board_caps and pause_seconds {{min, max}}") from e
    if quota <= 0 or not caps or any(cap <= 0 for cap in caps.values()):
        raise ValueError(f"{path}: daily_quota and every board cap must be positive")
    pause = _pause_range(raw_pause, "pause_seconds", path)
    searches = tuple(_watched_search(w or {}, caps, path) for w in raw.get("watched_searches") or ())
    if not searches:
        raise ValueError(f"{path}: no watched_searches")
    detail_pauses = {str(board): _pause_range(r, f"detail_pause_seconds.{board}", path)
                     for board, r in (raw.get("detail_pause_seconds") or {}).items()}
    if unpaced := [b for b in DETAIL_PAGE_BOARDS if b not in detail_pauses and any(b in w.boards for w in searches)]:
        raise ValueError(f"{path}: detail_pause_seconds needs a range for {unpaced}")
    if no_detail_pages := [b for b in detail_pauses if b not in DETAIL_PAGE_BOARDS]:
        raise ValueError(f"{path}: detail_pause_seconds names boards without detail pages: {no_detail_pages}")
    one_hour = timedelta(hours=1)
    refresh = _per_board(raw.get("refresh_interval_hours"), "refresh_interval_hours", caps, path, required=True)
    per_run = _per_board(raw.get("pairs_per_fetch_run"), "pairs_per_fetch_run", caps, path, required=True)
    if fractional := [b for b, v in per_run.items() if v != int(v)]:
        raise ValueError(f"{path}: pairs_per_fetch_run must be whole numbers, not for {fractional}")
    block = _ladders(raw.get("block_pause_hours"), caps, path)
    return WatchedSearchConfig(
        searches, quota, caps, pause, detail_pauses, str(raw.get("indeed_country") or "Canada"),
        refresh_interval={b: v * one_hour for b, v in refresh.items()},
        pairs_per_fetch_run={b: int(v) for b, v in per_run.items()},
        block_pause={b: tuple(h * one_hour for h in ladder) for b, ladder in block.items()})
