"""The Watched Search config (`config/watched_searches.yaml`, #31): what a Fetch Run goes over and how hard
it may hit each job board.

- `watched_searches`: one search term each, with its location and job boards (JobSpy site names);
- `daily_quota`: Job Postings requested per Watched Search × job board per day of look-back;
- `board_caps`: the most a single pair may request from that board. Every board a Watched Search names
  needs a cap, so a typo in a board name fails here rather than inside a Fetch Run;
- `pause_seconds`: the range a random pause between two Watched Searches is drawn from;
- `detail_pause_seconds`: per job board whose detail pages the Fetch Run fetches one by one (LinkedIn only,
  `core/linkedin_scrape.py`, #40), the range a random pause before each detail page is drawn from. Required
  for LinkedIn when a Watched Search names it, refused for any other board, where it would do nothing;
- `indeed_country`: the country Indeed searches in (JobSpy's `country_indeed`).

Loaded once and validated at startup (`main.py`), like `config/retrieval.yaml`: a file that does not
validate raises `ValueError` and the app does not start.
"""
from dataclasses import dataclass, field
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
    return WatchedSearchConfig(searches, quota, caps, pause, detail_pauses, str(raw.get("indeed_country") or "Canada"))
