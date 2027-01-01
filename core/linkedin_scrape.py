"""The LinkedIn scrape a Fetch Run uses in place of JobSpy's `scrape_jobs` (#40); Indeed keeps `scrape_jobs`.

`LinkedInScrape` is called with `scrape_jobs`' keyword arguments for one LinkedIn Watched Search, plus two of
its own, and returns the same DataFrame (`site` column, `attrs["errors"]` and `attrs["warnings"]`), so the
Fetch Run judges and saves it like any other board. It subclasses `jobspy.linkedin.LinkedIn` (JobSpy 1.5.0)
and changes three things:

- **Detail-page pacing**: a random pause drawn from `detail_pause_seconds` before each `/jobs/view/{id}`
  request. JobSpy pauses only between search pages and fetched the 10 detail pages of each with no delay,
  which is what got every LinkedIn pair blocked (#39).
- **Known Job Postings skipped**: a Job Posting whose job_url is in `known_job_urls` (a LinkedIn Job Posting
  already in MySQL with a Job Description, `db.crud.linkedin_job_urls_with_description`) is built from its
  search card only, with no detail request and no pause. Its description and the other detail-page fields
  come back empty, and the upsert keeps the stored ones. Accepted cost: an edited LinkedIn Job Description
  is no longer detected.
- **Detail pages on their own** (#42): `descriptions(job_urls=…, detail_pause_seconds=…)` reads the detail
  page of each given LinkedIn Job Posting, with the same pause before each, for the Job Description backfill
  of a Fetch Run. It stops at the first page answered with HTTP 429 and reports it as `error`, as the search
  reports a blocked search page; any other unreadable page (taken down, redirected) is counted in `warnings` and
  the fetch goes on. Each page read comes back as its job_url and detail-page fields, shaped as `scrape_jobs`
  rows carry them.
- **Sorted by date**: the guest search is sent with `sortBy=DD`, LinkedIn's date sort. Checked live on
  2026-12-31, the `seeMoreJobPostings` guest endpoint ignores it: the same query with and without it came
  back in the same order, not newest first. It is kept in case the endpoint starts honouring it, and
  nothing may rely on the order. Indeed's GraphQL `sort: DATE` is accepted and ignored too.

Proxies come from one injected `proxy_source`, called once per scrape. There are none today
(`no_proxies`); a proxy pool can be tried later without touching the Fetch Run. `sleep` and `transport` (a
`requests` adapter mounted on the scraper's session) are injected so tests run offline. The proxy source is
chosen where the Fetch Runner is built (`core.fetch_run.JobBoardScrape`).
"""
import random
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import pandas as pd
from jobspy import column_types
from jobspy.linkedin import LinkedIn
from jobspy.linkedin.constant import headers
from jobspy.model import JobPost, ScraperInput
from jobspy.util import RequestsRotating, configure_logging, create_session
from requests.adapters import BaseAdapter

ProxySource = Callable[[], list[str]]

LINKEDIN = "linkedin"
_BLOCKED = "429"  # in JobSpy's check_status message for a detail page LinkedIn refused


def no_proxies() -> list[str]:
    return []


@dataclass(frozen=True)
class DetailPages:
    """What `LinkedInScrape.descriptions` read (#42): for each detail page read, its job_url and detail-page
    fields (description, pay, job type and level) as `scrape_jobs` rows carry them; how many pages were
    requested; the 429 that stopped it, if one did; and how many pages could not be read otherwise."""
    rows: list[dict]
    tried: int
    error: str | None = None
    warnings: int = 0


class _PacedLinkedIn(LinkedIn):
    def __init__(self, known_job_urls: Collection[str], detail_pause: tuple[float, float],
                 sleep: Callable[[float], None], transport: BaseAdapter | None):
        super().__init__()
        self._known, self._detail_pause, self._sleep, self._transport = known_job_urls, detail_pause, sleep, transport

    @property
    def session(self):
        return self._session

    @session.setter
    def session(self, session) -> None:  # set by LinkedIn.scrape
        if self._transport is not None:
            session.mount("https://", self._transport)
        self._session = session

    def _search_params(self) -> dict[str, str | int]:
        return {**super()._search_params(), "sortBy": "DD"}

    def _fetch_details(self, job_id: str) -> dict[str, object]:
        if f"{self.base_url}/jobs/view/{job_id}" in self._known:
            return {}
        self._sleep(random.uniform(*self._detail_pause))
        return super()._fetch_details(job_id)


class LinkedInScrape:
    def __init__(self, proxy_source: ProxySource = no_proxies, sleep: Callable[[float], None] = time.sleep,
                 transport: BaseAdapter | None = None):
        self._proxy_source, self._sleep, self._transport = proxy_source, sleep, transport

    def __call__(self, *, known_job_urls: Collection[str], detail_pause_seconds: tuple[float, float],
                 **scrape_jobs_kwargs) -> pd.DataFrame:
        scraper_input = ScraperInput.model_validate(
            {**scrape_jobs_kwargs, "site_name": [LINKEDIN], "proxies": self._proxy_source()})
        configure_logging(scraper_input.verbose)  # as scrape_jobs does
        scraper = _PacedLinkedIn(known_job_urls, detail_pause_seconds, self._sleep, self._transport)
        jobs = scraper.scrape(scraper_input)
        df = pd.DataFrame([job.model_copy(update={"site": LINKEDIN}).model_dump() for job in jobs],
                          columns=list(JobPost.model_fields))
        if df.empty:
            df = df.astype(column_types)
        else:  # newest first, as scrape_jobs sorts
            df = df.sort_values(by="date_posted", ascending=False).reset_index(drop=True)
        df.attrs = {"errors": {LINKEDIN: scraper.error} if scraper.error else {},
                    "warnings": {LINKEDIN: scraper.warnings} if scraper.warnings else {}}
        return df

    def descriptions(self, *, job_urls: Sequence[str], detail_pause_seconds: tuple[float, float],
                     country_indeed: str = "usa") -> DetailPages:
        """The detail pages of the given LinkedIn Job Postings, one after another, until one answers 429."""
        scraper_input = ScraperInput.model_validate({"site_name": [LINKEDIN], "fetch_description": True,
                                                     "country_indeed": country_indeed,
                                                     "proxies": self._proxy_source()})
        scraper = _PacedLinkedIn((), detail_pause_seconds, self._sleep, self._transport)
        scraper.scraper_input = scraper_input
        scraper.session = create_session(RequestsRotating(scraper_input.proxies, clear_cookies=True),
                                         scraper_input, headers)  # as LinkedIn.scrape builds it
        rows, tried, error = [], 0, None
        for job_url in job_urls:
            tried += 1
            unread = len(scraper.warnings)
            details = scraper._fetch_details(job_url.rstrip("/").rsplit("/", 1)[-1])
            if details:
                post = JobPost(title="", company="", job_url=job_url, location=None).model_copy(update=details)
                rows.append({k: v for k, v in post.model_dump().items() if k == "job_url" or k in details})
            elif len(scraper.warnings) > unread and _BLOCKED in scraper.warnings[-1]:
                error = scraper.warnings.pop()
                break
        return DetailPages(rows, tried, error, len(scraper.warnings))
