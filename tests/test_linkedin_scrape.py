"""Pins the LinkedIn scrape (#40): a random pause from the configured range before each detail page
(`/jobs/view/{id}`), no detail request for a Job Posting already in MySQL with a Job Description (it is
saved from its search card only), the guest search sorted by date (`sortBy=DD`), and proxies taken from
the injected proxy source. The result is shaped like JobSpy's `scrape_jobs` DataFrame.

The detail-page fetch of the Job Description backfill (#42) reads the detail page of each given Job Posting with
the same pause before each, and stops at the first 429, reporting it; another unreadable page is only counted.

Drives `LinkedInScrape`, and the Fetch Run's `JobBoardScrape` that routes LinkedIn to it, over a fake HTTP
transport that serves search pages and detail pages.
"""
from urllib.parse import parse_qs, urlparse

import requests
from requests.adapters import BaseAdapter

from core.fetch_run import JobBoardScrape
from core.linkedin_scrape import LinkedInScrape

SEARCH = "/jobs-guest/jobs/api/seeMoreJobPostings/search"


def _card(job_id: int) -> str:
    return (f'<div class="base-search-card" data-entity-urn="urn:li:jobPosting:{job_id}">'
            f'<h3 class="base-search-card__title">Backend Engineer {job_id}</h3>'
            f'<h4 class="base-search-card__subtitle"><a href="https://ca.linkedin.com/company/acme">Acme</a></h4>'
            f'<span class="job-search-card__location">Toronto, ON</span>'
            f'<time datetime="2026-12-30">1 day ago</time></div>')


def _detail(job_id: int) -> str:
    return (f'<div class="show-more-less-html__markup"><p>Build services for job {job_id}.</p></div>'
            '<ul><li class="description__job-criteria-item">'
            '<h3 class="description__job-criteria-subheader">Seniority level</h3>'
            '<span class="description__job-criteria-text">Entry level</span></li></ul>')


class FakeLinkedIn(BaseAdapter):
    """Serves `pages` search pages of 10 cards each (ids 1..10·pages), then an empty page, and a detail page
    for every id. Records every request as ("search", params) or ("detail", id), interleaved with
    ("pause", seconds) from the shared `events`."""

    def __init__(self, events, pages=1, status=200, detail_status=None):
        super().__init__()
        self.events, self.pages, self.status = events, pages, status
        self.detail_status = detail_status or {}  # job id: the status its detail page answers
        self.proxies_seen = []

    def send(self, request, **kwargs):
        url = urlparse(request.url)
        self.proxies_seen.append(kwargs.get("proxies"))
        response = requests.Response()
        response.status_code, response.url, response.request = 200, request.url, request
        if url.path == SEARCH:
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            self.events.append(("search", params))
            start = int(params.get("start", 0))
            page = start // 10
            body = "".join(_card(i) for i in range(start + 1, start + 11)) if page < self.pages \
                else "<!DOCTYPE html>\n\n<!---->"
            response.status_code = self.status
        else:
            job_id = int(url.path.rsplit("/", 1)[-1])
            self.events.append(("detail", job_id))
            body = _detail(job_id)
            response.status_code = self.detail_status.get(job_id, 200)
        response._content = body.encode()
        return response

    def close(self):
        pass


def _scrape(events, transport, known=frozenset(), pause=(3.0, 7.0), proxy_source=None, wanted=10):
    scrape = LinkedInScrape(proxy_source=proxy_source or (lambda: []), sleep=lambda s: events.append(("pause", s)),
                            transport=transport)
    return scrape(site_name=["linkedin"], search_term="software engineer", location="Canada",
                  results_wanted=wanted, hours_old=48, country_indeed="Canada", fetch_description=True,
                  known_job_urls=known, detail_pause_seconds=pause)


def _url(job_id: int) -> str:
    return f"https://www.linkedin.com/jobs/view/{job_id}"


def test_the_guest_search_is_sorted_by_date():
    events = []

    _scrape(events, FakeLinkedIn(events))

    searches = [params for kind, params in events if kind == "search"]
    assert searches and all(params["sortBy"] == "DD" for params in searches)
    assert searches[0]["f_TPR"] == "r172800"


def test_each_detail_page_is_preceded_by_a_pause_from_the_configured_range():
    events = []

    df = _scrape(events, FakeLinkedIn(events), pause=(3.0, 7.0))

    details = [i for i, (kind, _) in enumerate(events) if kind == "detail"]
    assert len(details) == 10
    for i in details:
        kind, seconds = events[i - 1]
        assert kind == "pause" and 3.0 <= seconds <= 7.0
    assert df["description"].str.contains("Build services").all()


def test_a_known_job_posting_with_a_job_description_gets_no_detail_request_and_no_pause():
    events = []

    df = _scrape(events, FakeLinkedIn(events), known={_url(2), _url(5)})

    assert sorted(job_id for kind, job_id in events if kind == "detail") == [1, 3, 4, 6, 7, 8, 9, 10]
    assert sum(kind == "pause" for kind, _ in events) == 8
    rows = df.set_index("job_url")
    assert len(rows) == 10
    assert rows.loc[_url(2), "description"] is None
    assert rows.loc[_url(2), "title"] == "Backend Engineer 2"
    assert rows.loc[_url(3), "job_level"] == "entry level"
    assert not df.attrs["warnings"]


def test_the_result_is_shaped_like_scrape_jobs():
    events = []

    df = _scrape(events, FakeLinkedIn(events, pages=2), wanted=20)

    assert len(df) == 20 and set(df["site"]) == {"linkedin"}
    assert df.attrs == {"errors": {}, "warnings": {}}


def test_a_blocked_search_page_is_reported_as_the_board_error():
    events = []

    df = _scrape(events, FakeLinkedIn(events, status=429))

    assert df.empty
    assert "429" in df.attrs["errors"]["linkedin"]


def test_requests_go_through_the_proxies_of_the_proxy_source():
    events = []
    transport = FakeLinkedIn(events)

    _scrape(events, transport, proxy_source=lambda: ["http://proxy.test:8080"])

    assert transport.proxies_seen and all(p and "http://proxy.test:8080" in p.values()
                                          for p in transport.proxies_seen)


def test_the_fetch_run_scrape_sends_linkedin_through_the_linkedin_scrape_it_was_built_with():
    """The proxy source is chosen where the Fetch Runner is built, not inside the Fetch Run."""
    events, others = [], []
    transport = FakeLinkedIn(events)
    scrape = JobBoardScrape(linkedin=LinkedInScrape(proxy_source=lambda: ["http://proxy.test:8080"],
                                                    sleep=lambda s: None, transport=transport),
                            others=lambda **kwargs: others.append(kwargs["site_name"]))

    scrape(site_name=["indeed"], search_term="devops")
    df = scrape(site_name=["linkedin"], search_term="devops", location="Canada", results_wanted=10,
                fetch_description=True, known_job_urls=set(), detail_pause_seconds=(0.0, 0.0))

    assert others == [["indeed"]]
    assert len(df) == 10 and "http://proxy.test:8080" in transport.proxies_seen[0].values()


def _descriptions(events, transport, job_ids, pause=(3.0, 7.0)):
    scrape = LinkedInScrape(proxy_source=lambda: [], sleep=lambda s: events.append(("pause", s)), transport=transport)
    return scrape.descriptions(job_urls=[_url(i) for i in job_ids], detail_pause_seconds=pause)


def test_the_detail_pages_of_the_given_job_postings_are_read_each_after_a_pause():
    events = []

    pages = _descriptions(events, FakeLinkedIn(events), [4, 9, 2])

    assert [e for e in events if e[0] == "detail"] == [("detail", 4), ("detail", 9), ("detail", 2)]
    assert [kind for kind, _ in events] == ["pause", "detail"] * 3
    assert all(3.0 <= seconds <= 7.0 for kind, seconds in events if kind == "pause")
    assert [r["job_url"] for r in pages.rows] == [_url(4), _url(9), _url(2)]
    assert "Build services for job 9." in pages.rows[1]["description"]
    assert pages.rows[1]["job_level"] == "entry level"
    assert (pages.tried, pages.error, pages.warnings) == (3, None, 0)


def test_a_429_on_a_detail_page_stops_the_fetch_and_is_reported():
    events = []

    pages = _descriptions(events, FakeLinkedIn(events, detail_status={9: 429}), [4, 9, 2])

    assert [e for e in events if e[0] == "detail"] == [("detail", 4), ("detail", 9)]
    assert [r["job_url"] for r in pages.rows] == [_url(4)]
    assert pages.tried == 2 and "429" in pages.error


def test_another_unreadable_detail_page_is_counted_and_the_fetch_goes_on():
    events = []

    pages = _descriptions(events, FakeLinkedIn(events, detail_status={4: 404}), [4, 9])

    assert [r["job_url"] for r in pages.rows] == [_url(9)]
    assert (pages.tried, pages.error, pages.warnings) == (2, None, 1)
