# AI Job Platform

An AI career assistant that matches a user's resume against scraped job postings and answers job-market questions.

## Corpora

**Resume**:
A document the user uploads describing their own background; owned by exactly one Identity.
_Avoid_: CV, profile, user file

**Resume File**:
The original file (PDF or DOCX) a user uploaded, from which a Resume is parsed.
_Avoid_: attachment, upload

**Job Posting**:
A single job listing scraped from an external job board, shared by all users.
_Avoid_: Job, position, JD (when meaning the whole record)

**Expired Job Posting**:
A Job Posting posted more than 30 days ago. It is never offered by Job Search or Resume Match, but it is kept as market history.
_Avoid_: stale job, closed job, deleted job

**Job Description**:
The free-text body of a Job Posting, as scraped and before any cleaning.
_Avoid_: JD, content

**Job Section**:
A named, retained part of a Job Description kept after Noise is removed. The canonical set is Responsibilities, Requirements and optionally Preferred.
_Avoid_: segment, field

## Identity

**Identity**:
Whoever is making a request: either a registered user or an anonymous visitor. It owns Resumes and chat sessions.
_Avoid_: user (when an anonymous visitor is also meant), account

**Admin**:
A registered user whose role is "admin", granted by `scripts/grant_admin.py`. Only an Admin can start a Fetch Run by hand.
_Avoid_: superuser, staff

**Active Resume**:
The one Resume of an Identity that retrieval currently uses. A newly uploaded Resume replaces it only once fully indexed.
_Avoid_: current resume, latest resume

**Identity Merge**:
Transferring an anonymous visitor's Active Resume and chat sessions to the registered user they sign in as. If the user already has an Active Resume, theirs is kept and the anonymous one is discarded.
_Avoid_: account linking, migration

## Ingestion

**Watched Search**:
A single search term, with its location and job boards, kept on a standing list. Its new Job Postings are fetched again and again, so the corpus stays current without anyone asking. A group of related search terms is several Watched Searches, not one.
_Avoid_: fetch profile, search subscription, query

**Fetch Run**:
One small, frequent step of fetching: the few Watched Searches on job boards that are due to be fetched again, followed by indexing what they returned. A Watched Search on a job board is due a fixed time after it was last tried, whether or not that try succeeded, and each fetch looks back to its **Covered-Up-To** point. No single Fetch Run covers every Watched Search. On LinkedIn, unless it is in a **Board Pause**, a Fetch Run also fetches the Job Description of a few LinkedIn Job Postings saved without one.
_Avoid_: scrape, crawl, sync, job update, round

**Board Pause**:
A stretch of time after a job board blocked a fetch, during which no Watched Search is fetched on that job board. It lasts longer each time the job board blocks again before it has answered a fetch without blocking.
_Avoid_: cooldown, backoff, ban

**Covered-Up-To**:
The point in time, kept for each **Watched Search** on each job board, before which fetching is done and never looks again. It moves on when a fetch returns fewer Job Postings than it asked for, or asked for the most the job board allows; in the second case the least relevant Job Postings of that look-back are lost.
_Avoid_: last success, high-water mark, cursor

**Chunk**:
A unit of text that is embedded and retrieved on its own; a Resume yields several, a Job Posting yields exactly one (its Title plus all its Job Sections).
_Avoid_: document, snippet, passage

**Rule-based Extraction**:
Pulling Job Sections out of a Job Description by recognising its own section headings, without an LLM.
_Avoid_: parsing, preprocessing

**LLM Fallback Extraction**:
Pulling Job Sections out of a Job Description with an LLM, used only when Rule-based Extraction finds no recognisable headings. It selects original sentences verbatim and never rewrites them.
_Avoid_: LLM preprocessing, summarisation

**Noise**:
Parts of a Job Description that carry no information about the role itself, such as EEO statements, company marketing and boilerplate benefits.
_Avoid_: junk, filler

## Chat

**Task**:
One part of a user's chat message that a single Intent can answer, with its own Search Query, Job Filters and Target Role. A message holds one or more Tasks, answered together in one reply.
_Avoid_: sub-question, sub-query

**Intent**:
The category of a Task that decides which retrieval path answers it: Resume Lookup, Job Search, Resume Match or Market Analysis.
_Avoid_: route, tool choice

**Unanswered Part**:
A part of a user's message that the reply does not answer: either it depends on the results of another Task in the same message, or it is a Task beyond the most one reply answers. The reply names it and asks the user to send it on its own. A follow-up about results shown in an earlier reply is never an Unanswered Part; it is a Task.
_Avoid_: ignored part, leftover

**Resume Lookup**:
An Intent asking about the user's own background, answered only from their Resume.

**Job Search**:
An Intent asking for Job Postings matching criteria the user states in the question.

**Resume Match**:
An Intent asking for Job Postings that fit the user's Resume, where the Resume itself is the query.
_Avoid_: recommendation, job match

**Search Query**:
The self-contained text used for retrieval. It is the user's message verbatim when it stands on its own, and is otherwise completed only with words from earlier turns of the conversation.
_Avoid_: rewritten query, prompt

**Job Filter**:
A hard constraint on Job Posting attributes stated in a question, such as remote-only or a location, that excludes postings rather than changing their ranking.
_Avoid_: condition, criteria

**Target Role**:
The kind of role a question restricts Job Postings to, such as "data engineering". Like a Job Filter it excludes postings rather than changing their ranking, but it is matched by meaning, not by an exact attribute value.
_Avoid_: job type, category, title filter

**Shown Job Postings**:
The numbered Job Postings a reply presented, numbered once across all its Tasks. A positional reference such as "the second one" means the Shown Job Postings of the most recent reply that showed any.
_Avoid_: last results, job list

**Market Analysis**:
An Intent asking a statistical question across Job Postings, such as counts, distributions or common skills. It covers only non-expired postings unless the question explicitly asks about history or trends.
_Avoid_: stats, analytics

## Evaluation

**Evaluation Set**:
A fixed collection of queries, each paired with the Job Postings judged relevant to it, used to compare retrieval configurations.
_Avoid_: test set, benchmark, golden data

**Synthetic Resume**:
A fictional Resume written by an LLM for the Evaluation Set, so no real Identity's Resume is used for evaluation.
_Avoid_: fake resume, test resume
