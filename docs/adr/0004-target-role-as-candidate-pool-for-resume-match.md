# Target Role narrows Resume Match through a candidate pool, not through the query

Resume Match used to drop any constraint that was not a Job Filter field. For "data engineering jobs that match my resume, remote only", the remote-only filter survived, but "data engineering" was lost, because the query is always the whole Resume. We now treat that part of a question as a Target Role. It is a hard constraint like a Job Filter, but it is matched by meaning, since the same kind of role goes by many titles ("Data Engineer", "Analytics Engineer", "ETL Developer"). Resume Match with a Target Role runs in two steps. First, a Job Search style hybrid search on the Target Role text, with the Job Filters applied, takes the top N postings as a candidate pool. Then the usual whole-Resume search runs restricted to that pool (`id in [pool]`). The Resume stays the only ranking signal, so the rule from ADR 0001 that the user's words are never mixed into the Resume query still holds. That ADR's statement that every stated constraint is a Job Filter does not: a Target Role is a second kind of constraint. When the pool yields fewer postings than k, the reply shows fewer and says so, rather than loosening the Target Role.

## Considered Options

- **Fuse a Resume search and a Target Role search with RRF**: rejected. It turns the Target Role into a ranking preference, so a strongly matching backend posting could still show up for "data engineering jobs". Users read that as a wrong answer.
- **Keyword match on the job title**: rejected. It misses synonymous titles.
- **Classify each Job Posting into a fixed role category at indexing, as a filterable field like `level`**: deferred. It is the most precise option, but it needs a category taxonomy and a backfill. Worth revisiting if Market Analysis needs counts per role category.

## Consequences

- The classifier extracts Target Role for both Job Search and Resume Match, and carries it across turns under the same rules as Job Filters. For Job Search it does not change retrieval (the role is already in the Search Query). It exists so that a follow-up such as "which of these match my resume?" keeps it.
- Pool size N is a setting in `config/retrieval.yaml`. It is tuned on Synthetic Resumes paired with Target Role questions, using two measures: Role conformance (the share of results that belong to the Target Role) and nDCG inside the pool.
