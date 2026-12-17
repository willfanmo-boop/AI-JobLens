# Shared Milvus collections, with each resume upload versioned by its own resume_id

Resume Chunks for every Identity live in one `resume_chunks` collection, partitioned by an `owner_id` partition key. Each upload creates a new Resume row and a new `resume_id`, so the per-Identity collection (`Resume_{id}`) used under Chroma goes away and the old row is no longer overwritten in place. Retrieval filters on the Active Resume's `resume_id`. The swap therefore works like this: write the new Chunks, mark the new Resume Active, then delete the old Chunks and the old row. Search never sees an empty or half-written resume. We do not keep old Resumes as history, because they contain personal data and nothing needs them yet. Job Postings live in a `job_postings` collection keyed by the MySQL job primary key, so re-scrapes can upsert incrementally instead of rebuilding the whole collection.

## Considered Options

- **One collection per Identity**: rejected. Milvus caps the number of collections, and each collection carries a fixed resource cost.

## Consequences

- The original uploaded Resume File is stored next to its parsed Markdown, so a Resume can be re-parsed or re-chunked later without asking the user to upload it again. It is deleted together with its Resume when that Resume is replaced.
- There was no data migration at cutover. The Chroma store and every existing resume were discarded, since no real user data needed to be kept.
