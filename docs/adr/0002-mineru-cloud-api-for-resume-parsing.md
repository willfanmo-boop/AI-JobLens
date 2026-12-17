# MinerU cloud API for resume parsing, ingested asynchronously

We send uploaded resumes to MinerU's hosted cloud API to convert them to Markdown. We do not run MinerU locally and do not use an LLM to reformat extracted text. The project runs on a local Mac, and Docker there cannot use the Apple GPU, so a self-hosted MinerU would be slow and heavy. We accept that resume contents, which include name, phone number and email, leave our infrastructure and go to a third party. Because parsing is now a remote job that can take tens of seconds, resume ingestion is asynchronous. A new Resume becomes the Active Resume only after all its Chunks are indexed, and the previous Resume's Chunks are deleted only after that.

## Consequences

- If we ever have to keep personal data on our own servers, this decision must be revisited. The fallback is a self-hosted MinerU on a Linux GPU host.
- Ingestion now depends on MinerU's availability and quota, so a Resume can end up in a `failed` state that the user has to see.
