# Domain Docs

Single-context repo: one `GLOSSARY.md` at the root and the ADRs in `docs/adr/` (filenames name each decision).

## Before exploring

Read `GLOSSARY.md`, then every ADR touching the area you are about to work in.

## Use the glossary's vocabulary

When your output names a domain concept (an issue title, a refactor proposal, a hypothesis, a test name), use the term exactly as `GLOSSARY.md` defines it, in place of the synonyms it lists under _Avoid_.

A concept missing from the glossary is a signal: either you are inventing language the project does not use (reconsider), or there is a real gap (note it for `/domain-modeling`, which writes glossary entries and ADRs).

## Flag ADR conflicts

When your output contradicts an existing ADR, say so explicitly and argue for reopening it:

> _Contradicts ADR-0001 (explicit intent graph over ReAct agent), but worth reopening because…_
