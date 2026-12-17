# Explicit intent-routed graph instead of a ReAct tool-calling agent

_Partly superseded: stated constraints may also be a Target Role (ADR 0004), and a message may hold several Tasks (ADR 0005)._

The chat assistant is a LangGraph `StateGraph` with a `classify_intent` node that routes each question to a fixed retrieval path (Resume Lookup, Job Search, Resume Match, Market Analysis) followed by a `generate` node. We do not let the LLM choose tools in a ReAct loop. The old `create_agent` setup already ran on LangGraph, so moving to LangGraph alone would have changed nothing. What actually changes behavior is fixing the order of steps. In particular, Resume Match must always use the user's Active Resume as the query. It takes the whole Resume, strips contact details, and runs a single hybrid search over Job Postings. Any constraints stated in the question are applied as Job Filters, not mixed into the query. The ReAct agent often skipped this chaining. Market Analysis stays as a single node that wraps the existing pandas dataframe agent.

## Considered Options

- **Keep ReAct, rewritten as a hand-built StateGraph**: rejected; it is cosmetic and keeps the unreliable tool chaining.
- **Corrective RAG (grade results, rewrite query, retry)**: deferred until a retrieval evaluation set exists to prove it helps.
