# A message splits into independent Tasks that run in parallel; dependent parts are left unanswered

ADR 0001 routed each message to exactly one Intent, so a compound message such as "what was my last job, and are there backend jobs in Toronto?" silently lost all but one part. The classifier now splits a message into Tasks in a single structured-output call. It lists every independent Task it finds, in message order, with no limit on the number. Each Task has its own Intent, Search Query, Job Filters and Target Role, and the same Intent may appear more than once. Every Task's retrieval runs in parallel through LangGraph `Send`. The answer is generated in batches of at most N Tasks (configurable, default 5). Batches run in parallel, each with one answer LLM call, and their outputs are joined in Task order into one reply. Job Postings are numbered once across the whole reply, so "the second one" in a later turn points to a single posting. A part that depends on another Task's results is not answered. An example is "which skills do those jobs require most?" (Market Analysis over Resume Match output). Such a part is recorded as an Unanswered Part, and the reply asks the user to send it on its own. Tasks beyond a hard limit (configurable, default 15) also become Unanswered Parts, using their Search Query as the text. The flow of each Task is still fixed by its Intent, so ADR 0001's reasons for rejecting a ReAct agent still apply.

## Considered Options

- **Single Intent plus an Unanswered Part notice only**: rejected. It is safe, but it answers independent compound questions badly, even though they are cheap to support.
- **A fixed 1–3 Tasks enforced in the classifier prompt**: rejected. The LLM had to count, and every part beyond the third had to be re-asked by the user, even though it had already been understood.
- **A loop that extracts one Task per LLM call until none is left**: rejected. It costs one serial LLM call per Task plus one to stop. It also cannot assign a constraint such as "remote" across Tasks it has not seen yet, and it still needs a maximum number of iterations.
- **A serial second round that hands the unused Search Queries back to the LLM**: rejected. The Tasks are already fully extracted, so the extra LLM call adds nothing, and the second round doubles latency. Batches of the answer step run in parallel instead.
- **No limit on the answer step**: rejected. One answer call over many Tasks gets a very large context and a reply that is hard to read. The batch size N bounds each call, and the hard limit bounds cost when someone pastes a long list of questions.
- **A planner that orders dependent Tasks and feeds one Task's results into the next**: deferred. It is an order of magnitude more complex, and no logged conversations yet show how often dependent questions occur. Revisit when Unanswered Parts show up often in real chats.

## Consequences

- The classifier's structured output becomes a list of Tasks plus the Unanswered Parts, so it now also decides which Job Filters apply to which Task. This is a new source of error.
- Each Unanswered Part records why it was not answered: `dependent` (decided by the classifier) or `over_limit` (decided by code). Only `dependent` parts measure the classifier.
- Answer batches cannot see one another. The first batch writes the opening, the last batch lists the Unanswered Parts, and job numbering continues from one batch to the next.
- LLM calls per turn are 1 + ⌈Tasks / N⌉. With five Tasks or fewer, which covers almost every message, a turn makes one classifier call and one answer call, as today.
- A positional reference ("the second one") resolves to the Shown Job Postings of the most recent reply that showed any. Replies without postings in between are skipped. The classifier must therefore see the job ids and titles of earlier replies, not only their truncated text.
- Splitting must not make single-Intent messages worse. The compound-message Evaluation Set includes single-Task messages as a regression check.
