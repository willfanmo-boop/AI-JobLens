# Issue tracker: GitHub

Issues and specs live as GitHub issues in willfanmo-boop/AI-JobLens; use `gh`. Only what is specific to this repo, or easy to get wrong, is written here.

- **Sub-issues**: `gh issue create --parent <parent> ...`, or `gh issue edit <parent> --add-sub-issue <child>`.
- **Blocking** uses GitHub's native issue dependencies, not a body line: `gh issue create --blocked-by <n>,<n> ...` or `gh issue edit <child> --add-blocked-by <blocker>`. An issue is unblocked when every blocker is closed.
- **Count open blockers**: `gh api repos/{owner}/{repo}/issues/<n> --jq .issue_dependencies_summary.blocked_by` (0 means startable). `gh issue view --json blockedBy` also lists closed blockers.
- **Close with an explanation**: `gh issue comment` first, then `gh issue close`. On an already-closed issue, `gh issue close --comment` drops the comment and still exits 0.

## Wayfinding operations

Used by `/wayfinder`.

- **Map**: one issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body.
- **Child ticket**: a sub-issue of the map, labelled `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`).
- **Frontier query**: the map's open sub-issues with no open blocker and no assignee; first in map order wins.
- **Claim**: `gh issue edit <n> --add-assignee @me`, the session's first write.
- **Resolve**: comment the answer, close the issue, then append a gist and link to the map's Decisions-so-far.
