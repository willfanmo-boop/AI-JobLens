"""Check the Market Analysis planner on held-out questions (eval/data/market_planner.jsonl).

Each line names the expected op and the parameters that MUST be set; anything not
listed is not checked. Questions deliberately do not repeat the prompt's examples.
  title_any: at least one title keyword contains one of these (lowercase substring)
  require / measure: these skills appear in require_skills / measure_skills
  posted_within_days: [lo, hi] range
Run several times (temperature 0 is not fully deterministic):

    uv run python -m eval.run_market_planner [--repeat 3]
"""
import argparse
import asyncio

from core.market.planner import plan
from core.market.skills import resolve
from eval.common import DATA_DIR, read_jsonl

SET = DATA_DIR / "market_planner.jsonl"


def check(exp: dict, got) -> list[str]:
    errs = []
    if got.op != exp["op"]:
        return [f"op={got.op} (want {exp['op']})"]
    for k, v in exp.items():
        if k in ("q", "op"):
            continue
        if k == "title_any":
            kws = [t.lower() for t in got.title_keywords]
            if not any(w in t for t in kws for w in v):
                errs.append(f"title_keywords={got.title_keywords} (want one of {v})")
        elif k in ("require", "measure"):
            have = {resolve(s) for s in (got.require_skills if k == "require" else got.measure_skills)}
            if missing := [s for s in v if resolve(s) not in have]:
                errs.append(f"{k} missing {missing}")
        elif k == "posted_within_days":
            if not (got.posted_within_days and v[0] <= got.posted_within_days <= v[1]):
                errs.append(f"posted_within_days={got.posted_within_days} (want {v})")
        elif k == "compare_by" and v == "city":
            if got.compare_by != "city":
                errs.append(f"compare_by={got.compare_by} (want city)")
        else:
            g = getattr(got, k)
            if (g.lower() if isinstance(g, str) else g) != v:
                errs.append(f"{k}={g!r} (want {v!r})")
    return errs


async def main(repeat: int) -> None:
    items = read_jsonl(SET)
    sem = asyncio.Semaphore(8)

    async def one(it):
        async with sem:
            return await plan(it["q"])

    totals = []
    for r in range(repeat):
        plans = await asyncio.gather(*(one(it) for it in items))
        fails = [(it, e) for it, p in zip(items, plans) if (e := check(it, p))]
        totals.append(len(items) - len(fails))
        print(f"run {r + 1}: {len(items) - len(fails)}/{len(items)} correct")
        for it, e in fails:
            print(f"  ✗ {it['q']}\n      {'; '.join(e)}")
    print(f"\nmean {sum(totals) / len(totals):.1f}/{len(items)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    asyncio.run(main(ap.parse_args().repeat))
