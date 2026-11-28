"""Phase 2.3: does MinerU + heading normalisation + chunking work across resume layouts?

For every Synthetic Resume (eval/gen_resumes.py) checks against its ground truth:
  sections   share of expected sections (Summary, Skills, Experience, ...) found as `##`
  jobs       share of jobs that got their own chunk (h2=Experience, h3 contains the title)
  bullets    share of bullet texts present in some chunk (text lost / garbled by parsing)
MinerU output is cached in eval/data/resumes/<id>.mineru.md (delete to re-parse).

    uv run python -m eval.validate_resume_parsing
"""
import asyncio
import json
import re

from core.ingest.mineru_client import MinerUClient
from core.ingest.resume_markdown import chunk_resume
from eval.gen_resumes import RESUME_DIR


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def check(truth: dict, md: str) -> dict:
    r = truth["resume"]
    chunks = chunk_resume(md)
    h2s = {_norm(c.h2 or "") for c in chunks}
    expected = ["summary", "skills", "experience", "education"] + (["projects"] if r["projects"] else [])
    found = [s for s in expected if any(s in h for h in h2s)]
    job_chunks = [c for c in chunks if c.h2 and "experience" in _norm(c.h2) and c.h3]
    jobs_ok = [j for j in r["experience"]
               if sum(_norm(j["title"]) in _norm(c.h3) for c in job_chunks) >= 1]
    # a job is "merged" if its bullets live in a chunk headed by another job
    all_text = _norm(" ".join(c.text for c in chunks))
    bullets = [b for j in r["experience"] for b in j["bullets"]] + [b for p in r["projects"] for b in p["bullets"]]
    kept = [b for b in bullets if _norm(b)[:60] in all_text]
    return {
        "chunks": len(chunks),
        "sections": f"{len(found)}/{len(expected)}",
        "missing_sections": [s for s in expected if s not in found],
        "jobs": f"{len(jobs_ok)}/{len(r['experience'])}",
        "bullets": f"{len(kept)}/{len(bullets)}",
        "ok": len(found) == len(expected) and len(jobs_ok) == len(r["experience"]) and len(kept) == len(bullets),
    }


async def main() -> None:
    client = MinerUClient()
    rows = []
    for truth_path in sorted(RESUME_DIR.glob("*.json")):
        truth = json.loads(truth_path.read_text())
        cache = RESUME_DIR / f"{truth['id']}.mineru.md"
        if not cache.exists():
            f = RESUME_DIR / truth["file"]
            res = await client.parse(f.name, f.read_bytes())
            cache.write_text(res.markdown)
        md = cache.read_text()
        rows.append({"id": truth["id"], "layout": truth["layout"],
                     "headings_in_mineru": sum(l.startswith("#") for l in md.splitlines()), **check(truth, md)})

    cols = ["id", "layout", "headings_in_mineru", "chunks", "sections", "jobs", "bullets", "ok"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    for r in rows:
        if r["missing_sections"]:
            print(f"  {r['id']}: missing sections {r['missing_sections']}")
    print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} resumes fully correct")


if __name__ == "__main__":
    asyncio.run(main())
