"""Generate Synthetic Resumes (GLOSSARY.md) for Phase 2 evaluation.

One LLM call per persona returns a structured resume; it is then rendered to a real
file in one of four layouts, so the same set tests both ingestion (MinerU parsing +
heading normalisation, eval/validate_resume_parsing.py) and Resume Match retrieval
(eval/run_resume_match.py):

  docx-styles   Word Heading 1/2/3 styles
  docx-bold     bold paragraphs as headings (what most people do in Word)
  pdf-single    single-column PDF
  pdf-two-col   two-column PDF (skills/education left, experience right)

Writes eval/data/resumes/<id>.<docx|pdf> and <id>.json (the ground truth).

    uv run python -m eval.gen_resumes [--seed 7]
"""
import argparse
import asyncio
import json
import random

import docx
import pymupdf
from docx.shared import Pt
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from eval.common import DATA_DIR

RESUME_DIR = DATA_DIR / "resumes"
LAYOUTS = ["docx-styles", "docx-bold", "pdf-single", "pdf-two-col"]

# Mostly roles the frozen Job Posting snapshot covers (Toronto/Vancouver tech), plus
# two with few matching postings to see how Resume Match degrades.
PERSONAS = [
    ("backend", "mid-level backend engineer, Java/Spring and Kafka, fintech, 5 years"),
    ("frontend", "frontend developer, React/TypeScript, design systems, 3 years"),
    ("data-eng", "senior data engineer, Spark/Airflow/Snowflake on AWS, 7 years"),
    ("ml-eng", "machine learning engineer, PyTorch, LLM fine-tuning and RAG, 4 years"),
    ("devops", "DevOps / SRE, Kubernetes, Terraform, observability, 6 years"),
    ("new-grad", "new grad software engineer, CS degree, internships in Python and web dev"),
    ("embedded", "embedded / FPGA engineer, Verilog, C, hardware bring-up, 5 years"),
    ("data-analyst", "data analyst, SQL, Tableau/Power BI, Python, retail analytics, 3 years"),
    ("mobile", "mobile developer, Swift/iOS and Kotlin/Android, 4 years"),
    ("product-manager", "technical product manager, B2B SaaS, ex-engineer, 8 years"),
]


class SkillGroup(BaseModel):
    group: str = Field(description="e.g. 'Languages'")
    items: list[str]


class Job(BaseModel):
    title: str
    company: str
    location: str
    start: str = Field(description="e.g. 'Mar 2021'")
    end: str = Field(description="e.g. 'Present' or 'Jan 2024'")
    bullets: list[str] = Field(description="3-5 achievement bullets with concrete tools and numbers")


class Project(BaseModel):
    name: str
    tech: str
    bullets: list[str] = Field(description="1-3 bullets")


class Degree(BaseModel):
    degree: str
    school: str
    years: str


class SyntheticResume(BaseModel):
    name: str
    email: str
    phone: str
    location: str = Field(description="a Canadian city")
    summary: str = Field(description="2-3 sentences")
    skills: list[SkillGroup] = Field(description="3-5 skill groups")
    experience: list[Job] = Field(description="2-4 jobs, most recent first")
    projects: list[Project] = Field(description="0-2 projects")
    education: list[Degree] = Field(description="1-2 degrees")


PROMPT = """Write a realistic, fictional resume for this candidate: {persona}.
English, North American style, plausible companies (may be real or invented), concrete
tools and metrics in bullets. Use a fictional name, a @example.com email and a 555 phone number."""


# ------------------------------------------------------------------ renderers

def _sections(r: SyntheticResume):
    """(section title, list of (entry heading or None, lines)) in display order."""
    yield "Summary", [(None, [r.summary])]
    yield "Skills", [(None, [f"{g.group}: {', '.join(g.items)}" for g in r.skills])]
    yield "Experience", [(f"{j.title} | {j.start} – {j.end}", [f"{j.company} | {j.location}", *[f"• {b}" for b in j.bullets]])
                         for j in r.experience]
    if r.projects:
        yield "Projects", [(f"{p.name} | {p.tech}", [f"• {b}" for b in p.bullets]) for p in r.projects]
    yield "Education", [(d.degree, [f"{d.school} | {d.years}"]) for d in r.education]


def _contact(r: SyntheticResume) -> str:
    return f"{r.location} | {r.phone} | {r.email}"


def render_docx(r: SyntheticResume, path, use_styles: bool) -> None:
    d = docx.Document()

    def heading(text, level):
        if use_styles:
            d.add_heading(text, level=level)
        else:
            run = d.add_paragraph().add_run(text.upper() if level == 1 else text)
            run.bold, run.font.size = True, Pt({0: 18, 1: 13, 2: 11}[level])

    heading(r.name, 0)
    d.add_paragraph(_contact(r))
    for title, entries in _sections(r):
        heading(title, 1)
        for entry, lines in entries:
            if entry:
                heading(entry, 2)
            for line in lines:
                if line.startswith("• "):
                    d.add_paragraph(line[2:], style="List Bullet")
                else:
                    d.add_paragraph(line)
    d.save(path)


_CSS = """
body { font-family: sans-serif; font-size: 9.5pt; }
h1 { font-size: 18pt; margin: 0 0 2pt 0; }
h2 { font-size: 11.5pt; text-transform: uppercase; border-bottom: 1px solid #333; margin: 8pt 0 3pt 0; }
h3 { font-size: 10pt; margin: 5pt 0 1pt 0; }
p, li { margin: 1pt 0; }
"""


def _html(r: SyntheticResume, sections) -> str:
    out = []
    for title, entries in sections:
        out.append(f"<h2>{title}</h2>")
        for entry, lines in entries:
            if entry:
                out.append(f"<h3>{entry}</h3>")
            bullets = [l[2:] for l in lines if l.startswith("• ")]
            out += [f"<p>{l}</p>" for l in lines if not l.startswith("• ")]
            if bullets:
                out.append("<ul>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>")
    return "".join(out)


def render_pdf(r: SyntheticResume, path, two_col: bool) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # US letter
    header = f"<h1>{r.name}</h1><p>{_contact(r)}</p>"
    page.insert_htmlbox(pymupdf.Rect(40, 30, 572, 80), header, css=_CSS)
    secs = list(_sections(r))
    if two_col:
        left = [s for s in secs if s[0] in ("Skills", "Education")]
        right = [s for s in secs if s[0] not in ("Skills", "Education")]
        boxes = [(pymupdf.Rect(40, 85, 215, 760), left), (pymupdf.Rect(230, 85, 572, 760), right)]
    else:
        boxes = [(pymupdf.Rect(40, 85, 572, 760), secs)]
    for rect, part in boxes:
        spare, _ = page.insert_htmlbox(rect, _html(r, part), css=_CSS, scale_low=0.5)
        if spare < 0:
            raise RuntimeError(f"{path.name}: content does not fit on one page")
    doc.save(path)
    doc.close()


# ------------------------------------------------------------------ main

async def main(seed: int) -> None:
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8).with_structured_output(SyntheticResume)
    rng = random.Random(seed)
    layouts = (LAYOUTS * 3)[:len(PERSONAS)]
    rng.shuffle(layouts)
    results = await asyncio.gather(*(llm.ainvoke(PROMPT.format(persona=p)) for _, p in PERSONAS))
    for (pid, persona), layout, r in zip(PERSONAS, layouts, results):
        path = RESUME_DIR / f"{pid}.{'docx' if layout.startswith('docx') else 'pdf'}"
        if layout.startswith("docx"):
            render_docx(r, path, use_styles=layout == "docx-styles")
        else:
            render_pdf(r, path, two_col=layout == "pdf-two-col")
        truth = {"id": pid, "persona": persona, "layout": layout, "file": path.name, "resume": r.model_dump()}
        (RESUME_DIR / f"{pid}.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False))
        print(f"{pid:16s} {layout:12s} -> {path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    asyncio.run(main(ap.parse_args().seed))
