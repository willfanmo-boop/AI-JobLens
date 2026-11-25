"""Turn a raw Job Description into the text of one Job Posting Chunk.

1. Rule-based Extraction: recognise the description's own section headings and
   keep only Job Sections (Responsibilities / Requirements / Preferred); Noise
   sections (company marketing, benefits, EEO, ...) are dropped.
2. LLM Fallback Extraction: only when rules find no usable section. The LLM is
   shown numbered sentences and may only return their numbers, so the output is
   verbatim by construction: it can select but never rewrite.
3. Raw fallback: if both fail, keep the cleaned description (truncated).
See GLOSSARY.md for the terms.
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SECTIONS = ("responsibilities", "requirements", "preferred")
SECTION_LABELS = {
    "responsibilities": "Responsibilities",
    "requirements": "Requirements",
    "preferred": "Preferred",
}
Method = Literal["rule", "llm", "raw"]

MIN_RULE_CHARS = 150      # below this, rule output is not trusted
MAX_LLM_UNITS = 400       # bound the fallback prompt
RAW_FALLBACK_CHARS = 4000

# ── heading classification ───────────────────────────────────────────────────
# Checked in order; first match wins. Phrases are matched as substrings of the
# normalised heading, so keep them specific; a leading "=" means exact match.
_HEADING_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("preferred", (
        "preferred", "nice to have", "nice-to-have", "bonus", "asset", "a plus",
        "desired", "good to have", "pluses", "extra credit",
    )),
    ("noise", (
        "about us", "who we are", "about the company", "company overview", "our company",
        "about the team", "our team", "meet the team",
        "benefit", "what we offer", "perks", "compensation", "salary", "pay range", "pay type",
        "in it for you", "why join", "why work", "why you'll love", "why you will love",
        "equal opportunit", "eeo", "diversity", "inclusion", "accommodation", "accessibility",
        "additional information", "how to apply", "application", "next steps", "hiring process",
        "interview process", "location", "job type", "employment type", "schedule", "work setting",
        "hours", "deadline", "start date", "our values", "life at", "culture", "overview",
        "privacy", "disclaimer", "note to", "recruit", "who are we", "talent community",
        "employment opportunities", "posted date", "address", "city", "country", "job family",
        "time type", "requisition", "automated processing", "existing contractor",
        "how and where we work", "additional job details", "=note", "=company",
    )),
    ("responsibilities", (
        "responsibilit", "what you'll do", "what you will do", "what you'll be doing",
        "what you will be doing", "what you’ll", "day to day", "day-to-day", "duties",
        "about the role", "the role", "your role", "role overview", "the opportunity",
        "your impact", "the impact", "what you'll work on", "what you will work on",
        "the job", "about the job", "position summary", "job summary", "mission", "key accountabilities",
        "in this role", "what will you do", "what will you be doing", "=you will",
        "=role", "role description", "position overview",
    )),
    ("requirements", (
        "qualification", "requirement", "what you bring", "what you'll bring", "what you will bring",
        "about you", "who you are", "what we look for", "what we're looking for",
        "what we are looking for", "you have", "you might be", "must have", "must-have",
        "skills", "experience", "you bring", "you are", "ideal candidate", "what you need",
        "what it takes", "competenc", "need to succeed", "education", "what do you need",
        "what you'll need", "what you will need", "=you",
    )),
]

_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_BOLD_LINE = re.compile(r"^(?:\*\*|__)(?P<h>[^*_\n]{2,80}?)(?:\*\*|__)\s*:?\s*$")
_BOLD_INLINE = re.compile(r"^(?:\*\*|__)(?P<h>[^*_\n]{2,60}?)\s*:?\s*(?:\*\*|__)\s*:?\s*(?P<rest>\S.*)$")
_MD_HEADING = re.compile(r"^#{1,6}\s+(?P<h>.{2,80}?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*(?:[-*•·▪◦‣]|\d{1,2}[.)])\s+")
# Noise sentences that often trail a section without a heading of their own
_NOISE_LINE = re.compile(
    r"equal (employment )?opportunit|e-?verify|export (control|law|administration)"
    r"|background check|accommodat|compensation (for|range|package)|salary range|pay range"
    r"|pay transparency|base (pay|salary)|\$\s?\d{2,3}[,.]?\d{0,3}\s?k?\b|privacy (policy|notice)"
    r"|race, colou?r|sexual orientation|veteran status|gender identity|national origin",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def _normalise_heading(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").lower()
    text = re.sub(r"[*_#:?!.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def classify_heading(text: str) -> str | None:
    """'responsibilities' | 'requirements' | 'preferred' | 'noise' | None (unknown)."""
    h = _normalise_heading(text)
    for label, phrases in _HEADING_RULES:
        if any(h == p[1:] if p.startswith("=") else p in h for p in phrases):
            return label
    return None


def _clean_line(line: str) -> str:
    line = _MD_ESCAPE.sub(r"\1", line)
    line = line.replace("**", "").replace("__", "")
    line = re.sub(r"^\*(?=\S)|(?<=\S)\*$", "", line.strip())  # *italic* wrappers
    if _BULLET.match(line):
        line = "- " + _BULLET.sub("", line, count=1)
    return re.sub(r"[ \t ]+", " ", line).strip()


def _as_heading(raw: str) -> tuple[str, str | None] | None:
    """Return (heading_text, trailing_content) if the line looks like a heading."""
    line = _MD_ESCAPE.sub(r"\1", raw).strip()
    if not line:
        return None
    for rx in (_MD_HEADING, _BOLD_LINE):
        m = rx.match(line)
        if m:
            return m.group("h").strip(), None
    m = _BOLD_INLINE.match(line)
    if m and classify_heading(m.group("h")) is not None:
        return m.group("h").strip(), m.group("rest").strip()
    words = line.split()
    if len(line) <= 60 and len(words) <= 8 and not _BULLET.match(line):
        if line.endswith(":") or (line.isupper() and any(c.isalpha() for c in line)):
            return line.rstrip(":").strip(), None
    return None


# ── result ───────────────────────────────────────────────────────────────────


@dataclass
class Extraction:
    method: Method
    sections: dict[str, list[str]] = field(default_factory=dict)
    raw_text: str | None = None  # only for method == "raw"

    def body(self) -> str:
        if self.method == "raw":
            return self.raw_text or ""
        parts = []
        for name in SECTIONS:
            lines = self.sections.get(name)
            if lines:
                parts.append(f"{SECTION_LABELS[name]}:\n" + "\n".join(lines))
        return "\n\n".join(parts)


def compose_chunk_text(title: str | None, company: str | None, extraction: Extraction) -> str:
    """The text of the single Chunk of a Job Posting: Title plus its Job Sections."""
    header = [f"Job Title: {title or 'Unknown'}"]
    if company:
        header.append(f"Company: {company}")
    return "\n".join(header) + "\n\n" + extraction.body()


# ── 1. rule-based ────────────────────────────────────────────────────────────


def rule_based_extraction(description: str) -> Extraction | None:
    sections: dict[str, list[str]] = {s: [] for s in SECTIONS}
    current: str | None = None  # None = preamble (treated as Noise)

    for raw in description.splitlines():
        heading = _as_heading(raw)
        if heading:
            text, rest = heading
            label = classify_heading(text)
            if label in SECTIONS:
                current = label
            elif label == "noise":
                current = "noise"
            elif current in SECTIONS:
                # unknown heading inside a section = sub-heading; keep it as content
                sections[current].append(_clean_line(text))
            if rest and current in SECTIONS:
                sections[current].append(_clean_line(rest))
            continue
        if current in SECTIONS:
            line = _clean_line(raw)
            if line and not _NOISE_LINE.search(line):
                sections[current].append(line)

    sections = {k: v for k, v in sections.items() if v}
    core_chars = sum(len(l) for k in ("responsibilities", "requirements") for l in sections.get(k, []))
    if core_chars < MIN_RULE_CHARS:
        return None
    return Extraction(method="rule", sections=sections)


# ── 2. LLM fallback ──────────────────────────────────────────────────────────


def split_units(description: str) -> list[str]:
    """Lines, with long paragraphs split into sentences; numbered for the LLM."""
    units = []
    for raw in description.splitlines():
        line = _clean_line(raw)
        if not line:
            continue
        if len(line) > 300 and not line.startswith("- "):
            units.extend(s.strip() for s in _SENTENCE_SPLIT.split(line) if s.strip())
        else:
            units.append(line)
    return units


class _SectionIndices(BaseModel):
    responsibilities: list[int] = Field(default_factory=list,
        description="Numbers of sentences describing what the person will do in the role.")
    requirements: list[int] = Field(default_factory=list,
        description="Numbers of sentences stating required skills, experience or education.")
    preferred: list[int] = Field(default_factory=list,
        description="Numbers of sentences stating optional / nice-to-have qualifications.")


_LLM_PROMPT = (
    "You classify sentences of a job posting. Each line below is prefixed with its number.\n"
    "Return the numbers of the lines that belong to each section:\n"
    "- responsibilities: what the person will do in the role\n"
    "- requirements: required skills, experience, education\n"
    "- preferred: optional or nice-to-have qualifications\n"
    "Leave out everything else: company description, team marketing, benefits, salary, "
    "location/schedule logistics, equal-opportunity and legal text, application instructions.\n"
    "Return numbers only; a line may appear in at most one section.\n\n"
)

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI

        _llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(_SectionIndices)
    return _llm


async def llm_fallback_extraction(description: str) -> Extraction | None:
    units = split_units(description)[:MAX_LLM_UNITS]
    if not units:
        return None
    numbered = "\n".join(f"[{i}] {u}" for i, u in enumerate(units))
    result: _SectionIndices = await _get_llm().ainvoke(_LLM_PROMPT + numbered)

    seen: set[int] = set()
    sections: dict[str, list[str]] = {}
    for name in SECTIONS:
        idx = sorted({i for i in getattr(result, name) if 0 <= i < len(units) and i not in seen})
        seen.update(idx)
        if idx:
            sections[name] = [units[i] for i in idx]  # verbatim: only original units
    if not sections:
        return None
    return Extraction(method="llm", sections=sections)


# ── entry point ──────────────────────────────────────────────────────────────


async def extract_job_sections(description: str | None) -> Extraction:
    description = description or ""
    extraction = rule_based_extraction(description)
    if extraction:
        return extraction
    try:
        extraction = await llm_fallback_extraction(description)
    except Exception:
        logger.exception("LLM Fallback Extraction failed; keeping raw description")
        extraction = None
    if extraction:
        return extraction
    logger.warning("No Job Sections found; using raw description")
    raw = "\n".join(split_units(description))[:RAW_FALLBACK_CHARS]
    return Extraction(method="raw", raw_text=raw)
