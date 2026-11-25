"""MinerU Markdown -> Resume Chunks (rule-based, no LLM).

MinerU's heading levels are not reliable for resumes (checked 2026-11-16, see
eval/RESULTS.md): a PDF came back with sections and job titles all as `##`, and
some entries not marked at all; a DOCX came back with no `#` headings, only bold
lines. So before splitting we normalise headings:

  #   the candidate's name (first heading / first bold line before any section)
  ##  a known resume section (Skills, Work Experience, Education, ...), whatever
      its original form: `#` heading, whole-line bold, or a short ALL-CAPS line
  ### any other heading inside a section (a job, a degree, a project), including
      DOCX-style "**Job Title**   May 2025 - Present" lines

then split on #/##/### with MarkdownHeaderTextSplitter. Oversized chunks are split
on paragraphs; a resume that yields fewer than MIN_CHUNKS falls back to paragraphs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import MarkdownHeaderTextSplitter

MAX_CHUNK_CHARS = 2000
TARGET_CHUNK_CHARS = 1200
MIN_CHUNKS = 2

SECTION_NAMES = {
    "summary", "professional summary", "profile", "professional profile", "objective", "career objective",
    "about", "about me", "highlights", "qualifications", "summary of qualifications",
    "skills", "technical skills", "core competencies", "competencies", "key skills", "skills summary",
    "technologies", "tech stack", "tools",
    "experience", "work experience", "professional experience", "employment", "employment history",
    "work history", "relevant experience", "industry experience", "career history",
    "projects", "personal projects", "selected projects", "academic projects", "key projects",
    "education", "academic background", "education and training",
    "certifications", "certificates", "licenses", "licenses and certifications", "certifications and licenses",
    "awards", "honors", "honors and awards", "awards and honors", "achievements", "accomplishments",
    "publications", "research", "research experience", "patents", "presentations",
    "volunteer", "volunteering", "volunteer experience", "community involvement",
    "leadership", "leadership experience", "activities", "extracurricular activities",
    "languages", "interests", "hobbies", "references", "courses", "coursework", "relevant coursework",
    "training", "professional development", "affiliations", "memberships",
}

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BOLD_LINE = re.compile(r"^\s*(?:\*\*|__)(.+?)(?:\*\*|__)\s*:?\s*$")
# "**Job Title**   May 2025 – Present" / "**Degree** | 2021 - 2025"
_BOLD_PREFIX = re.compile(r"^\s*\*\*(.+?)\*\*(.*)$")
# email / profile link / URL; "Engineer @ Shopify" is not an email
_CONTACT = re.compile(r"\S@\S+\.\S|linkedin\.com|github\.com|https?://", re.IGNORECASE)
_PHONE_CANDIDATE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
# "2019 - 2023", "2021.06 - 2023.09": date ranges look like phone numbers to the pattern above
_DATE_RANGE = re.compile(r"(?:19|20)\d{2}\D.*(?:19|20)\d{2}")


def _is_contact(line: str) -> bool:
    if _CONTACT.search(line):
        return True
    return any(len(re.sub(r"\D", "", m.group())) >= 10 and not _DATE_RANGE.search(m.group())
               for m in _PHONE_CANDIDATE.finditer(line))


@dataclass
class ResumeChunk:
    h1: str | None
    h2: str | None
    h3: str | None
    text: str


def _plain(s: str) -> str:
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _section_key(s: str) -> str:
    return re.sub(r"[^a-z ]+", "", _plain(s).lower().replace("&", "and")).strip()


def _is_section(s: str) -> bool:
    return _section_key(s) in SECTION_NAMES


def _heading_candidate(line: str) -> str | None:
    """Text of a heading-looking line (any level), else None."""
    if m := _MD_HEADING.match(line):
        return m.group(2)
    if m := _BOLD_LINE.match(line):
        inner = m.group(1).strip()
        return None if inner.endswith(":") else inner
    if m := _BOLD_PREFIX.match(line):
        title, rest = m.group(1).strip(), _plain(m.group(2))
        # bold label followed by content ("**Languages:** Python, ...") is not a heading
        if not title.endswith(":") and len(rest) <= 40 and not rest.endswith("."):
            return f"{title} | {rest}" if rest.strip(" |") else title
        return None
    s = line.strip()
    if 2 < len(s) <= 40 and s.isupper() and _is_section(s):  # bare ALL CAPS section line
        return s
    return None


# marker making repeated headings unique, removed after splitting (the splitter drops
# non-printable characters, so it has to be printable)
_DUP = re.compile(r" \[\[dup\d+\]\]")


def normalize_headings(md: str, mark_duplicates: bool = False) -> str:
    out, seen_name, in_section = [], False, False
    seen: dict[str, int] = {}
    for line in md.splitlines():
        cand = _heading_candidate(line)
        if cand is None:
            out.append(line)
            continue
        text = _plain(cand).strip(" |")
        if _is_section(text):
            out.append(f"## {text.title() if text.isupper() else text}")
            in_section = True
        elif not seen_name and not in_section:
            out.append(f"# {text}")
            seen_name = True
        elif in_section:
            n = seen[text] = seen.get(text, 0) + 1
            out.append(f"### {text}" + (f" [[dup{n}]]" if mark_duplicates and n > 1 else ""))
        else:  # bold line between name and first section (e.g. a headline): keep as text
            out.append(text)
    return "\n".join(out)


def _paragraph_split(text: str, target: int = TARGET_CHUNK_CHARS) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > target:
            parts.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        parts.append(cur)
    return parts


def chunk_resume(md: str) -> list[ResumeChunk]:
    # the splitter merges neighbouring blocks with identical metadata, so two jobs with
    # the same title would become one chunk without the marker
    normalized = normalize_headings(md, mark_duplicates=True)
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False)
    chunks = []
    for doc in splitter.split_text(normalized):
        meta = {k: _DUP.sub("", v) for k, v in doc.metadata.items()}
        content = _DUP.sub("", doc.page_content)
        texts = [content] if len(content) <= MAX_CHUNK_CHARS else _paragraph_split(content)
        for t in texts:
            if t.strip():
                chunks.append(ResumeChunk(meta.get("h1"), meta.get("h2"), meta.get("h3"), t.strip()))
    if len(chunks) < MIN_CHUNKS:
        chunks = [ResumeChunk(None, None, None, t) for t in _paragraph_split(md)]
    return chunks


def strip_contact(md: str) -> str:
    """Resume without contact details, for Resume Match queries (ADR 0001)."""
    return "\n".join(l for l in md.splitlines() if not _is_contact(l)).strip()


def resume_match_query(md: str) -> str:
    """The Resume Match query: the whole Resume minus contact details and the candidate's
    name (the line normalize_headings recognises as `#`). Otherwise the raw Markdown is
    kept as is, so the query matches what the Resume Match weights were tuned on."""
    name = next((l[2:] for l in normalize_headings(md).splitlines() if l.startswith("# ")), None)
    lines = md.splitlines()
    if name:
        i = next((i for i, l in enumerate(lines) if name in l), None)
        if i is not None:
            del lines[i]
    return strip_contact("\n".join(lines))
