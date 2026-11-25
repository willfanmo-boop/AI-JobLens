"""Resume heading normalisation + chunking on the MinerU output shapes seen in practice."""
from core.ingest.resume_markdown import chunk_resume, normalize_headings, strip_contact

# PDF: MinerU flattened sections and job titles to `##`, two jobs share a title
PDF = """# JANE DOE

Toronto, ON | 555-0100 | jane@example.com | linkedin.com/in/jane

## SKILLS

Languages: Python, Go

## WORK EXPERIENCE

## Software Engineer

May 2024 – Present

Acme | Toronto

• Built the billing service.

## Software Engineer

Jan 2022 – Apr 2024

Globex | Toronto

• Migrated jobs to Kubernetes.

## EDUCATION

## B.Sc. Computer Science

University of Toronto | 2018 – 2022
"""

# DOCX: no `#` at all, bold lines, entry titles followed by dates on the same line
DOCX = """**JANE DOE**

Toronto, ON | 555-0100 | [jane@example.com](mailto:jane@example.com)

**Technical Skills**

**Languages:** Python, Go            **Cloud:** AWS

**Work Experience**

**Software Engineer**	    May 2024 – Present

*Acme | Toronto*

- Built the billing service.

**Data Analyst**	    Jan 2022 – Apr 2024

*Globex | Toronto*

- Wrote SQL dashboards.

**Education**

**B.Sc. Computer Science**	Sep 2018 – May 2022
"""


def _shape(md):
    return [(c.h2, c.h3) for c in chunk_resume(md)]


def test_pdf_flattened_headings_are_releveled():
    lines = [l for l in normalize_headings(PDF).splitlines() if l.startswith("#")]
    assert lines == ["# JANE DOE", "## Skills", "## Work Experience", "### Software Engineer",
                     "### Software Engineer", "## Education", "### B.Sc. Computer Science"]


def test_pdf_same_title_jobs_stay_separate_chunks():
    shape = _shape(PDF)
    assert shape.count(("Work Experience", "Software Engineer")) == 2
    texts = [c.text for c in chunk_resume(PDF) if c.h3 == "Software Engineer"]
    assert "Acme" in texts[0] and "Globex" in texts[1]
    assert not any("[[dup" in c.text or "[[dup" in (c.h3 or "") for c in chunk_resume(PDF))


def test_docx_bold_lines_become_headings():
    assert _shape(DOCX) == [
        (None, None),
        ("Technical Skills", None),
        ("Work Experience", "Software Engineer | May 2024 – Present"),
        ("Work Experience", "Data Analyst | Jan 2022 – Apr 2024"),
        ("Education", "B.Sc. Computer Science | Sep 2018 – May 2022"),
    ]


def test_bold_label_with_content_is_not_a_heading():
    # "**Languages:** Python, Go ..." is skills content, not an entry heading
    skills = next(c for c in chunk_resume(DOCX) if c.h2 == "Technical Skills")
    assert skills.h3 is None and "Python" in skills.text


def test_no_headings_falls_back_to_paragraphs():
    md = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(8))
    chunks = chunk_resume(md)
    assert len(chunks) >= 2 and all(c.h2 is None for c in chunks)


def test_oversized_section_is_split():
    md = "# A\n\n## Experience\n\n" + "\n\n".join("• " + "did things " * 40 for _ in range(10))
    chunks = chunk_resume(md)
    assert len(chunks) > 2 and all(len(c.text) <= 2000 for c in chunks)


def test_strip_contact():
    out = strip_contact(PDF)
    assert "555-0100" not in out and "jane@example.com" not in out and "linkedin" not in out
    assert "Built the billing service" in out

