"""
parsing.py: Stage 1 of indexing.

PDF  ->  lines with page numbers  ->  sections (by heading)

A "section" is a heading path plus the body text under it:
    {"path": ["4. Attendance", "4.2 Medical Leave"], "page": 12, "body": "..."}
"""

import re

import pymupdf4llm

from config import MIN_BODY_CHARS

# Markdown headings produced by the PDF parser, e.g. "## 4.2 Medical Leave"
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

# Fallback for PDFs whose headings aren't detected as markdown: "4.2 Medical Leave"
NUM_HEADING = re.compile(r"^\**\s*(\d+(?:\.\d+)*)[.)]?\s+([A-Z].{0,80}?)\**\s*$")


def load_lines(pdf_path: str):
    """Convert a PDF to markdown and return a list of (page_number, line)."""
    pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    lines = []
    for page_no, page in enumerate(pages, start=1):
        for line in page["text"].splitlines():
            lines.append((page_no, line))
    return lines


def detect_heading(line: str):
    """Return (level, title) if the line looks like a heading, otherwise None."""
    m = MD_HEADING.match(line)
    if m:
        return len(m.group(1)), m.group(2).replace("**", "").strip()

    stripped = line.strip()
    m = NUM_HEADING.match(stripped)
    # Short lines that don't end like a sentence are probably headings, not list items
    if m and not stripped.rstrip("*").endswith((".", ",", ";", ":")):
        number, title = m.group(1), m.group(2).strip()
        level = number.count(".") + 1        # "4" -> 1, "4.2" -> 2, "4.2.1" -> 3
        return level, f"{number} {title}"
    return None


def _make_section(stack, buf, start_page):
    body = "\n".join(buf).strip()
    if len(body) < MIN_BODY_CHARS:
        return None
    return {"path": [title for _, title in stack], "page": start_page, "body": body}


def parse_sections(lines):
    """
    Walk through the lines once, tracking the heading hierarchy.
    Every time a new heading appears, the text collected so far is saved as a section.
    """
    sections = []
    stack = []            # current heading hierarchy: [(level, title), ...]
    buf = []              # body lines collected since the last heading
    start_page = 1

    for page_no, line in lines:
        heading = detect_heading(line)
        if heading:
            section = _make_section(stack, buf, start_page)
            if section:
                sections.append(section)
            buf = []

            level, title = heading
            while stack and stack[-1][0] >= level:   # drop siblings and deeper headings
                stack.pop()
            stack.append((level, title))
            start_page = page_no
        else:
            if not buf and not stack:                # text before the first heading
                start_page = page_no
            buf.append(line)

    section = _make_section(stack, buf, start_page)
    if section:
        sections.append(section)
    return sections