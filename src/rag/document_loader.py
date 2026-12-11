"""Document loader and section-aware chunker for PDF, Markdown, and plain text files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple
from pypdf import PdfReader

from src.models import DocumentChunk

SECTION_PATTERN = re.compile(
    r"(?m)^\s*(?:"
    r"Section\s+[A-Z0-9]+(?:\.[0-9]+)*\s*[:\-].*|"
    r"Unit\s+[0-9]+\s*[:\-][^.\n]{2,55}$|"
    r"#{1,3}\s+.+"
    r")$"
)

INLINE_SECTION_SPLIT = re.compile(
    r"(?=Section\s+[A-Z0-9]+(?:\.[0-9]+)*\s*[:\-])"
)


def infer_doc_type(filename: str) -> str:
    lower = filename.lower()
    if "syllabus" in lower or "curriculum" in lower:
        return "syllabus"
    if "errata" in lower or "conflict" in lower or "addendum" in lower or "handout" in lower:
        return "errata"
    return "notes"


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_sections_from_page(page_text: str, default_section: str) -> List[Tuple[str, str]]:
    """Split a page into (section_title, section_body) tuples even when PDF extraction flattens newlines."""
    cleaned = _normalize_whitespace(page_text)
    if not cleaned:
        return []

    # First try line-based Markdown / Section headers
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    has_line_sections = any(SECTION_PATTERN.match(ln) for ln in lines)

    if has_line_sections:
        segments: List[Tuple[str, List[str]]] = []
        current_sec = default_section
        buffer: List[str] = []
        for ln in lines:
            if SECTION_PATTERN.match(ln):
                if buffer:
                    segments.append((current_sec, buffer))
                    buffer = []
                current_sec = ln.lstrip("#").strip()
            else:
                buffer.append(ln)
        if buffer:
            segments.append((current_sec, buffer))
        cleaned_segs = [(sec, " ".join(buf).strip()) for sec, buf in segments if buf]
        if len(cleaned_segs) > 1:
            cleaned_segs = [s for s in cleaned_segs if not (s[0] == default_section and len(s[1]) < 160)]
        return cleaned_segs

    # PDF text from ReportLab sometimes puts "Section X.Y: Title" inline with surrounding prose.
    parts = INLINE_SECTION_SPLIT.split(cleaned)
    if len(parts) > 1:
        results: List[Tuple[str, str]] = []
        # Leading text before first section header (e.g., document title banner)
        preamble = parts[0].strip()
        for idx, part in enumerate(parts[1:]):
            part = part.strip()
            # Extract header title up to the end of title phrase (line break or heuristic title boundary)
            lines_p = [l.strip() for l in part.split("\n") if l.strip()]
            first_line = lines_p[0] if lines_p else part
            # If the header and body merged on one line, split neatly
            header_match = re.match(
                r"^(Section\s+[A-Z0-9]+(?:\.[0-9]+)*\s*[:\-]\s*[A-Za-z0-9\*\-\(\)\'\s,&/]{3,65}?)(?=\s+[A-Z][a-z]+\s|[\n]|$)",
                part,
            )
            if len(lines_p) > 1 and len(first_line) <= 95:
                sec_title = first_line
                body = " ".join(lines_p[1:]).strip()
            elif header_match:
                sec_title = header_match.group(1).strip()
                body = part[len(sec_title):].strip()
            else:
                sec_title = first_line[:80].strip()
                body = part
            if idx == 0 and preamble and len(preamble) > 120:
                results.append((default_section, preamble))
            if body:
                results.append((sec_title, body))
        return results

    return [(default_section, cleaned)]


def _chunk_text(text: str, chunk_size: int = 680, overlap: int = 110) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""
    for sent in sentences:
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= chunk_size:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            # carry tail overlap
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            current = f"{tail} {sent}".strip() if tail else sent
    if current:
        chunks.append(current)
    return chunks


def load_document(
    filepath: Path,
    chunk_size: int = 680,
    chunk_overlap: int = 110,
) -> List[DocumentChunk]:
    """Load a single PDF, Markdown, or TXT file into section- & page-cited chunks."""
    filepath = Path(filepath)
    doc_name = filepath.name
    doc_type = infer_doc_type(doc_name)
    suffix = filepath.suffix.lower()

    pages: List[Tuple[int, str]] = []
    if suffix == ".pdf":
        reader = PdfReader(str(filepath))
        for i, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            pages.append((i, txt))
    elif suffix in {".md", ".txt"}:
        raw = filepath.read_text(encoding="utf-8", errors="ignore")
        explicit_pages = re.split(r"(?i)\[Page\s+(\d+)\]", raw)
        if len(explicit_pages) > 2:
            for idx in range(1, len(explicit_pages), 2):
                pnum = int(explicit_pages[idx])
                ptxt = explicit_pages[idx + 1]
                pages.append((pnum, ptxt))
        else:
            # Split long text files into logical ~1800-char pages
            step = 1800
            for idx in range(0, max(len(raw), 1), step):
                pages.append((idx // step + 1, raw[idx : idx + step]))
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Upload .pdf, .md, or .txt files.")

    chunks: List[DocumentChunk] = []
    last_section = "General Overview"
    for page_num, page_text in pages:
        sections = _extract_sections_from_page(page_text, default_section=last_section)
        c_idx = 0
        for sec_title, sec_body in sections:
            last_section = sec_title
            sub_chunks = _chunk_text(sec_body, chunk_size=chunk_size, overlap=chunk_overlap)
            for sub in sub_chunks:
                c_idx += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_name}::p{page_num}::c{c_idx}",
                        doc_name=doc_name,
                        doc_type=doc_type,
                        page=page_num,
                        section=sec_title,
                        text=sub,
                    )
                )
    return chunks


def load_directory(
    directory: Path,
    exclude_files: List[str] | None = None,
    chunk_size: int = 680,
    chunk_overlap: int = 110,
) -> List[DocumentChunk]:
    """Load all supported documents in a folder."""
    excluded = {name.lower() for name in (exclude_files or [])}
    all_chunks: List[DocumentChunk] = []
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".txt"}:
            if path.name.lower() in excluded:
                continue
            all_chunks.extend(load_document(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
