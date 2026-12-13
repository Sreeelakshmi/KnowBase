"""
Module 1: Document Upload and Processing.

Extracts text from PDF, DOCX, and TXT files while preserving page numbers,
section headings, paragraph boundaries, and sentence records using purely
deterministic string-processing rules (no NLP libraries).
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union


# Common abbreviations that end with a period and must not trigger a sentence split.
ABBREVIATIONS = (
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.", "Ph.D.",
    "e.g.", "i.e.", "etc.", "vs.", "Fig.", "Eq.", "No.", "Vol.",
    "Ch.", "Sec.", "Ref.", "al.", "U.S.", "U.K.", "Inc.", "Ltd.",
)

# Deterministic heading patterns.
NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?)\s+[A-Z][^\n]{1,95}$")
MARKDOWN_HEADING_RE = re.compile(r"^#{1,4}\s+.+$")
ROMAN_HEADING_RE = re.compile(r"^[IVXLCDM]+\.\s+[A-Z][^\n]{1,95}$")


@dataclass
class SentenceRecord:
    """A single indexed sentence with complete source provenance."""

    sentence_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section: str
    paragraph_id: str
    text: str
    word_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParagraphRecord:
    """A cleaned paragraph linked to its page and section."""

    paragraph_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section: str
    text: str
    word_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PageContent:
    """Raw and cleaned text extracted for a single page."""

    page_number: int
    raw_text: str
    cleaned_text: str
    sections: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProcessedDocument:
    """Complete structured output produced by DocumentProcessor."""

    doc_id: str
    doc_name: str
    file_type: str
    extractor_used: str
    raw_text: str
    cleaned_text: str
    pages: List[PageContent]
    paragraphs: List[ParagraphRecord]
    sentences: List[SentenceRecord]
    sections: List[str]
    stats: Dict[str, Any]
    processed_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "file_type": self.file_type,
            "extractor_used": self.extractor_used,
            "raw_text": self.raw_text,
            "cleaned_text": self.cleaned_text,
            "pages": [p.to_dict() for p in self.pages],
            "paragraphs": [p.to_dict() for p in self.paragraphs],
            "sentences": [s.to_dict() for s in self.sentences],
            "sections": list(self.sections),
            "stats": dict(self.stats),
            "processed_at": self.processed_at,
        }


class DocumentProcessingError(Exception):
    """Raised when an uploaded document cannot be parsed or is empty."""


class DocumentProcessor:
    """
    Deterministic document processor for PDF, DOCX, and TXT files.

    Uses PyMuPDF (fitz) when available with pdfplumber/pypdf fallback for PDF,
    python-docx with pure-Python XML fallback for DOCX, and standard text I/O
    for TXT files. All text cleaning, heading detection, and sentence splitting
    are performed via explicit string-processing rules.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

    def process_file(
        self,
        file_source: Union[str, bytes, BinaryIO],
        filename: Optional[str] = None,
    ) -> ProcessedDocument:
        """
        Process a document from a filesystem path, raw bytes, or file-like object.
        """
        raw_bytes, resolved_name = self._read_source(file_source, filename)
        ext = os.path.splitext(resolved_name)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file format '{ext}'. Supported formats: PDF, DOCX, TXT."
            )
        if not raw_bytes:
            raise DocumentProcessingError(f"Uploaded file '{resolved_name}' is empty.")

        doc_id = self._build_doc_id(resolved_name, raw_bytes)

        if ext == ".pdf":
            page_blocks, extractor = self._extract_pdf_pages(raw_bytes)
        elif ext == ".docx":
            page_blocks, extractor = self._extract_docx_pages(raw_bytes)
        else:
            page_blocks, extractor = self._extract_txt_pages(raw_bytes)

        if not any(block["text"].strip() for block in page_blocks):
            raise DocumentProcessingError(
                f"No readable text could be extracted from '{resolved_name}'."
            )

        return self._structure_document(
            doc_id=doc_id,
            doc_name=resolved_name,
            file_type=ext.lstrip(".").upper(),
            extractor_used=extractor,
            page_blocks=page_blocks,
        )

    # ------------------------------------------------------------------
    # Source reading & format extractors
    # ------------------------------------------------------------------

    @staticmethod
    def _read_source(
        file_source: Union[str, bytes, BinaryIO],
        filename: Optional[str],
    ) -> Tuple[bytes, str]:
        if isinstance(file_source, str):
            if not os.path.exists(file_source):
                raise DocumentProcessingError(f"File not found: {file_source}")
            with open(file_source, "rb") as f:
                return f.read(), filename or os.path.basename(file_source)

        if isinstance(file_source, (bytes, bytearray)):
            if not filename:
                raise DocumentProcessingError("Filename is required when passing raw bytes.")
            return bytes(file_source), filename

        # File-like object (e.g., Streamlit UploadedFile or io.BytesIO)
        resolved_name = filename or getattr(file_source, "name", None)
        if not resolved_name:
            raise DocumentProcessingError("Filename is required for stream input.")
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        data = file_source.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        return data, resolved_name

    @staticmethod
    def _build_doc_id(doc_name: str, raw_bytes: bytes) -> str:
        digest = hashlib.sha1(raw_bytes).hexdigest()[:8]
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", os.path.splitext(doc_name)[0]).strip("_").lower()
        slug = slug[:24] or "document"
        return f"{slug}_{digest}"

    def _extract_pdf_pages(self, raw_bytes: bytes) -> Tuple[List[Dict[str, Any]], str]:
        # 1. Preferred: PyMuPDF (fitz)
        try:
            import fitz  # type: ignore

            pages: List[Dict[str, Any]] = []
            with fitz.open(stream=raw_bytes, filetype="pdf") as pdf:
                for idx, page in enumerate(pdf, start=1):
                    text = page.get_text("text") or ""
                    pages.append({
                        "page_number": idx,
                        "text": text,
                        "styled_lines": None,
                    })
            return pages, "PyMuPDF (fitz)"
        except ImportError:
            pass
        except Exception as exc:
            raise DocumentProcessingError(f"PyMuPDF failed to read PDF: {exc}") from exc

        # 2. Fallback: pdfplumber
        try:
            import pdfplumber  # type: ignore

            pages = []
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                for idx, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    pages.append({
                        "page_number": idx,
                        "text": text,
                        "styled_lines": None,
                    })
            return pages, "pdfplumber"
        except ImportError:
            pass
        except Exception as exc:
            raise DocumentProcessingError(f"pdfplumber failed to read PDF: {exc}") from exc

        # 3. Fallback: pypdf
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({
                    "page_number": idx,
                    "text": text,
                    "styled_lines": None,
                })
            return pages, "pypdf"
        except ImportError as exc:
            raise DocumentProcessingError(
                "No PDF backend available. Install PyMuPDF, pdfplumber, or pypdf."
            ) from exc
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to parse PDF: {exc}") from exc

    def _extract_docx_pages(self, raw_bytes: bytes) -> Tuple[List[Dict[str, Any]], str]:
        # 1. Preferred: python-docx
        try:
            import docx  # type: ignore

            document = docx.Document(io.BytesIO(raw_bytes))
            pages: List[List[Tuple[str, bool]]] = [[]]

            for para in document.paragraphs:
                text = para.text.strip()
                style_name = (para.style.name or "") if para.style else ""
                is_heading = style_name.lower().startswith("heading") or style_name.lower() == "title"
                # Check explicit page break XML runs
                has_break = any(
                    br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page"
                    for br in para._element.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br")
                )
                if has_break and pages[-1]:
                    pages.append([])
                if text:
                    pages[-1].append((text, is_heading))

            for table in document.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        pages[-1].append((" | ".join(cells) + ".", False))

            return self._pack_styled_pages(pages), "python-docx"
        except ImportError:
            pass
        except Exception as exc:
            raise DocumentProcessingError(f"python-docx failed to read DOCX: {exc}") from exc

        # 2. Pure-Python XML fallback via zipfile (no external library required)
        try:
            return self._extract_docx_via_xml(raw_bytes), "stdlib-zipfile-xml"
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to parse DOCX file: {exc}") from exc

    def _extract_docx_via_xml(self, raw_bytes: bytes) -> List[Dict[str, Any]]:
        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise DocumentProcessingError("Invalid DOCX archive: missing word/document.xml.")
            xml_bytes = zf.read("word/document.xml")

        root = ET.fromstring(xml_bytes)
        body = root.find(f"{w_ns}body")
        if body is None:
            return [{"page_number": 1, "text": "", "styled_lines": []}]

        pages: List[List[Tuple[str, bool]]] = [[]]
        for child in body:
            tag = child.tag
            if tag == f"{w_ns}p":
                # Detect page break
                has_break = any(
                    br.get(f"{w_ns}type") == "page"
                    for br in child.findall(f".//{w_ns}br")
                )
                if has_break and pages[-1]:
                    pages.append([])

                p_style = child.find(f"{w_ns}pPr/{w_ns}pStyle")
                style_val = p_style.get(f"{w_ns}val", "") if p_style is not None else ""
                is_heading = style_val.lower().startswith("heading") or style_val.lower() == "title"

                texts = [t.text for t in child.findall(f".//{w_ns}t") if t.text]
                line = "".join(texts).strip()
                if line:
                    pages[-1].append((line, is_heading))
            elif tag == f"{w_ns}tbl":
                for tr in child.findall(f"{w_ns}tr"):
                    cell_texts = []
                    for tc in tr.findall(f"{w_ns}tc"):
                        parts = [t.text for t in tc.findall(f".//{w_ns}t") if t.text]
                        cell_str = "".join(parts).strip()
                        if cell_str:
                            cell_texts.append(cell_str)
                    if cell_texts:
                        pages[-1].append((" | ".join(cell_texts) + ".", False))

        return self._pack_styled_pages(pages)

    @staticmethod
    def _pack_styled_pages(pages: List[List[Tuple[str, bool]]]) -> List[Dict[str, Any]]:
        packed: List[Dict[str, Any]] = []
        for idx, items in enumerate(pages, start=1):
            text = "\n\n".join(line for line, _ in items)
            packed.append({
                "page_number": idx,
                "text": text,
                "styled_lines": items,
            })
        return packed

    @staticmethod
    def _extract_txt_pages(raw_bytes: bytes) -> Tuple[List[Dict[str, Any]], str]:
        decoded = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            decoded = raw_bytes.decode("utf-8", errors="replace")

        normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")
        raw_pages = normalized.split("\f") if "\f" in normalized else [normalized]
        pages = [
            {"page_number": idx, "text": page_text, "styled_lines": None}
            for idx, page_text in enumerate(raw_pages, start=1)
            if page_text.strip()
        ]
        if not pages:
            pages = [{"page_number": 1, "text": normalized, "styled_lines": None}]
        return pages, "text-io"

    # ------------------------------------------------------------------
    # Cleaning, section detection, paragraph & sentence segmentation
    # ------------------------------------------------------------------

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize characters and remove formatting artifacts without NLP."""
        if not text:
            return ""
        # Normalize common smart punctuation to ASCII
        replacements = {
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2013": "-",
            "\u2014": "-",
            "\u00a0": " ",
            "\u200b": "",
            "\ufeff": "",
        }
        for src, dst in replacements.items():
            text = text.replace(src, dst)

        # Rejoin words hyphenated across line breaks (e.g., "knowl-\nedge" -> "knowledge")
        text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
        # Remove control characters except newlines and tabs
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Collapse horizontal whitespace on each line
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        # Collapse 3+ consecutive blank lines into 2
        joined = "\n".join(lines)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()

    @staticmethod
    def is_heading(line: str, explicit_heading: bool = False) -> bool:
        """Deterministic rule-based heading detector."""
        stripped = line.strip()
        if not stripped:
            return False
        if explicit_heading:
            return True
        if len(stripped) > 100 or len(stripped.split()) > 14:
            return False
        if MARKDOWN_HEADING_RE.match(stripped):
            return True
        if NUMBERED_HEADING_RE.match(stripped):
            return True
        if ROMAN_HEADING_RE.match(stripped):
            return True
        # Short ALL-CAPS line with at least one letter (e.g., "INTRODUCTION")
        letters = [c for c in stripped if c.isalpha()]
        if letters and all(c.isupper() for c in letters) and len(stripped.split()) <= 8:
            return True
        # Short title-like line without terminal sentence punctuation
        if not stripped.endswith((".", "?", "!", ";", ",")) and "|" not in stripped:
            words = stripped.split()
            if 1 <= len(words) <= 8 and words[0][0].isupper():
                # Avoid classifying standalone short fragments like "colleagues." (already excluded)
                # Require most content words to start uppercase
                cap_words = sum(1 for w in words if w[0].isupper())
                if cap_words >= max(1, len(words) - 2) and not stripped.lower().startswith("page "):
                    return True
        return False

    def _split_page_into_blocks(
        self,
        cleaned_page_text: str,
        styled_lines: Optional[List[Tuple[str, bool]]] = None,
    ) -> List[Tuple[str, bool]]:
        """
        Reconstruct logical paragraphs and headings from raw lines.
        Returns a list of (block_text, is_heading) tuples.
        """
        if styled_lines is not None:
            blocks: List[Tuple[str, bool]] = []
            for line_text, explicit_heading in styled_lines:
                cleaned = self.clean_text(line_text)
                if not cleaned:
                    continue
                is_hdr = self.is_heading(cleaned, explicit_heading=explicit_heading)
                blocks.append((cleaned, is_hdr))
            return blocks

        # Line-by-line reconstruction for PDF / TXT
        lines = cleaned_page_text.split("\n")
        blocks = []
        current_para_lines: List[str] = []

        def flush_para() -> None:
            if current_para_lines:
                merged = " ".join(current_para_lines)
                merged = re.sub(r"\s+", " ", merged).strip()
                if merged:
                    blocks.append((merged, False))
                current_para_lines.clear()

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                flush_para()
                continue

            # Skip pure page-number lines like "Page 1 of 3" or standalone digits
            if re.match(r"^(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+)$", line, re.IGNORECASE):
                continue

            if self.is_heading(line):
                flush_para()
                clean_hdr = re.sub(r"^#{1,4}\s+", "", line).strip()
                blocks.append((clean_hdr, True))
                continue

            current_para_lines.append(line)
            # If the line ends with strong sentence punctuation and is noticeably shorter than typical wrap,
            # wait for blank line or next line; PDF wraps naturally mid-sentence so keep accumulating until blank/heading.
            # However, in PDFs where paragraphs aren't separated by blank lines, a line ending with '.' followed by
            # a sentence starting with a capital when previous line was short (<58 chars) indicates paragraph end.
            if line.endswith((".", "?", "!")) and len(line) < 58:
                flush_para()

        flush_para()
        return blocks

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """
        Split text into sentences using deterministic character-level string rules.
        Protects abbreviations, decimal numbers, and initials from false splits.
        """
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []

        protected = text
        # Protect abbreviations
        for idx, abbr in enumerate(ABBREVIATIONS):
            token = f"XABBRX{idx}X"
            protected = protected.replace(abbr, token)

        # Protect decimal numbers (e.g., 3.14, -1.0, +1.0)
        protected = re.sub(r"(\d)\.(\d)", r"\1XDOTX\2", protected)
        # Protect initials like "A. M. Turing"
        protected = re.sub(r"\b([A-Z])\.", r"\1XINITX", protected)

        # Split on sentence-ending punctuation followed by whitespace and uppercase/digit/quote
        raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)

        sentences: List[str] = []
        for part in raw_parts:
            restored = part.replace("XDOTX", ".").replace("XINITX", ".")
            for idx, abbr in enumerate(ABBREVIATIONS):
                restored = restored.replace(f"XABBRX{idx}X", abbr)
            restored = restored.strip()
            if restored and len(restored) > 2:
                sentences.append(restored)
        return sentences

    def _structure_document(
        self,
        doc_id: str,
        doc_name: str,
        file_type: str,
        extractor_used: str,
        page_blocks: List[Dict[str, Any]],
    ) -> ProcessedDocument:
        pages: List[PageContent] = []
        paragraphs: List[ParagraphRecord] = []
        sentences: List[SentenceRecord] = []
        sections_seen: List[str] = []

        current_section = "General / Introduction"
        para_counter = 0
        sent_counter = 0
        raw_all: List[str] = []
        clean_all: List[str] = []

        for page_entry in page_blocks:
            page_num = int(page_entry["page_number"])
            raw_page_text = page_entry["text"]
            cleaned_page_text = self.clean_text(raw_page_text)
            raw_all.append(raw_page_text)
            clean_all.append(cleaned_page_text)

            page_sections: List[str] = []
            blocks = self._split_page_into_blocks(
                cleaned_page_text, styled_lines=page_entry.get("styled_lines")
            )

            for block_text, is_hdr in blocks:
                if is_hdr:
                    current_section = re.sub(r"^#{1,4}\s+", "", block_text).strip()
                    if current_section not in sections_seen:
                        sections_seen.append(current_section)
                    if current_section not in page_sections:
                        page_sections.append(current_section)
                    continue

                para_counter += 1
                para_id = f"{doc_id}_p{para_counter:04d}"
                para_words = len(re.findall(r"\b\w+\b", block_text))
                paragraphs.append(
                    ParagraphRecord(
                        paragraph_id=para_id,
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=page_num,
                        section=current_section,
                        text=block_text,
                        word_count=para_words,
                    )
                )

                for sent_text in self.split_sentences(block_text):
                    sent_counter += 1
                    sent_id = f"{doc_id}_s{sent_counter:05d}"
                    words = re.findall(r"\b\w+\b", sent_text)
                    sentences.append(
                        SentenceRecord(
                            sentence_id=sent_id,
                            doc_id=doc_id,
                            doc_name=doc_name,
                            page_number=page_num,
                            section=current_section,
                            paragraph_id=para_id,
                            text=sent_text,
                            word_count=len(words),
                        )
                    )
                    if current_section not in sections_seen:
                        sections_seen.append(current_section)
                    if current_section not in page_sections:
                        page_sections.append(current_section)

            pages.append(
                PageContent(
                    page_number=page_num,
                    raw_text=raw_page_text,
                    cleaned_text=cleaned_page_text,
                    sections=page_sections or [current_section],
                )
            )

        if not sentences:
            raise DocumentProcessingError(
                f"Document '{doc_name}' did not yield any valid sentences after processing."
            )

        total_words = sum(s.word_count for s in sentences)
        cleaned_joined = "\n\n".join(c for c in clean_all if c)
        section_counts: Dict[str, int] = {}
        for s in sentences:
            section_counts[s.section] = section_counts.get(s.section, 0) + 1

        stats = {
            "total_pages": len(pages),
            "total_paragraphs": len(paragraphs),
            "total_sentences": len(sentences),
            "total_words": total_words,
            "total_characters": len(cleaned_joined),
            "total_sections": len(sections_seen),
            "avg_words_per_sentence": round(total_words / max(1, len(sentences)), 2),
            "section_sentence_counts": section_counts,
        }

        return ProcessedDocument(
            doc_id=doc_id,
            doc_name=doc_name,
            file_type=file_type,
            extractor_used=extractor_used,
            raw_text="\n\n".join(raw_all),
            cleaned_text=cleaned_joined,
            pages=pages,
            paragraphs=paragraphs,
            sentences=sentences,
            sections=sections_seen,
            stats=stats,
            processed_at=datetime.now(timezone.utc).isoformat(),
        )
