"""
Module 2: Knowledge Base Construction.

Builds a structured symbolic Knowledge Base from processed documents using
deterministic pattern rules (no NLP libraries or statistical entity taggers).
Stores facts (Subject-Relationship-Object triples), semantic facets, keywords,
important phrases, document sections, sentence references, and page references.
Supports JSON and SQLite persistence.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from modules.document_processor import ProcessedDocument, SentenceRecord


# Explicit static stopword lexicon (pure symbolic IR list, no NLP library).
STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
    "why", "how", "what", "which", "who", "whom", "whose", "while", "during",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "has", "have", "had", "having", "do", "does", "did", "doing",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "about", "as",
    "into", "through", "between", "among", "against", "without", "within",
    "that", "this", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "you", "your", "he", "she", "his", "her", "such", "than",
    "so", "also", "very", "more", "most", "other", "some", "any", "each",
    "every", "all", "both", "few", "many", "much", "no", "not", "only", "own",
    "same", "too", "over", "under", "up", "down", "out", "off", "above", "below",
    "there", "here", "one", "two", "three", "first", "second", "third",
}

MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)

LOCATION_CUES = (
    "located in", "based in", "headquartered in", "university", "college",
    "institute", "laboratory", "lab", "city", "country", "state", "region",
    "new hampshire", "stanford", "hanover", "california", "center",
)

CAUSAL_MARKERS = (
    "because", "due to", "causes", "cause", "leads to", "lead to",
    "results in", "result in", "enables", "enable", "allows", "allow",
    "therefore", "thus", "hence", "reason", "since", "purpose", "in order to",
)

PROCEDURAL_MARKERS = (
    "by ", "through ", "using ", "via ", "step", "steps", "process",
    "workflow", "algorithm", "method", "mechanism", "procedure", "starts from",
    "works by", "combines", "maps", "applies",
)

# Deterministic relationship patterns ordered by specificity.
# Each tuple: (rule_id, compiled_regex, relationship_override_or_None)
TRIPLE_RULES: List[Tuple[str, re.Pattern[str], Optional[str]]] = [
    (
        "KB-R1-DEF-IS-DEFINED-AS",
        re.compile(r"^(.{2,80}?)\s+(is defined as|refers to|is recognized as|stands for)\s+(.{3,})$", re.IGNORECASE),
        None,
    ),
    (
        "KB-R2-DEF-COPULA",
        re.compile(r"^(.{2,70}?)\s+(is a|is an|are|is|means|represents)\s+(.{4,})$", re.IGNORECASE),
        None,
    ),
    (
        "KB-R3-PASSIVE-ATTR",
        re.compile(
            r"^(.{2,70}?)\s+(was developed|was created|was invented|was coined|was initiated|"
            r"was founded|was established|was proposed|was designed|was introduced|is used|are used|"
            r"is located|are stored|is stored)\s+(?:in|at|by|for|to)?\s*(.{2,})$",
            re.IGNORECASE,
        ),
        None,
    ),
    (
        "KB-R4-ACTION-VERB",
        re.compile(
            r"^(.{2,75}?)\s+(enables|enable|allows|allow|uses|use|utilizes|provides|provide|"
            r"supports|support|requires|require|consists of|contains|contain|contained|includes|include|"
            r"comprises|produces|generates|performs|processes|extracts|stores|retrieves|"
            r"classifies|evaluates|improves|reduces|increases|causes|leads to|depends on|"
            r"relies on|starts from|coined|invented|developed|created|designed|proposed|founded|"
            r"established|published|discovered|introduced|built|analyzed|diagnosed|"
            r"recommended|achieved|demonstrated|maps|connects|combines|calculates|computes|"
            r"measures|separates|traces|holds|applies|emulates|struggles with)\s+(.{3,})$",
            re.IGNORECASE,
        ),
        None,
    ),
]


def tokenize_keywords(text: str, remove_stopwords: bool = True) -> List[str]:
    """Deterministic lowercase word tokenizer using regex and static stopwords."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", text.lower())
    if not remove_stopwords:
        return [t for t in raw_tokens if len(t) >= 2 or t.isdigit()]
    return [
        t for t in raw_tokens
        if (len(t) >= 2 or t.isdigit()) and t not in STOPWORDS
    ]


def normalize_token(token: str) -> str:
    """
    Deterministic simple morphological normalizer (plural/past/gerund suffix rules).
    Not an NLP stemmer; uses explicit rule checks for exact matching fallback.
    """
    t = token.lower().strip()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("ches", "shes", "xes", "zes", "sses")) and len(t) > 5:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


@dataclass
class KnowledgeFact:
    """Structured symbolic fact frame with S-P-O triple and source provenance."""

    fact_id: str
    doc_id: str
    doc_name: str
    subject: str
    relationship: str
    object: str
    source_page: int
    section: str
    sentence_id: str
    sentence_text: str
    extraction_rule: str
    facets: Dict[str, bool] = field(default_factory=dict)
    entities: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    numbers: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_triple_dict(self) -> Dict[str, Any]:
        """Return compact triple matching assignment specification format."""
        return {
            "subject": self.subject,
            "relationship": self.relationship,
            "object": self.object,
            "source_page": self.source_page,
        }


class KnowledgeBase:
    """
    Symbolic Knowledge Base storing structured facts, triples, keywords,
    important phrases, sections, and sentence records across documents.
    """

    def __init__(self) -> None:
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.sentences: Dict[str, SentenceRecord] = {}
        self.facts: List[KnowledgeFact] = []
        self.sections: Dict[str, Dict[str, Any]] = {}
        self.keywords: Dict[str, Dict[str, Any]] = {}
        self.important_phrases: Dict[str, Dict[str, Any]] = {}
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at

    def clear(self) -> None:
        self.documents.clear()
        self.sentences.clear()
        self.facts.clear()
        self.sections.clear()
        self.keywords.clear()
        self.important_phrases.clear()
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_document(self, processed_doc: ProcessedDocument) -> None:
        """Ingest a processed document and rebuild keyword/phrase aggregates."""
        # Remove previous version if same doc_id is re-uploaded
        if processed_doc.doc_id in self.documents:
            self.remove_document(processed_doc.doc_id, rebuild_aggregates=False)

        self.documents[processed_doc.doc_id] = {
            "doc_id": processed_doc.doc_id,
            "doc_name": processed_doc.doc_name,
            "file_type": processed_doc.file_type,
            "extractor_used": processed_doc.extractor_used,
            "sections": list(processed_doc.sections),
            "stats": dict(processed_doc.stats),
            "processed_at": processed_doc.processed_at,
        }

        fact_counter = len(self.facts)
        for sent in processed_doc.sentences:
            self.sentences[sent.sentence_id] = sent
            fact_counter += 1
            fact = self._extract_fact_from_sentence(sent, fact_counter)
            self.facts.append(fact)

        self._rebuild_aggregates()

    def remove_document(self, doc_id: str, rebuild_aggregates: bool = True) -> None:
        self.documents.pop(doc_id, None)
        self.sentences = {
            sid: s for sid, s in self.sentences.items() if s.doc_id != doc_id
        }
        self.facts = [f for f in self.facts if f.doc_id != doc_id]
        if rebuild_aggregates:
            self._rebuild_aggregates()

    @classmethod
    def from_documents(cls, docs: List[ProcessedDocument]) -> "KnowledgeBase":
        kb = cls()
        for doc in docs:
            kb.add_document(doc)
        return kb

    # ------------------------------------------------------------------
    # Deterministic Fact & Facet Extraction (No NLP)
    # ------------------------------------------------------------------

    def _extract_fact_from_sentence(
        self, sent: SentenceRecord, index_num: int
    ) -> KnowledgeFact:
        text = sent.text.strip()
        clean_for_triple = text.rstrip(".!?").strip()

        # Handle leading temporal/conditional intro like "In 1956, John McCarthy coined..."
        leading_context = ""
        working_clause = clean_for_triple
        intro_match = re.match(
            r"^((?:In|During|Since|By|On|At|Unlike|However|Crucially)\s+[^,]{2,40}),\s+(.+)$",
            clean_for_triple,
            re.IGNORECASE,
        )
        if intro_match:
            leading_context = intro_match.group(1).strip()
            working_clause = intro_match.group(2).strip()

        subject = ""
        relationship = ""
        obj = ""
        rule_used = "KB-R5-SENTENCE-FRAME"

        for rule_id, pattern, rel_override in TRIPLE_RULES:
            m = pattern.match(working_clause)
            if m:
                subject = m.group(1).strip()
                relationship = (rel_override or m.group(2)).strip()
                obj = m.group(3).strip()
                # Avoid splitting inside long parenthetical subjects
                if len(subject.split()) <= 10 and subject:
                    rule_used = rule_id
                    break
                subject, relationship, obj = "", "", ""

        if not subject:
            # Fallback frame representation: section/topic as subject, "states" as predicate
            subject = sent.section
            relationship = "states"
            obj = clean_for_triple

        if leading_context and rule_used != "KB-R5-SENTENCE-FRAME":
            obj = f"{obj} ({leading_context})"

        dates = self._extract_dates(text)
        numbers = self._extract_numbers(text)
        entities = self._extract_named_entities(text)
        kws = tokenize_keywords(text, remove_stopwords=True)

        lowered = text.lower()
        facets = {
            "is_definition": bool(
                re.search(r"\b(is defined as|refers to|stands for|means|is a|is an)\b", lowered)
            ),
            "has_date": bool(dates),
            "has_number": bool(numbers),
            "has_named_entity": bool(entities),
            "has_location_cue": any(cue in lowered for cue in LOCATION_CUES),
            "is_causal": any(marker in lowered for marker in CAUSAL_MARKERS),
            "is_procedural": any(marker in lowered for marker in PROCEDURAL_MARKERS),
            "has_explicit_triple": rule_used != "KB-R5-SENTENCE-FRAME",
        }

        return KnowledgeFact(
            fact_id=f"F{index_num:05d}",
            doc_id=sent.doc_id,
            doc_name=sent.doc_name,
            subject=subject,
            relationship=relationship,
            object=obj,
            source_page=sent.page_number,
            section=sent.section,
            sentence_id=sent.sentence_id,
            sentence_text=sent.text,
            extraction_rule=rule_used,
            facets=facets,
            entities=entities,
            dates=dates,
            numbers=numbers,
            keywords=kws,
        )

    @staticmethod
    def _extract_dates(text: str) -> List[str]:
        dates: List[str] = []
        # 4-digit years (1000-2099)
        for m in re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text):
            if m not in dates:
                dates.append(m)
        # Month + optional day/year
        month_pattern = r"\b(?:" + "|".join(MONTH_NAMES) + r")(?:\s+\d{1,2}(?:,\s*\d{4})?|\s+\d{4})?\b"
        for m in re.findall(month_pattern, text, re.IGNORECASE):
            if m not in dates:
                dates.append(m)
        # Century phrases
        for m in re.findall(r"\b(?:mid-)?(?:nineteenth|twentieth|twenty-first|\d{1,2}(?:st|nd|rd|th))\s+century\b", text, re.IGNORECASE):
            if m not in dates:
                dates.append(m)
        return dates

    @staticmethod
    def _extract_numbers(text: str) -> List[str]:
        # Numbers, decimals, percentages, ranges
        matches = re.findall(r"(?<![A-Za-z])[+-]?\d+(?:[.,]\d+)?%?", text)
        seen: List[str] = []
        for m in matches:
            if m not in seen:
                seen.append(m)
        return seen

    @staticmethod
    def _extract_named_entities(text: str) -> List[str]:
        """
        Deterministic capitalization-based entity heuristic (no NLP NER).
        Identifies multi-word capitalized phrases, acronyms (e.g. MYCIN, DENDRAL),
        and proper names appearing mid-sentence or as known multi-word phrases.
        """
        entities: List[str] = []
        # 1. Multi-word capitalized sequences (e.g. "Alan Turing", "Stanford University")
        for m in re.findall(r"\b[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+)+\b", text):
            cleaned = m.strip()
            if cleaned not in entities and cleaned.lower() not in STOPWORDS:
                entities.append(cleaned)
        # 2. All-caps acronyms/system names >= 3 chars (e.g., MYCIN, DENDRAL, AI, IEEE)
        for m in re.findall(r"\b[A-Z]{2,}\b", text):
            if m not in entities:
                entities.append(m)
        # 3. Single capitalized words strictly after the first word of the sentence
        words = text.split()
        for w in words[1:]:
            token = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w)
            if (
                len(token) >= 3
                and token[0].isupper()
                and token.lower() not in STOPWORDS
                and not any(token in ent for ent in entities)
            ):
                entities.append(token)
        return entities

    def _rebuild_aggregates(self) -> None:
        """Rebuild sections, keyword frequency map, and important phrase map."""
        self.sections = {}
        kw_counter: Counter[str] = Counter()
        kw_sentences: Dict[str, List[str]] = {}
        phrase_counter: Counter[str] = Counter()
        phrase_sentences: Dict[str, List[str]] = {}

        for fact in self.facts:
            sec_key = f"{fact.doc_name} :: {fact.section}"
            if sec_key not in self.sections:
                self.sections[sec_key] = {
                    "doc_id": fact.doc_id,
                    "doc_name": fact.doc_name,
                    "section": fact.section,
                    "pages": [],
                    "sentence_ids": [],
                    "fact_ids": [],
                    "keywords": [],
                }
            sec_entry = self.sections[sec_key]
            if fact.source_page not in sec_entry["pages"]:
                sec_entry["pages"].append(fact.source_page)
            sec_entry["sentence_ids"].append(fact.sentence_id)
            sec_entry["fact_ids"].append(fact.fact_id)

            # Keywords
            for kw in set(fact.keywords):
                kw_sentences.setdefault(kw, []).append(fact.sentence_id)
            for kw in fact.keywords:
                kw_counter[kw] += 1

            # Important phrases: consecutive non-stopword bigrams + capitalized multi-word entities
            tokens = tokenize_keywords(fact.sentence_text, remove_stopwords=True)
            bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for bg in set(bigrams):
                phrase_sentences.setdefault(bg, []).append(fact.sentence_id)
            for bg in bigrams:
                phrase_counter[bg] += 1
            for ent in fact.entities:
                ent_low = ent.lower()
                if " " in ent_low:
                    phrase_counter[ent_low] += 2
                    phrase_sentences.setdefault(ent_low, [])
                    if fact.sentence_id not in phrase_sentences[ent_low]:
                        phrase_sentences[ent_low].append(fact.sentence_id)

        # Populate section-level top keywords
        for sec_entry in self.sections.values():
            sec_kws: Counter[str] = Counter()
            for sid in sec_entry["sentence_ids"]:
                sent = self.sentences.get(sid)
                if sent:
                    for kw in tokenize_keywords(sent.text, remove_stopwords=True):
                        sec_kws[kw] += 1
            sec_entry["keywords"] = [k for k, _ in sec_kws.most_common(12)]

        self.keywords = {
            kw: {
                "count": count,
                "sentence_count": len(kw_sentences.get(kw, [])),
                "sentence_ids": kw_sentences.get(kw, []),
            }
            for kw, count in kw_counter.most_common()
        }

        self.important_phrases = {
            ph: {
                "count": count,
                "sentence_ids": phrase_sentences.get(ph, []),
            }
            for ph, count in phrase_counter.most_common(150)
            if count >= 2 or len(phrase_sentences.get(ph, [])) >= 1
        }
        self.updated_at = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Inspection & Statistics
    # ------------------------------------------------------------------

    def get_statistics(self) -> Dict[str, Any]:
        explicit_triples = sum(
            1 for f in self.facts if f.facets.get("has_explicit_triple")
        )
        definitions = sum(1 for f in self.facts if f.facets.get("is_definition"))
        with_dates = sum(1 for f in self.facts if f.facets.get("has_date"))
        with_numbers = sum(1 for f in self.facts if f.facets.get("has_number"))
        with_entities = sum(1 for f in self.facts if f.facets.get("has_named_entity"))
        return {
            "total_documents": len(self.documents),
            "total_sections": len(self.sections),
            "total_sentences": len(self.sentences),
            "total_facts": len(self.facts),
            "explicit_spo_triples": explicit_triples,
            "definition_facts": definitions,
            "date_facts": with_dates,
            "numerical_facts": with_numbers,
            "entity_facts": with_entities,
            "unique_keywords": len(self.keywords),
            "important_phrases": len(self.important_phrases),
        }

    # ------------------------------------------------------------------
    # Serialization (JSON & SQLite)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": {
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "statistics": self.get_statistics(),
            },
            "documents": self.documents,
            "sections": self.sections,
            "sentences": {sid: s.to_dict() for sid, s in self.sentences.items()},
            "facts": [f.to_dict() for f in self.facts],
            "keywords": self.keywords,
            "important_phrases": self.important_phrases,
        }

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str) -> "KnowledgeBase":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        kb = cls()
        meta = payload.get("metadata", {})
        kb.created_at = meta.get("created_at", kb.created_at)
        kb.updated_at = meta.get("updated_at", kb.updated_at)
        kb.documents = payload.get("documents", {})
        kb.sections = payload.get("sections", {})
        kb.sentences = {
            sid: SentenceRecord(**sdict)
            for sid, sdict in payload.get("sentences", {}).items()
        }
        kb.facts = [KnowledgeFact(**fdict) for fdict in payload.get("facts", [])]
        kb.keywords = payload.get("keywords", {})
        kb.important_phrases = payload.get("important_phrases", {})
        return kb

    def save_sqlite(self, db_path: str) -> None:
        """Persist the structured Knowledge Base into an SQLite database."""
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            cur.executescript(
                """
                DROP TABLE IF EXISTS documents;
                DROP TABLE IF EXISTS sentences;
                DROP TABLE IF EXISTS facts;
                DROP TABLE IF EXISTS keywords;

                CREATE TABLE documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    file_type TEXT,
                    extractor_used TEXT,
                    stats_json TEXT,
                    processed_at TEXT
                );

                CREATE TABLE sentences (
                    sentence_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_name TEXT NOT NULL,
                    page_number INTEGER,
                    section TEXT,
                    paragraph_id TEXT,
                    text TEXT NOT NULL,
                    word_count INTEGER
                );

                CREATE TABLE facts (
                    fact_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    relationship TEXT NOT NULL,
                    object TEXT NOT NULL,
                    source_page INTEGER,
                    section TEXT,
                    sentence_id TEXT,
                    extraction_rule TEXT,
                    facets_json TEXT
                );

                CREATE TABLE keywords (
                    keyword TEXT PRIMARY KEY,
                    total_count INTEGER,
                    sentence_count INTEGER,
                    sentence_ids_json TEXT
                );
                """
            )
            for doc in self.documents.values():
                cur.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        doc["doc_id"],
                        doc["doc_name"],
                        doc["file_type"],
                        doc["extractor_used"],
                        json.dumps(doc["stats"]),
                        doc["processed_at"],
                    ),
                )
            for s in self.sentences.values():
                cur.execute(
                    "INSERT INTO sentences VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        s.sentence_id,
                        s.doc_id,
                        s.doc_name,
                        s.page_number,
                        s.section,
                        s.paragraph_id,
                        s.text,
                        s.word_count,
                    ),
                )
            for fact in self.facts:
                cur.execute(
                    "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        fact.fact_id,
                        fact.doc_id,
                        fact.doc_name,
                        fact.subject,
                        fact.relationship,
                        fact.object,
                        fact.source_page,
                        fact.section,
                        fact.sentence_id,
                        fact.extraction_rule,
                        json.dumps(fact.facets),
                    ),
                )
            for kw, info in self.keywords.items():
                cur.execute(
                    "INSERT INTO keywords VALUES (?, ?, ?, ?)",
                    (
                        kw,
                        info["count"],
                        info["sentence_count"],
                        json.dumps(info["sentence_ids"]),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
