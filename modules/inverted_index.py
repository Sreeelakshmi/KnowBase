"""
Module 2B & 3A: Inverted Index & Deterministic Information Retrieval Engine.

Maps keywords, normalized terms, phrases, and document sections to sentence
posting lists for fast, deterministic symbolic retrieval without embeddings
or vector similarity.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from modules.knowledge_base import (
    KnowledgeBase,
    KnowledgeFact,
    normalize_token,
    tokenize_keywords,
)


@dataclass
class PostingEntry:
    """Single occurrence record in an inverted index posting list."""

    sentence_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section: str
    term_freq: int
    positions: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchCandidate:
    """Ranked retrieval candidate returned by InvertedIndex.search()."""

    sentence_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section: str
    sentence_text: str
    fact: Optional[KnowledgeFact]
    matched_keywords: List[str]
    matched_phrases: List[str]
    keyword_coverage: float
    retrieval_score: float
    score_breakdown: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence_id": self.sentence_id,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "section": self.section,
            "sentence_text": self.sentence_text,
            "fact": self.fact.to_dict() if self.fact else None,
            "matched_keywords": list(self.matched_keywords),
            "matched_phrases": list(self.matched_phrases),
            "keyword_coverage": round(self.keyword_coverage, 4),
            "retrieval_score": round(self.retrieval_score, 4),
            "score_breakdown": {k: round(v, 4) for k, v in self.score_breakdown.items()},
        }


class InvertedIndex:
    """
    Symbolic Inverted Index mapping keywords and phrases to Knowledge Base sentences.
    """

    def __init__(self) -> None:
        # Exact keyword -> list of PostingEntry
        self.term_index: Dict[str, List[PostingEntry]] = {}
        # Normalized singular/root form -> set of exact keywords in term_index
        self.normalized_map: Dict[str, Set[str]] = defaultdict(set)
        # Phrase -> set of sentence_ids
        self.phrase_index: Dict[str, Set[str]] = defaultdict(set)
        # Section key -> list of sentence_ids
        self.section_index: Dict[str, List[str]] = defaultdict(list)
        # Sentence ID -> KnowledgeFact (for fast enrichment)
        self.sentence_fact_map: Dict[str, KnowledgeFact] = {}
        self.total_sentences: int = 0
        self.kb: Optional[KnowledgeBase] = None

    @classmethod
    def build_from_kb(cls, kb: KnowledgeBase) -> "InvertedIndex":
        """Construct a fresh Inverted Index from a KnowledgeBase."""
        idx = cls()
        idx.kb = kb
        idx.total_sentences = len(kb.sentences)

        for fact in kb.facts:
            idx.sentence_fact_map[fact.sentence_id] = fact

        raw_postings: Dict[str, List[PostingEntry]] = defaultdict(list)

        for sid, sent in kb.sentences.items():
            tokens = tokenize_keywords(sent.text, remove_stopwords=True)
            positions_by_term: Dict[str, List[int]] = defaultdict(list)
            for pos, tok in enumerate(tokens):
                positions_by_term[tok].append(pos)

            for term, pos_list in positions_by_term.items():
                raw_postings[term].append(
                    PostingEntry(
                        sentence_id=sid,
                        doc_id=sent.doc_id,
                        doc_name=sent.doc_name,
                        page_number=sent.page_number,
                        section=sent.section,
                        term_freq=len(pos_list),
                        positions=pos_list,
                    )
                )
                norm = normalize_token(term)
                idx.normalized_map[norm].add(term)

            # Index consecutive non-stopword bigrams as phrases
            for i in range(len(tokens) - 1):
                bg = f"{tokens[i]} {tokens[i + 1]}"
                idx.phrase_index[bg].add(sid)

            # Also index section heading keywords so section-level topics stay discoverable
            idx.section_index[sent.section].append(sid)

        # Sort postings by term frequency descending for deterministic inspection
        idx.term_index = {
            term: sorted(entries, key=lambda e: (-e.term_freq, e.page_number, e.sentence_id))
            for term, entries in sorted(raw_postings.items())
        }
        return idx

    def lookup(self, term: str) -> List[PostingEntry]:
        """Retrieve exact or morphologically normalized postings for a term."""
        t = term.lower().strip()
        if t in self.term_index:
            return self.term_index[t]
        norm = normalize_token(t)
        matched_terms = self.normalized_map.get(norm, set())
        seen_sids: Set[str] = set()
        results: List[PostingEntry] = []
        for mt in sorted(matched_terms):
            for entry in self.term_index.get(mt, []):
                if entry.sentence_id not in seen_sids:
                    seen_sids.add(entry.sentence_id)
                    results.append(entry)
        return results

    def _idf(self, df: int) -> float:
        """Inverse sentence frequency weight using standard logarithmic IR scaling."""
        n = max(1, self.total_sentences)
        return math.log((n + 1.0) / (df + 1.0)) + 1.0

    def search(
        self,
        query_keywords: List[str],
        query_phrases: Optional[List[str]] = None,
        focus_target: str = "",
        doc_filter: Optional[str] = None,
        top_k: int = 12,
    ) -> List[SearchCandidate]:
        """
        Perform deterministic ranked retrieval over the Inverted Index.

        Score components:
        - idf_tf_score: sum of (1 + log(tf)) * idf for matched query keywords
        - coverage_score: fraction of unique query keywords matched (weighted strongly)
        - phrase_score: exact substring phrase match bonus
        - section_score: query keyword overlap with sentence section title
        - focus_score: alignment between query focus target and fact subject/text
        """
        if not self.kb or self.total_sentences == 0:
            return []

        unique_q_terms: List[str] = []
        for kw in query_keywords:
            k = kw.lower().strip()
            if k and k not in unique_q_terms:
                unique_q_terms.append(k)

        if not unique_q_terms:
            return []

        query_phrases = query_phrases or []
        candidate_hits: Dict[str, Dict[str, Any]] = {}

        # 1. Gather candidates from Inverted Index postings
        for q_term in unique_q_terms:
            exact_postings = self.term_index.get(q_term, [])
            if exact_postings:
                postings = exact_postings
                is_exact_term = True
            else:
                postings = self.lookup(q_term)
                is_exact_term = False

            df = len(postings)
            if df == 0:
                continue
            idf = self._idf(df)
            term_weight = idf * (1.0 if is_exact_term else 0.85)

            for p in postings:
                if doc_filter and p.doc_id != doc_filter and p.doc_name != doc_filter:
                    continue
                bucket = candidate_hits.setdefault(
                    p.sentence_id,
                    {"matched_terms": [], "idf_tf_sum": 0.0},
                )
                if q_term not in bucket["matched_terms"]:
                    bucket["matched_terms"].append(q_term)
                    tf_component = 1.0 + math.log(max(1, p.term_freq))
                    bucket["idf_tf_sum"] += term_weight * tf_component

        # Also check sentences whose section title directly matches query terms
        for sid, sent in self.kb.sentences.items():
            if doc_filter and sent.doc_id != doc_filter and sent.doc_name != doc_filter:
                continue
            sec_tokens = set(tokenize_keywords(sent.section, remove_stopwords=True))
            sec_norm = {normalize_token(t) for t in sec_tokens}
            q_match_in_sec = [
                qt for qt in unique_q_terms
                if qt in sec_tokens or normalize_token(qt) in sec_norm
            ]
            if q_match_in_sec and sid in candidate_hits:
                candidate_hits[sid]["section_overlap"] = len(q_match_in_sec)

        if not candidate_hits:
            return []

        # Normalize IDF sum across max theoretical IDF of the query
        max_possible_idf = sum(
            self._idf(max(1, len(self.lookup(qt)))) for qt in unique_q_terms
        ) or 1.0

        focus_lower = focus_target.lower().strip()
        focus_tokens = set(tokenize_keywords(focus_lower, remove_stopwords=True))

        ranked: List[SearchCandidate] = []
        for sid, info in candidate_hits.items():
            sent = self.kb.sentences[sid]
            fact = self.sentence_fact_map.get(sid)
            sent_lower = sent.text.lower()

            matched_kws: List[str] = info["matched_terms"]
            coverage = len(matched_kws) / len(unique_q_terms)
            norm_idf_score = min(1.0, info["idf_tf_sum"] / max_possible_idf)

            # Exact phrase matches inside sentence text
            matched_phrases: List[str] = []
            for ph in query_phrases:
                ph_clean = ph.lower().strip()
                if ph_clean and re.search(r"\b" + re.escape(ph_clean) + r"\b", sent_lower):
                    matched_phrases.append(ph)

            phrase_bonus = min(0.35, 0.18 * len(matched_phrases))

            # Section title overlap bonus
            sec_overlap = info.get("section_overlap", 0)
            section_bonus = min(0.15, 0.06 * sec_overlap)

            # Focus-target alignment bonus (especially strong when subject matches)
            focus_bonus = 0.0
            if focus_lower and len(focus_lower) >= 3:
                if re.search(r"\b" + re.escape(focus_lower) + r"\b", sent_lower):
                    focus_bonus += 0.15
                if fact and focus_lower in fact.subject.lower():
                    focus_bonus += 0.15
                elif fact and focus_tokens:
                    subj_tokens = set(tokenize_keywords(fact.subject, remove_stopwords=True))
                    if subj_tokens and focus_tokens.issubset(subj_tokens):
                        focus_bonus += 0.12

            # Weighted deterministic score (typical range 0.0 - ~1.4)
            total_score = (
                0.45 * coverage
                + 0.35 * norm_idf_score
                + phrase_bonus
                + section_bonus
                + focus_bonus
            )

            breakdown = {
                "coverage_component": 0.45 * coverage,
                "idf_tf_component": 0.35 * norm_idf_score,
                "phrase_bonus": phrase_bonus,
                "section_bonus": section_bonus,
                "focus_bonus": focus_bonus,
            }

            ranked.append(
                SearchCandidate(
                    sentence_id=sid,
                    doc_id=sent.doc_id,
                    doc_name=sent.doc_name,
                    page_number=sent.page_number,
                    section=sent.section,
                    sentence_text=sent.text,
                    fact=fact,
                    matched_keywords=matched_kws,
                    matched_phrases=matched_phrases,
                    keyword_coverage=coverage,
                    retrieval_score=total_score,
                    score_breakdown=breakdown,
                )
            )

        ranked.sort(
            key=lambda c: (
                -c.retrieval_score,
                -c.keyword_coverage,
                -len(c.matched_phrases),
                c.page_number,
                c.sentence_id,
            )
        )
        return ranked[:top_k]

    def get_statistics(self) -> Dict[str, Any]:
        total_postings = sum(len(v) for v in self.term_index.values())
        top_terms = sorted(
            ((term, len(postings), sum(p.term_freq for p in postings))
             for term, postings in self.term_index.items()),
            key=lambda x: (-x[2], -x[1], x[0]),
        )[:25]
        return {
            "vocabulary_size": len(self.term_index),
            "total_postings": total_postings,
            "indexed_sentences": self.total_sentences,
            "indexed_phrases": len(self.phrase_index),
            "indexed_sections": len(self.section_index),
            "top_terms": [
                {"term": t, "sentence_freq": sf, "total_freq": tf}
                for t, sf, tf in top_terms
            ],
        }
