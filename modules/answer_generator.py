"""
Module 5: Grounded Answer Generation.

Generates clear, verifiable answers exclusively from retrieved Knowledge Base
facts and sentences. Never fabricates unsupported claims and emits the exact
required fallback message when evidence is insufficient.
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from modules.knowledge_base import KnowledgeBase, normalize_token, tokenize_keywords
from modules.reasoning_engine import ReasonedCandidate, ReasoningResult


INSUFFICIENT_MESSAGE = (
    "Sorry, the uploaded document does not contain sufficient information to answer this question."
)


@dataclass
class GeneratedAnswer:
    """Structured QA response with complete evidence, provenance, and rule trace."""

    question: str
    question_type: str
    answer_text: str
    insufficient_evidence: bool
    supporting_sentence: str
    highlighted_evidence_html: str
    supporting_fact: Optional[Dict[str, Any]]
    source_document: str
    page_number: Optional[int]
    section: str
    matched_keywords: List[str]
    confidence_score: float
    confidence_label: str
    activated_rules: List[Dict[str, Any]]
    explanation_steps: List[str]
    ranked_candidates: List[Dict[str, Any]]
    transitive_links: List[Dict[str, Any]] = field(default_factory=list)
    related_sections: List[str] = field(default_factory=list)
    related_questions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AnswerGenerator:
    """Deterministic template-based answer generator grounded in Knowledge Base evidence."""

    def generate(
        self,
        reasoning_result: ReasoningResult,
        kb: KnowledgeBase,
    ) -> GeneratedAnswer:
        pq = reasoning_result.processed_question
        related_sections = self._find_related_sections(pq.keywords, kb, reasoning_result)
        related_questions = self._suggest_related_questions(pq.keywords, kb)

        if reasoning_result.insufficient_evidence or not reasoning_result.selected_candidate:
            return GeneratedAnswer(
                question=pq.raw_question,
                question_type=pq.question_type,
                answer_text=INSUFFICIENT_MESSAGE,
                insufficient_evidence=True,
                supporting_sentence="",
                highlighted_evidence_html="",
                supporting_fact=None,
                source_document="N/A",
                page_number=None,
                section="N/A",
                matched_keywords=[],
                confidence_score=reasoning_result.confidence_score,
                confidence_label="Insufficient",
                activated_rules=reasoning_result.activated_rules,
                explanation_steps=reasoning_result.explanation_steps,
                ranked_candidates=[rc.to_dict() for rc in reasoning_result.ranked_candidates],
                transitive_links=[],
                related_sections=related_sections,
                related_questions=related_questions,
            )

        primary = reasoning_result.selected_candidate
        supporting = reasoning_result.supporting_candidates or [primary]
        cand = primary.candidate

        answer_text = self._compose_grounded_answer(pq.question_type, supporting)
        matched_kws = list(
            dict.fromkeys(
                kw for sc in supporting for kw in sc.candidate.matched_keywords
            )
        )
        evidence_text = " ".join(sc.candidate.sentence_text for sc in supporting)
        highlighted_html = self.highlight_keywords_html(evidence_text, matched_kws)

        conf = reasoning_result.confidence_score
        conf_label = self._confidence_label(conf)

        return GeneratedAnswer(
            question=pq.raw_question,
            question_type=pq.question_type,
            answer_text=answer_text,
            insufficient_evidence=False,
            supporting_sentence=cand.sentence_text,
            highlighted_evidence_html=highlighted_html,
            supporting_fact=cand.fact.to_triple_dict() if cand.fact else None,
            source_document=cand.doc_name,
            page_number=cand.page_number,
            section=cand.section,
            matched_keywords=matched_kws,
            confidence_score=conf,
            confidence_label=conf_label,
            activated_rules=reasoning_result.activated_rules,
            explanation_steps=reasoning_result.explanation_steps,
            ranked_candidates=[rc.to_dict() for rc in reasoning_result.ranked_candidates],
            transitive_links=reasoning_result.transitive_links,
            related_sections=related_sections,
            related_questions=related_questions,
        )

    @staticmethod
    def _compose_grounded_answer(
        question_type: str,
        supporting: List[ReasonedCandidate],
    ) -> str:
        """Construct a readable answer strictly from verified supporting sentences."""
        sentences: List[str] = []
        seen_ids = set()
        for sc in supporting:
            if sc.candidate.sentence_id not in seen_ids:
                seen_ids.add(sc.candidate.sentence_id)
                sentences.append(sc.candidate.sentence_text.strip())

        if not sentences:
            return INSUFFICIENT_MESSAGE

        if question_type in ("LIST", "WHY", "HOW", "WHAT", "DEFINITION") and len(sentences) > 1:
            # Join primary and complementary grounded sentences cleanly
            return " ".join(sentences)

        # For focused factual queries (WHO, WHEN, WHERE, NUMERICAL), lead directly with primary fact
        return sentences[0]

    @staticmethod
    def highlight_keywords_html(text: str, keywords: List[str]) -> str:
        """Safely highlight matched keywords (including plural/singular variants) in HTML."""
        escaped = html.escape(text)
        if not keywords:
            return escaped

        norm_targets = {normalize_token(k) for k in keywords if k}
        raw_targets = {k.lower() for k in keywords if k}

        def repl(match: re.Match[str]) -> str:
            word = match.group(0)
            low = word.lower()
            if low in raw_targets or normalize_token(low) in norm_targets:
                return f'<mark class="kb-highlight">{word}</mark>'
            return word

        return re.sub(r"\b[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*\b", repl, escaped)

    @staticmethod
    def _confidence_label(score: float) -> str:
        if score >= 0.72:
            return "High"
        if score >= 0.48:
            return "Medium"
        return "Low"

    @staticmethod
    def _find_related_sections(
        query_keywords: List[str],
        kb: KnowledgeBase,
        reasoning_result: ReasoningResult,
    ) -> List[str]:
        """Suggest relevant document sections based on keyword overlap or KB structure."""
        scored_sections: List[tuple[int, str]] = []
        q_norms = {normalize_token(k) for k in query_keywords}
        for sec_key, sec_info in kb.sections.items():
            sec_words = set(tokenize_keywords(sec_info["section"], remove_stopwords=True))
            sec_words.update(sec_info.get("keywords", []))
            sec_norms = {normalize_token(w) for w in sec_words}
            overlap = len(q_norms & sec_norms)
            if overlap > 0:
                pages_str = ", ".join(str(p) for p in sec_info["pages"])
                scored_sections.append((overlap, f"{sec_info['section']} ({sec_info['doc_name']}, Page {pages_str})"))

        scored_sections.sort(key=lambda x: (-x[0], x[1]))
        results = [label for _, label in scored_sections[:4]]

        if not results:
            # Provide general top sections from KB so user knows what the document covers
            for sec_info in list(kb.sections.values())[:4]:
                pages_str = ", ".join(str(p) for p in sec_info["pages"])
                results.append(f"{sec_info['section']} ({sec_info['doc_name']}, Page {pages_str})")
        return results

    @staticmethod
    def _suggest_related_questions(
        query_keywords: List[str],
        kb: KnowledgeBase,
    ) -> List[str]:
        """Deterministically generate answerable follow-up questions from KB facts."""
        suggestions: List[str] = []
        q_norms = {normalize_token(k) for k in query_keywords}

        # Prioritize facts sharing keywords, then fall back to explicit definitions/dates
        prioritized = []
        fallback = []
        for fact in kb.facts:
            if not fact.facets.get("has_explicit_triple"):
                continue
            f_norms = {normalize_token(k) for k in fact.keywords}
            overlap = len(q_norms & f_norms)
            if overlap > 0:
                prioritized.append((overlap, fact))
            else:
                fallback.append(fact)

        prioritized.sort(key=lambda x: -x[0])
        ordered_facts = [f for _, f in prioritized] + fallback

        for fact in ordered_facts:
            subj = fact.subject.strip()
            if len(subj.split()) > 6 or len(subj) < 3:
                continue
            if fact.facets.get("is_definition"):
                q = f"What is {subj}?"
            elif fact.facets.get("has_date") and fact.entities:
                q = f"When was {subj} developed or established?"
            elif fact.facets.get("has_number"):
                q = f"How many or what numerical details relate to {subj}?"
            else:
                q = f"What does {subj} do?"
            if q not in suggestions:
                suggestions.append(q)
            if len(suggestions) >= 4:
                break

        return suggestions
