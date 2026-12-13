"""
Module 3B: Rule-Based Question Processing Engine.

Analyzes user questions using deterministic string matching and ordered
IF-THEN classification rules (no NLP parsers or language models).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

from modules.knowledge_base import STOPWORDS, tokenize_keywords


# Question-framing words stripped when extracting domain search keywords.
QUESTION_CUE_WORDS = {
    "what", "who", "whom", "whose", "when", "where", "why", "how",
    "define", "explain", "describe", "list", "name", "mention", "tell",
    "give", "state", "identify", "many", "much", "does", "did", "mean",
    "meaning", "stand", "year", "date", "percentage", "number", "count",
    "work", "works", "operate", "operates", "function", "functions",
}


@dataclass
class ProcessedQuestion:
    """Structured representation of an analyzed user question."""

    raw_question: str
    normalized_question: str
    question_type: str
    secondary_tags: List[str]
    keywords: List[str]
    phrases: List[str]
    focus_target: str
    activated_rules: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QuestionProcessor:
    """
    Deterministic rule-based question classifier and query term extractor.
    """

    # Ordered classification rules: (rule_id, category, trigger_patterns, explanation)
    CLASSIFICATION_RULES: List[Tuple[str, str, Tuple[str, ...], str]] = [
        (
            "QP-R01",
            "WHEN",
            (
                r"\bwhen\b",
                r"\bin what year\b",
                r"\bwhich year\b",
                r"\bwhat year\b",
                r"\bwhat date\b",
                r"\bwhat century\b",
            ),
            "IF question contains temporal cues ('when', 'what year', 'what date') THEN classify as WHEN.",
        ),
        (
            "QP-R02",
            "WHERE",
            (
                r"\bwhere\b",
                r"\bin which place\b",
                r"\bwhich university\b",
                r"\bwhich city\b",
                r"\bwhich country\b",
                r"\bwhich institution\b",
                r"\bwhat location\b",
            ),
            "IF question contains spatial cues ('where', 'which university/location') THEN classify as WHERE.",
        ),
        (
            "QP-R03",
            "WHO",
            (
                r"\bwho\b",
                r"\bwhom\b",
                r"\bwhose\b",
                r"\bwhich person\b",
                r"\bwhich scientist\b",
                r"\bwhich researcher\b",
                r"\bby whom\b",
            ),
            "IF question contains agent cues ('who', 'whom', 'whose', 'by whom') THEN classify as WHO.",
        ),
        (
            "QP-R04",
            "NUMERICAL",
            (
                r"\bhow many\b",
                r"\bhow much\b",
                r"\bwhat percentage\b",
                r"\bwhat percent\b",
                r"\bnumber of\b",
                r"\btotal count\b",
                r"\bhow long\b",
                r"\bhow often\b",
                r"\bwhat range\b",
            ),
            "IF question contains quantitative cues ('how many', 'how much', 'percentage', 'number of') THEN classify as NUMERICAL.",
        ),
        (
            "QP-R05",
            "LIST",
            (
                r"^\s*list\b",
                r"^\s*name the\b",
                r"^\s*mention\b",
                r"\bwhat are the (?:main |primary |core |key |four |three |two )?(?:types|components|elements|advantages|limitations|metrics|applications|branches|steps|schemes)\b",
                r"\btypes of\b",
                r"\bcomponents of\b",
                r"\badvantages and limitations\b",
            ),
            "IF question asks for enumeration ('list', 'types of', 'components of', 'what are the ...') THEN classify as LIST.",
        ),
        (
            "QP-R06",
            "DEFINITION",
            (
                r"\bwhat is\b",
                r"\bwhat are\b",
                r"^\s*define\b",
                r"\bmeaning of\b",
                r"\bwhat does .+ mean\b",
                r"\bwhat does .+ stand for\b",
            ),
            "IF question contains definition cues ('what is', 'what are', 'define', 'meaning of') THEN classify as DEFINITION.",
        ),
        (
            "QP-R07",
            "WHY",
            (
                r"\bwhy\b",
                r"\bwhat is the reason\b",
                r"\bwhat causes\b",
                r"\bfor what purpose\b",
            ),
            "IF question contains causal cues ('why', 'reason', 'causes', 'purpose') THEN classify as WHY.",
        ),
        (
            "QP-R08",
            "HOW",
            (
                r"\bhow does\b",
                r"\bhow do\b",
                r"\bhow is\b",
                r"\bhow are\b",
                r"\bhow can\b",
                r"\bexplain how\b",
                r"^\s*how\b",
            ),
            "IF question contains procedural cues ('how does', 'how do', 'how is', 'how') THEN classify as HOW.",
        ),
        (
            "QP-R09",
            "WHAT",
            (r"\bwhat\b", r"\bwhich\b"),
            "IF question contains 'what' or 'which' without narrower cues THEN classify as WHAT.",
        ),
        (
            "QP-R10",
            "YES_NO",
            (
                r"^\s*(?:is|are|was|were|do|does|did|can|could|should|will)\b",
            ),
            "IF question begins with an auxiliary verb ('is', 'are', 'does', 'can', etc.) THEN classify as YES_NO.",
        ),
    ]

    def process(self, question: str) -> ProcessedQuestion:
        raw = (question or "").strip()
        normalized = re.sub(r"\s+", " ", raw).strip()
        lowered = normalized.lower()

        question_type = "GENERAL"
        secondary_tags: List[str] = []
        activated_rules: List[Dict[str, str]] = []

        for rule_id, category, patterns, rule_desc in self.CLASSIFICATION_RULES:
            matched_pat = None
            for pat in patterns:
                if re.search(pat, lowered):
                    matched_pat = pat
                    break
            if matched_pat:
                if question_type == "GENERAL":
                    question_type = category
                    activated_rules.append({
                        "rule_id": rule_id,
                        "category": category,
                        "condition_matched": matched_pat,
                        "rule_text": rule_desc,
                    })
                elif category not in secondary_tags and category != question_type:
                    secondary_tags.append(category)

        if not activated_rules:
            activated_rules.append({
                "rule_id": "QP-R11",
                "category": "GENERAL",
                "condition_matched": "fallback",
                "rule_text": "IF no specific interrogative pattern matches THEN classify as GENERAL.",
            })

        keywords = self._extract_query_keywords(normalized)
        phrases = self._extract_query_phrases(normalized, keywords)
        focus_target = self._extract_focus_target(normalized, question_type)

        return ProcessedQuestion(
            raw_question=raw,
            normalized_question=normalized,
            question_type=question_type,
            secondary_tags=secondary_tags,
            keywords=keywords,
            phrases=phrases,
            focus_target=focus_target,
            activated_rules=activated_rules,
        )

    @staticmethod
    def _extract_query_keywords(question: str) -> List[str]:
        tokens = tokenize_keywords(question, remove_stopwords=True)
        filtered = [t for t in tokens if t not in QUESTION_CUE_WORDS]
        # Preserve order while deduplicating
        seen = set()
        ordered: List[str] = []
        for tok in filtered:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        return ordered

    @staticmethod
    def _extract_query_phrases(question: str, keywords: List[str]) -> List[str]:
        phrases: List[str] = []
        # 1. Quoted phrases
        for qm in re.findall(r'"([^"]{3,})"', question):
            phrases.append(qm.strip())

        # 2. Multi-word capitalized sequences (excluding sentence-start question words)
        cleaned_start = re.sub(
            r"^(?:What|Who|When|Where|Why|How|Define|Explain|List|Name)\s+(?:is|are|was|were|does|do|did|the|a|an)?\s*",
            "",
            question.strip(),
        )
        for cap in re.findall(r"\b[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+)+\b", cleaned_start):
            if cap not in phrases:
                phrases.append(cap)

        # 3. Contiguous non-stopword bigrams and trigrams from ordered keywords
        # Check adjacency in the original lowercased word stream
        raw_words = re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", question.lower())
        content_runs: List[List[str]] = []
        current_run: List[str] = []
        for w in raw_words:
            if w not in STOPWORDS and w not in QUESTION_CUE_WORDS and len(w) >= 2:
                current_run.append(w)
            else:
                if len(current_run) >= 2:
                    content_runs.append(current_run)
                current_run = []
        if len(current_run) >= 2:
            content_runs.append(current_run)

        for run in content_runs:
            for n in (3, 2):
                for i in range(len(run) - n + 1):
                    ph = " ".join(run[i : i + n])
                    if ph not in [p.lower() for p in phrases]:
                        phrases.append(ph)

        return phrases

    @staticmethod
    def _extract_focus_target(question: str, question_type: str) -> str:
        """Heuristically extract the main entity or concept asked about."""
        q = question.strip().rstrip("?.!").strip()
        patterns = [
            r"^(?:what is|what are|define|explain|describe)\s+(?:a|an|the)?\s*(.+)$",
            r"^what does\s+(.+?)\s+(?:mean|stand for|do|enable|perform|use|measure|store)$",
            r"^how (?:does|do|is|can)\s+(.+?)\s+(?:work|operate|function|run|process|rank|compute|calculate)(?:\s+in\s+.+)?$",
            r"^(?:who|when|where)\s+(?:was|were|is|are|did)\s+(.+?)(?:\s+(?:developed|created|invented|coined|initiated|founded|published|located|based))?$",
            r"^(?:what are the)\s+(?:main|key|core|primary)?\s*(?:types|components|advantages|limitations|metrics)\s+of\s+(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, q, re.IGNORECASE)
            if m:
                target = m.group(1).strip()
                # Clean trailing prepositional tails like "in 1956"
                target = re.sub(r"\s+(?:in|at|by|during)\s*$", "", target, flags=re.IGNORECASE).strip()
                if 2 <= len(target) <= 80:
                    return target
        return ""
