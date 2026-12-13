"""
Module 4: Rule-Based Reasoning Engine.

Applies modular IF-THEN production rules over retrieved Knowledge Base candidates
to classify intent, prioritize facet-matched facts, execute multi-fact linking,
rank candidates, enforce grounding thresholds, and produce an explainable trace.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from modules.inverted_index import InvertedIndex, SearchCandidate
from modules.knowledge_base import KnowledgeBase, KnowledgeFact, normalize_token, tokenize_keywords
from modules.question_processor import ProcessedQuestion


@dataclass
class InferenceRule:
    """Modular IF-THEN production rule for the Reasoning Engine."""

    rule_id: str
    name: str
    priority: int
    condition_text: str
    action_text: str
    applies_to_query: Callable[[ProcessedQuestion], bool]
    evaluate_candidate: Callable[[ProcessedQuestion, SearchCandidate], Tuple[float, str]]


@dataclass
class ReasonedCandidate:
    """Candidate sentence/fact enriched with rule-based score adjustments."""

    candidate: SearchCandidate
    base_retrieval_score: float
    rule_boost: float
    final_score: float
    fired_rules: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence_id": self.candidate.sentence_id,
            "doc_name": self.candidate.doc_name,
            "page_number": self.candidate.page_number,
            "section": self.candidate.section,
            "sentence_text": self.candidate.sentence_text,
            "fact": self.candidate.fact.to_triple_dict() if self.candidate.fact else None,
            "matched_keywords": self.candidate.matched_keywords,
            "matched_phrases": self.candidate.matched_phrases,
            "keyword_coverage": round(self.candidate.keyword_coverage, 4),
            "base_retrieval_score": round(self.base_retrieval_score, 4),
            "rule_boost": round(self.rule_boost, 4),
            "final_score": round(self.final_score, 4),
            "fired_rules": list(self.fired_rules),
        }


@dataclass
class ReasoningResult:
    """Complete output of the Rule-Based Reasoning Engine."""

    processed_question: ProcessedQuestion
    activated_rules: List[Dict[str, Any]]
    ranked_candidates: List[ReasonedCandidate]
    selected_candidate: Optional[ReasonedCandidate]
    supporting_candidates: List[ReasonedCandidate]
    transitive_links: List[Dict[str, Any]]
    confidence_score: float
    insufficient_evidence: bool
    insufficient_reason: str
    explanation_steps: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_type": self.processed_question.question_type,
            "keywords": self.processed_question.keywords,
            "phrases": self.processed_question.phrases,
            "focus_target": self.processed_question.focus_target,
            "activated_rules": self.activated_rules,
            "ranked_candidates": [rc.to_dict() for rc in self.ranked_candidates],
            "selected_candidate": self.selected_candidate.to_dict() if self.selected_candidate else None,
            "supporting_candidates": [sc.to_dict() for sc in self.supporting_candidates],
            "transitive_links": self.transitive_links,
            "confidence_score": round(self.confidence_score, 4),
            "insufficient_evidence": self.insufficient_evidence,
            "insufficient_reason": self.insufficient_reason,
            "explanation_steps": self.explanation_steps,
        }


class ReasoningEngine:
    """
    Modular Rule-Based Inference Engine for Symbolic Question Answering.

    Rules can be inspected via `get_rule_catalog()` and extended dynamically
    via `register_rule()`.
    """

    def __init__(
        self,
        min_confidence: float = 0.34,
        min_coverage: float = 0.34,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_coverage = min_coverage
        self.rules: List[InferenceRule] = []
        self._register_default_rules()

    def register_rule(self, rule: InferenceRule) -> None:
        """Add or replace a modular rule and keep rules ordered by priority."""
        self.rules = [r for r in self.rules if r.rule_id != rule.rule_id]
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority)

    def get_rule_catalog(self) -> List[Dict[str, Any]]:
        """Return human-readable metadata for all registered inference rules."""
        return [
            {
                "rule_id": r.rule_id,
                "name": r.name,
                "priority": r.priority,
                "condition": r.condition_text,
                "action": r.action_text,
            }
            for r in self.rules
        ]

    # ------------------------------------------------------------------
    # Default Symbolic Inference Rules
    # ------------------------------------------------------------------

    def _register_default_rules(self) -> None:
        # RULE 1: Definition Question & Copula Fact Prioritization
        def r1_cond(pq: ProcessedQuestion) -> bool:
            q = pq.normalized_question.lower()
            return pq.question_type == "DEFINITION" or any(
                p in q for p in ("what is", "what are", "define ", "meaning of")
            )

        def r1_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            boost = 0.0
            reasons: List[str] = []
            fact = cand.fact
            if fact and fact.facets.get("is_definition"):
                boost += 0.25
                reasons.append("sentence matches definition/copula pattern")
            if fact and pq.focus_target:
                ft = pq.focus_target.lower()
                subj = fact.subject.lower()
                if ft == subj or ft in subj or subj in ft:
                    boost += 0.22
                    reasons.append(f"fact subject '{fact.subject}' aligns with target '{pq.focus_target}'")
            return boost, "; ".join(reasons)

        self.register_rule(
            InferenceRule(
                rule_id="RULE-01",
                name="Definition Classification & Copula Rule",
                priority=1,
                condition_text="IF question contains 'what is' / 'what are' / 'define' (DEFINITION)",
                action_text="THEN prioritize definition facts ('is defined as', 'is a', 'refers to') matching the target subject.",
                applies_to_query=r1_cond,
                evaluate_candidate=r1_eval,
            )
        )

        # RULE 2: Temporal / Date Fact Search
        def r2_cond(pq: ProcessedQuestion) -> bool:
            q = pq.normalized_question.lower()
            return pq.question_type == "WHEN" or "when" in q or "what year" in q

        def r2_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if fact and fact.facets.get("has_date"):
                return 0.30, f"contains date/temporal markers {fact.dates}"
            if re.search(r"\b(?:1[0-9]{3}|20[0-9]{2}|century)\b", cand.sentence_text, re.IGNORECASE):
                return 0.25, "contains explicit year or century reference"
            return -0.10, "no date-related fact found (down-ranked for WHEN query)"

        self.register_rule(
            InferenceRule(
                rule_id="RULE-02",
                name="Temporal & Date-Fact Retrieval Rule",
                priority=2,
                condition_text="IF question contains 'when' / 'what year' / 'what date' (WHEN)",
                action_text="THEN search and prioritize facts containing dates, years, or temporal markers.",
                applies_to_query=r2_cond,
                evaluate_candidate=r2_eval,
            )
        )

        # RULE 3: Agent / Named Entity Prioritization
        def r3_cond(pq: ProcessedQuestion) -> bool:
            q = pq.normalized_question.lower()
            return pq.question_type == "WHO" or bool(re.search(r"\bwho\b", q))

        def r3_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            boost = 0.0
            reasons: List[str] = []
            if fact and fact.facets.get("has_named_entity"):
                boost += 0.24
                reasons.append(f"contains identifiable entities {fact.entities[:4]}")
            if re.search(
                r"\b(by|coined|invented|developed|created|founded|proposed|published|discovered)\b",
                cand.sentence_text,
                re.IGNORECASE,
            ):
                boost += 0.14
                reasons.append("contains attribution/authorship predicate")
            if not reasons:
                return -0.10, "lacks identifiable person/organization entity"
            return boost, "; ".join(reasons)

        self.register_rule(
            InferenceRule(
                rule_id="RULE-03",
                name="Named-Entity & Authorship Prioritization Rule",
                priority=3,
                condition_text="IF question contains 'who' / 'whom' / 'whose' (WHO)",
                action_text="THEN prioritize facts containing identifiable names and authorship predicates.",
                applies_to_query=r3_cond,
                evaluate_candidate=r3_eval,
            )
        )

        # RULE 4: Numerical & Quantitative Search
        def r4_cond(pq: ProcessedQuestion) -> bool:
            q = pq.normalized_question.lower()
            return pq.question_type == "NUMERICAL" or any(
                p in q for p in ("how many", "how much", "percentage", "number of")
            )

        def r4_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if fact and fact.facets.get("has_number"):
                return 0.30, f"contains numerical values {fact.numbers}"
            if re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b", cand.sentence_text, re.IGNORECASE):
                return 0.18, "contains written numerical quantifier"
            return -0.10, "no numerical information found (down-ranked for NUMERICAL query)"

        self.register_rule(
            InferenceRule(
                rule_id="RULE-04",
                name="Numerical Information Retrieval Rule",
                priority=4,
                condition_text="IF question contains 'how many' / 'how much' / 'percentage' (NUMERICAL)",
                action_text="THEN search and prioritize facts containing numbers, counts, or percentages.",
                applies_to_query=r4_cond,
                evaluate_candidate=r4_eval,
            )
        )

        # RULE 5: Spatial / Location Prioritization
        def r5_cond(pq: ProcessedQuestion) -> bool:
            return pq.question_type == "WHERE"

        def r5_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if fact and fact.facets.get("has_location_cue"):
                return 0.28, "contains spatial/institution location cues"
            if re.search(r"\b(?:in|at)\s+[A-Z][a-z]+", cand.sentence_text):
                return 0.18, "contains preposition + capitalized place pattern"
            return -0.08, "no location cue detected"

        self.register_rule(
            InferenceRule(
                rule_id="RULE-05",
                name="Spatial & Location Retrieval Rule",
                priority=5,
                condition_text="IF question contains 'where' / location cues (WHERE)",
                action_text="THEN prioritize facts containing spatial prepositions or institution/place cues.",
                applies_to_query=r5_cond,
                evaluate_candidate=r5_eval,
            )
        )

        # RULE 6: Causal / Reason Inference
        def r6_cond(pq: ProcessedQuestion) -> bool:
            return pq.question_type == "WHY"

        def r6_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if fact and fact.facets.get("is_causal"):
                return 0.24, "contains causal/explanatory markers ('because', 'enables', 'due to')"
            return 0.0, ""

        self.register_rule(
            InferenceRule(
                rule_id="RULE-06",
                name="Causal & Purpose Reasoning Rule",
                priority=6,
                condition_text="IF question asks 'why' / 'reason' / 'purpose' (WHY)",
                action_text="THEN prioritize sentences containing causal or purpose indicators.",
                applies_to_query=r6_cond,
                evaluate_candidate=r6_eval,
            )
        )

        # RULE 7: Procedural / Mechanism Inference
        def r7_cond(pq: ProcessedQuestion) -> bool:
            return pq.question_type == "HOW"

        def r7_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if fact and fact.facets.get("is_procedural"):
                return 0.22, "contains procedural/mechanism indicators ('by', 'using', 'combines', 'maps')"
            return 0.0, ""

        self.register_rule(
            InferenceRule(
                rule_id="RULE-07",
                name="Procedural Mechanism Rule",
                priority=7,
                condition_text="IF question asks 'how' / mechanism / process (HOW)",
                action_text="THEN prioritize sentences describing methods, steps, or operational mechanisms.",
                applies_to_query=r7_cond,
                evaluate_candidate=r7_eval,
            )
        )

        # RULE 8: Subject-Predicate-Object Triple Alignment
        def r8_cond(pq: ProcessedQuestion) -> bool:
            return bool(pq.keywords)

        def r8_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            fact = cand.fact
            if not fact or not fact.facets.get("has_explicit_triple"):
                return 0.0, ""
            q_norms = {normalize_token(k) for k in pq.keywords}
            subj_norms = {normalize_token(k) for k in tokenize_keywords(fact.subject)}
            obj_norms = {normalize_token(k) for k in tokenize_keywords(fact.object)}
            subj_overlap = len(q_norms & subj_norms)
            obj_overlap = len(q_norms & obj_norms)
            if pq.focus_target:
                ft_norms = {normalize_token(k) for k in tokenize_keywords(pq.focus_target)}
                if ft_norms and ft_norms == subj_norms:
                    return 0.32, f"query focus target '{pq.focus_target}' exactly matches triple Subject '{fact.subject}'"
            if subj_overlap > 0 and obj_overlap > 0:
                return 0.16, "query aligns with both Subject and Object of extracted S-P-O triple"
            if subj_overlap > 0:
                return 0.10, "query aligns with Subject of extracted S-P-O triple"
            return 0.0, ""

        self.register_rule(
            InferenceRule(
                rule_id="RULE-08",
                name="Knowledge Triple Structural Alignment Rule",
                priority=8,
                condition_text="IF candidate maps to an explicit Subject-Relationship-Object triple",
                action_text="THEN boost candidates whose S-P-O slots align with query terms.",
                applies_to_query=r8_cond,
                evaluate_candidate=r8_eval,
            )
        )

        # RULE 9: Exact Multi-Word Phrase Relevance Boost
        def r9_cond(pq: ProcessedQuestion) -> bool:
            return bool(pq.phrases)

        def r9_eval(pq: ProcessedQuestion, cand: SearchCandidate) -> Tuple[float, str]:
            if cand.matched_phrases:
                boost = min(0.24, 0.12 * len(cand.matched_phrases))
                return boost, f"exact phrase match: {cand.matched_phrases}"
            return 0.0, ""

        self.register_rule(
            InferenceRule(
                rule_id="RULE-09",
                name="Exact Phrase & Relevance Ranking Rule",
                priority=9,
                condition_text="IF multiple relevant facts are found and query contains key phrases",
                action_text="THEN rank candidates higher according to exact phrase and keyword relevance.",
                applies_to_query=r9_cond,
                evaluate_candidate=r9_eval,
            )
        )

    # ------------------------------------------------------------------
    # Execution & Explanation
    # ------------------------------------------------------------------

    def reason(
        self,
        processed_question: ProcessedQuestion,
        index: InvertedIndex,
        kb: KnowledgeBase,
        doc_filter: Optional[str] = None,
        min_confidence_override: Optional[float] = None,
    ) -> ReasoningResult:
        """
        Execute rule-based inference over Inverted Index candidates and
        return ranked results, activated rule trace, and grounding verdict.
        """
        explanation_steps: List[str] = []
        activated_rules: List[Dict[str, Any]] = []

        # Include question-classification rule activations
        for qr in processed_question.activated_rules:
            activated_rules.append({
                "rule_id": qr["rule_id"],
                "stage": "Question Classification",
                "rule_text": qr["rule_text"],
                "detail": f"Matched pattern {qr['condition_matched']} -> {qr['category']}",
            })

        explanation_steps.append(
            f"Classified question as '{processed_question.question_type}' with query keywords "
            f"{processed_question.keywords} and phrases {processed_question.phrases}."
        )

        if not processed_question.keywords:
            return ReasoningResult(
                processed_question=processed_question,
                activated_rules=activated_rules,
                ranked_candidates=[],
                selected_candidate=None,
                supporting_candidates=[],
                transitive_links=[],
                confidence_score=0.0,
                insufficient_evidence=True,
                insufficient_reason="No searchable content keywords found in question.",
                explanation_steps=explanation_steps + ["Abstained: no content keywords extracted from question."],
            )

        raw_candidates = index.search(
            query_keywords=processed_question.keywords,
            query_phrases=processed_question.phrases,
            focus_target=processed_question.focus_target,
            doc_filter=doc_filter,
            top_k=12,
        )

        if not raw_candidates:
            explanation_steps.append("Inverted Index lookup returned 0 matching sentences.")
            return ReasoningResult(
                processed_question=processed_question,
                activated_rules=activated_rules,
                ranked_candidates=[],
                selected_candidate=None,
                supporting_candidates=[],
                transitive_links=[],
                confidence_score=0.0,
                insufficient_evidence=True,
                insufficient_reason="No matching keywords found in the Knowledge Base.",
                explanation_steps=explanation_steps,
            )

        explanation_steps.append(
            f"Inverted Index retrieved {len(raw_candidates)} candidate sentences for evaluation."
        )

        # Apply modular inference rules to every candidate
        applicable_rules = [r for r in self.rules if r.applies_to_query(processed_question)]
        for rule in applicable_rules:
            activated_rules.append({
                "rule_id": rule.rule_id,
                "stage": "Rule-Based Reasoning",
                "rule_text": f"{rule.condition_text} {rule.action_text}",
                "detail": rule.name,
            })

        reasoned_list: List[ReasonedCandidate] = []
        for cand in raw_candidates:
            total_boost = 0.0
            fired_for_cand: List[Dict[str, Any]] = []
            for rule in applicable_rules:
                delta, reason = rule.evaluate_candidate(processed_question, cand)
                if delta != 0.0 or reason:
                    total_boost += delta
                    fired_for_cand.append({
                        "rule_id": rule.rule_id,
                        "name": rule.name,
                        "delta": round(delta, 4),
                        "reason": reason,
                    })
            final_score = max(0.0, cand.retrieval_score + total_boost)
            reasoned_list.append(
                ReasonedCandidate(
                    candidate=cand,
                    base_retrieval_score=cand.retrieval_score,
                    rule_boost=total_boost,
                    final_score=final_score,
                    fired_rules=fired_for_cand,
                )
            )

        # RULE-10: Multi-candidate deterministic ranking
        reasoned_list.sort(
            key=lambda rc: (
                -rc.final_score,
                -rc.candidate.keyword_coverage,
                -len(rc.candidate.matched_phrases),
                rc.candidate.page_number,
            )
        )
        activated_rules.append({
            "rule_id": "RULE-10",
            "stage": "Ranking & Selection",
            "rule_text": "IF multiple relevant facts are found THEN rank by combined retrieval + rule-inference score.",
            "detail": f"Ranked {len(reasoned_list)} candidates; top score = {reasoned_list[0].final_score:.3f}",
        })

        top = reasoned_list[0]
        # Convert raw score (~0.0 to ~1.5+) into calibrated 0.0 - 1.0 confidence
        confidence = min(0.99, round(top.final_score / 1.15, 4))

        # Grounding Gate (RULE-11): prevent unsupported/hallucinated answers
        threshold = min_confidence_override if min_confidence_override is not None else self.min_confidence
        insufficient = False
        reason_msg = ""

        num_q_kws = len(processed_question.keywords)
        cov = top.candidate.keyword_coverage

        # Require stronger keyword coverage if question has >= 3 keywords and no exact phrase match
        effective_min_cov = self.min_coverage
        if num_q_kws >= 3 and not top.candidate.matched_phrases:
            effective_min_cov = max(effective_min_cov, 0.50)

        # Question-type specific facet validation for strict factual grounding
        if processed_question.question_type == "WHEN" and not (
            top.candidate.fact and top.candidate.fact.facets.get("has_date")
        ):
            if cov < 0.75:
                insufficient = True
                reason_msg = "Query asks for a date/time ('WHEN'), but no date-bearing matching fact met threshold."

        if processed_question.question_type == "NUMERICAL" and not (
            top.candidate.fact and top.candidate.fact.facets.get("has_number")
        ):
            if cov < 0.75:
                insufficient = True
                reason_msg = "Query asks for a number/count ('NUMERICAL'), but no quantitative matching fact met threshold."

        # Check for missing core topic/attribute terms absent from the entire Knowledge Base
        if not insufficient and cov < 1.0:
            matched_norms = {normalize_token(m) for m in top.candidate.matched_keywords}
            unmatched_kws = [
                k for k in processed_question.keywords
                if normalize_token(k) not in matched_norms
            ]
            oov_unmatched = [k for k in unmatched_kws if not index.lookup(k)]
            is_def_fact = bool(top.candidate.fact and top.candidate.fact.facets.get("is_definition"))
            if oov_unmatched and processed_question.question_type in ("DEFINITION", "WHAT") and not is_def_fact:
                insufficient = True
                reason_msg = (
                    f"Core query term(s) {oov_unmatched} do not appear in the Knowledge Base "
                    f"and no matching definition was found."
                )

        if not insufficient and (confidence < threshold or cov < effective_min_cov):
            insufficient = True
            reason_msg = (
                f"Top candidate did not meet grounding threshold "
                f"(confidence={confidence:.2f} < {threshold:.2f} or "
                f"keyword_coverage={cov:.2f} < {effective_min_cov:.2f})."
            )

        activated_rules.append({
            "rule_id": "RULE-11",
            "stage": "Grounding Verification",
            "rule_text": "IF top candidate satisfies confidence and keyword coverage thresholds THEN emit grounded answer ELSE abstain.",
            "detail": (
                f"REJECTED: {reason_msg}"
                if insufficient
                else f"VERIFIED: confidence={confidence:.2%}, coverage={cov:.2%}"
            ),
        })

        if insufficient:
            explanation_steps.append(f"Grounding Gate triggered abstention: {reason_msg}")
            return ReasoningResult(
                processed_question=processed_question,
                activated_rules=activated_rules,
                ranked_candidates=reasoned_list[:5],
                selected_candidate=None,
                supporting_candidates=[],
                transitive_links=[],
                confidence_score=confidence,
                insufficient_evidence=True,
                insufficient_reason=reason_msg,
                explanation_steps=explanation_steps,
            )

        # Select supporting complementary sentences (especially for LIST / HOW / WHY / multi-sentence topics)
        supporting = self._select_supporting_candidates(
            processed_question, reasoned_list
        )

        # RULE-12: Forward-chaining transitive fact linking (if object/subject connects to another KB fact)
        transitive_links = self._find_transitive_links(top, kb)
        if transitive_links:
            activated_rules.append({
                "rule_id": "RULE-12",
                "stage": "Forward-Chaining Inference",
                "rule_text": "IF selected fact's subject/object links to another Knowledge Base fact THEN attach supporting inference chain.",
                "detail": f"Linked {len(transitive_links)} related Knowledge Base fact(s).",
            })
            explanation_steps.append(
                f"Forward-chaining linked {len(transitive_links)} complementary KB fact(s)."
            )

        explanation_steps.append(
            f"Selected primary evidence from '{top.candidate.doc_name}' (Page {top.candidate.page_number}, "
            f"Section '{top.candidate.section}') with final score {top.final_score:.3f} "
            f"(confidence {confidence:.1%})."
        )

        return ReasoningResult(
            processed_question=processed_question,
            activated_rules=activated_rules,
            ranked_candidates=reasoned_list[:6],
            selected_candidate=top,
            supporting_candidates=supporting,
            transitive_links=transitive_links,
            confidence_score=confidence,
            insufficient_evidence=False,
            insufficient_reason="",
            explanation_steps=explanation_steps,
        )

    @staticmethod
    def _select_supporting_candidates(
        pq: ProcessedQuestion, ranked: List[ReasonedCandidate]
    ) -> List[ReasonedCandidate]:
        """Select primary + complementary grounded sentences without redundancy."""
        if not ranked:
            return []
        top = ranked[0]
        selected = [top]

        # If a DEFINITION query already found an explicit definition matching focus target, keep it crisp
        if (
            pq.question_type == "DEFINITION"
            and top.candidate.fact
            and top.candidate.fact.facets.get("is_definition")
        ):
            return selected

        # For LIST, WHY, HOW, WHAT, include up to 2 complementary high-scoring sentences
        max_total = 3 if pq.question_type in ("LIST", "WHY", "HOW", "WHAT") else 2
        for rc in ranked[1:]:
            if len(selected) >= max_total:
                break
            # Must still be reasonably relevant relative to top candidate
            if rc.final_score >= max(0.35, top.final_score * 0.72) and rc.candidate.keyword_coverage >= 0.50:
                selected.append(rc)
        return selected

    @staticmethod
    def _find_transitive_links(
        top: ReasonedCandidate, kb: KnowledgeBase
    ) -> List[Dict[str, Any]]:
        """
        Deterministic 1-hop symbolic fact linking:
        Find another explicit triple whose subject shares meaningful tokens with
        the selected fact's subject or object (excluding the same sentence).
        """
        fact = top.candidate.fact
        if not fact or not fact.facets.get("has_explicit_triple"):
            return []

        obj_tokens = set(tokenize_keywords(fact.object, remove_stopwords=True))
        subj_tokens = set(tokenize_keywords(fact.subject, remove_stopwords=True))
        links: List[Dict[str, Any]] = []

        for other in kb.facts:
            if other.sentence_id == fact.sentence_id:
                continue
            if not other.facets.get("has_explicit_triple"):
                continue
            other_subj_tokens = set(tokenize_keywords(other.subject, remove_stopwords=True))
            if not other_subj_tokens:
                continue
            # Direct link: Fact1.object -> Fact2.subject or shared core subject elaboration
            if other_subj_tokens.issubset(obj_tokens) or (
                len(other_subj_tokens & subj_tokens) >= 1
                and other.subject.lower() == fact.subject.lower()
            ):
                links.append({
                    "from_fact_id": fact.fact_id,
                    "to_fact_id": other.fact_id,
                    "chain": (
                        f"[{fact.subject} --({fact.relationship})--> {fact.object}] "
                        f"==> [{other.subject} --({other.relationship})--> {other.object}]"
                    ),
                    "linked_sentence": other.sentence_text,
                    "page_number": other.source_page,
                    "section": other.section,
                })
                if len(links) >= 2:
                    break
        return links
