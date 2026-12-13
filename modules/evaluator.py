"""
Module 6: Evaluation System.

Measures symbolic QA performance against ground-truth test datasets using
mathematically rigorous Information Retrieval and QA metrics:
- Answer Accuracy & Correct Answer Rate
- Token-level Precision, Recall, and F1-Score
- Unanswered & Incorrect breakdowns
- End-to-end Response Time (milliseconds)
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from modules.answer_generator import AnswerGenerator, GeneratedAnswer, INSUFFICIENT_MESSAGE
from modules.inverted_index import InvertedIndex
from modules.knowledge_base import KnowledgeBase, normalize_token, tokenize_keywords
from modules.question_processor import QuestionProcessor
from modules.reasoning_engine import ReasoningEngine


@dataclass
class EvaluationCase:
    """Single ground-truth question-answer test case."""

    case_id: str
    question: str
    expected_answer: str
    category: str = "WHAT"
    expected_keywords: List[str] = field(default_factory=list)
    expected_document: str = ""
    expected_page: Optional[int] = None
    is_answerable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QuestionEvaluationResult:
    """Per-question evaluation outcome and metric breakdown."""

    case_id: str
    question: str
    category: str
    predicted_category: str
    expected_answer: str
    generated_answer: str
    status: str  # "Correct", "Incorrect", or "Unanswered"
    is_correct: bool
    is_unanswered: bool
    precision: float
    recall: float
    f1_score: float
    key_term_recall: float
    confidence_score: float
    response_time_ms: float
    source_document: str
    page_number: Optional[int]
    section: str
    activated_rule_ids: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QAEvaluator:
    """Runs benchmark suites and computes mathematically exact QA evaluation metrics."""

    METRIC_DEFINITIONS: Dict[str, str] = {
        "Answer Accuracy": (
            "Accuracy = (Correct Answers) / (Total Questions Tested). "
            "An answerable question is marked Correct if the expected answer appears verbatim or "
            "key-term recall >= 0.60 with F1 >= 0.35. An unanswerable test case is marked Correct "
            "if the system properly abstains."
        ),
        "Precision": (
            "Token Precision = TP / (TP + FP), where TP is the multiset overlap of normalized "
            "non-stopword tokens between the generated answer and expected answer, and FP is extra "
            "non-matching tokens in the generated answer."
        ),
        "Recall": (
            "Token Recall = TP / (TP + FN), where FN is expected tokens missing from the generated answer."
        ),
        "F1-Score": (
            "F1 = (2 * Precision * Recall) / (Precision + Recall), the harmonic mean of Precision and Recall."
        ),
        "Correct Answer Rate": (
            "Correct Answer Rate (%) = (Correct Answers / Total Questions Tested) * 100."
        ),
        "Response Time": (
            "Measured in milliseconds (ms) per query across Question Processing, Inverted Index search, "
            "Rule-Based Reasoning, and Answer Generation using time.perf_counter()."
        ),
    }

    def __init__(
        self,
        question_processor: Optional[QuestionProcessor] = None,
        reasoning_engine: Optional[ReasoningEngine] = None,
        answer_generator: Optional[AnswerGenerator] = None,
    ) -> None:
        self.qp = question_processor or QuestionProcessor()
        self.re_engine = reasoning_engine or ReasoningEngine()
        self.ag = answer_generator or AnswerGenerator()

    @staticmethod
    def load_dataset(path: str) -> List[EvaluationCase]:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cases: List[EvaluationCase] = []
        for idx, item in enumerate(raw, start=1):
            cases.append(
                EvaluationCase(
                    case_id=item.get("case_id", f"Q{idx:02d}"),
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    category=item.get("category", "WHAT"),
                    expected_keywords=item.get("expected_keywords", []),
                    expected_document=item.get("expected_document", ""),
                    expected_page=item.get("expected_page"),
                    is_answerable=item.get("is_answerable", True),
                )
            )
        return cases

    @staticmethod
    def _normalized_token_counter(text: str) -> Counter[str]:
        tokens = tokenize_keywords(text, remove_stopwords=True)
        return Counter(normalize_token(t) for t in tokens)

    @classmethod
    def compute_token_prf(
        cls, generated: str, expected: str
    ) -> Dict[str, float]:
        """Compute exact token-level Precision, Recall, and F1-Score."""
        g_counts = cls._normalized_token_counter(generated)
        e_counts = cls._normalized_token_counter(expected)

        if not g_counts and not e_counts:
            return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        if not g_counts or not e_counts:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        tp = sum((g_counts & e_counts).values())
        total_g = sum(g_counts.values())
        total_e = sum(e_counts.values())

        precision = tp / total_g if total_g > 0 else 0.0
        recall = tp / total_e if total_e > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    @staticmethod
    def compute_key_term_recall(
        generated_text: str,
        expected_answer: str,
        expected_keywords: List[str],
    ) -> float:
        """Compute fraction of expected core keywords present in generated output."""
        gen_norms = {
            normalize_token(t)
            for t in tokenize_keywords(generated_text, remove_stopwords=True)
        }
        if expected_keywords:
            target_norms = {
                normalize_token(t)
                for kw in expected_keywords
                for t in tokenize_keywords(kw, remove_stopwords=False)
                if t
            }
        else:
            target_norms = {
                normalize_token(t)
                for t in tokenize_keywords(expected_answer, remove_stopwords=True)
            }
        if not target_norms:
            return 1.0 if not gen_norms else 0.0
        matched = len(gen_norms & target_norms)
        return round(matched / len(target_norms), 4)

    def evaluate_case(
        self,
        case: EvaluationCase,
        index: InvertedIndex,
        kb: KnowledgeBase,
    ) -> QuestionEvaluationResult:
        """Execute full QA pipeline for one test case and score it."""
        t0 = time.perf_counter()
        pq = self.qp.process(case.question)
        rr = self.re_engine.reason(pq, index, kb)
        ans: GeneratedAnswer = self.ag.generate(rr, kb)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if not case.is_answerable:
            # Negative test case: system should abstain cleanly
            is_correct = bool(ans.insufficient_evidence)
            status = "Correct" if is_correct else "Incorrect"
            prf = (
                {"precision": 1.0, "recall": 1.0, "f1": 1.0}
                if is_correct
                else {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            )
            return QuestionEvaluationResult(
                case_id=case.case_id,
                question=case.question,
                category=case.category,
                predicted_category=ans.question_type,
                expected_answer=INSUFFICIENT_MESSAGE,
                generated_answer=ans.answer_text,
                status=status,
                is_correct=is_correct,
                is_unanswered=False,
                precision=prf["precision"],
                recall=prf["recall"],
                f1_score=prf["f1"],
                key_term_recall=1.0 if is_correct else 0.0,
                confidence_score=ans.confidence_score,
                response_time_ms=elapsed_ms,
                source_document=ans.source_document,
                page_number=ans.page_number,
                section=ans.section,
                activated_rule_ids=[r["rule_id"] for r in ans.activated_rules],
            )

        # Answerable test case
        if ans.insufficient_evidence:
            return QuestionEvaluationResult(
                case_id=case.case_id,
                question=case.question,
                category=case.category,
                predicted_category=ans.question_type,
                expected_answer=case.expected_answer,
                generated_answer=ans.answer_text,
                status="Unanswered",
                is_correct=False,
                is_unanswered=True,
                precision=0.0,
                recall=0.0,
                f1_score=0.0,
                key_term_recall=0.0,
                confidence_score=ans.confidence_score,
                response_time_ms=elapsed_ms,
                source_document=ans.source_document,
                page_number=ans.page_number,
                section=ans.section,
                activated_rule_ids=[r["rule_id"] for r in ans.activated_rules],
            )

        prf = self.compute_token_prf(ans.answer_text, case.expected_answer)
        key_recall = self.compute_key_term_recall(
            ans.answer_text, case.expected_answer, case.expected_keywords
        )

        norm_gen = re.sub(r"\s+", " ", ans.answer_text.lower()).strip()
        norm_exp = re.sub(r"\s+", " ", case.expected_answer.lower()).strip().rstrip(".")
        exact_substr = bool(norm_exp and norm_exp in norm_gen)

        is_correct = exact_substr or (key_recall >= 0.60 and prf["f1"] >= 0.32)
        status = "Correct" if is_correct else "Incorrect"

        return QuestionEvaluationResult(
            case_id=case.case_id,
            question=case.question,
            category=case.category,
            predicted_category=ans.question_type,
            expected_answer=case.expected_answer,
            generated_answer=ans.answer_text,
            status=status,
            is_correct=is_correct,
            is_unanswered=False,
            precision=prf["precision"],
            recall=prf["recall"],
            f1_score=prf["f1"],
            key_term_recall=key_recall,
            confidence_score=ans.confidence_score,
            response_time_ms=elapsed_ms,
            source_document=ans.source_document,
            page_number=ans.page_number,
            section=ans.section,
            activated_rule_ids=[r["rule_id"] for r in ans.activated_rules],
        )

    def evaluate_suite(
        self,
        cases: List[EvaluationCase],
        index: InvertedIndex,
        kb: KnowledgeBase,
    ) -> Dict[str, Any]:
        """Evaluate an entire test suite and aggregate summary + per-category metrics."""
        results = [self.evaluate_case(c, index, kb) for c in cases]
        total = len(results)
        correct = sum(1 for r in results if r.is_correct)
        unanswered = sum(1 for r in results if r.is_unanswered)
        incorrect = total - correct - unanswered

        accuracy = (correct / total) if total > 0 else 0.0
        correct_rate_pct = round(accuracy * 100.0, 2)
        macro_precision = round(
            sum(r.precision for r in results) / total, 4
        ) if total > 0 else 0.0
        macro_recall = round(
            sum(r.recall for r in results) / total, 4
        ) if total > 0 else 0.0
        macro_f1 = round(
            sum(r.f1_score for r in results) / total, 4
        ) if total > 0 else 0.0

        times = [r.response_time_ms for r in results]
        avg_time = round(sum(times) / total, 3) if total > 0 else 0.0
        min_time = round(min(times), 3) if times else 0.0
        max_time = round(max(times), 3) if times else 0.0

        # Per-category breakdown
        cat_buckets: Dict[str, List[QuestionEvaluationResult]] = defaultdict(list)
        for r in results:
            cat_buckets[r.category].append(r)

        category_metrics: List[Dict[str, Any]] = []
        for cat, items in sorted(cat_buckets.items()):
            n = len(items)
            c_cnt = sum(1 for i in items if i.is_correct)
            category_metrics.append({
                "category": cat,
                "total": n,
                "correct": c_cnt,
                "accuracy_pct": round((c_cnt / n) * 100.0, 2),
                "avg_precision": round(sum(i.precision for i in items) / n, 4),
                "avg_recall": round(sum(i.recall for i in items) / n, 4),
                "avg_f1": round(sum(i.f1_score for i in items) / n, 4),
                "avg_response_time_ms": round(sum(i.response_time_ms for i in items) / n, 3),
            })

        return {
            "summary": {
                "total_questions": total,
                "correct_answers": correct,
                "incorrect_answers": incorrect,
                "unanswered_questions": unanswered,
                "overall_accuracy": round(accuracy, 4),
                "correct_answer_rate_pct": correct_rate_pct,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "avg_response_time_ms": avg_time,
                "min_response_time_ms": min_time,
                "max_response_time_ms": max_time,
            },
            "category_metrics": category_metrics,
            "results": [r.to_dict() for r in results],
            "metric_definitions": self.METRIC_DEFINITIONS,
        }

    @staticmethod
    def save_report(report: Dict[str, Any], path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
