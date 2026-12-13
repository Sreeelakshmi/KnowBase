"""
Comprehensive unit and integration tests for KnowBase Symbolic AI Document QA System.

Run with:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import unittest

from modules.answer_generator import AnswerGenerator, INSUFFICIENT_MESSAGE
from modules.document_processor import DocumentProcessingError, DocumentProcessor
from modules.evaluator import EvaluationCase, QAEvaluator
from modules.inverted_index import InvertedIndex
from modules.knowledge_base import KnowledgeBase
from modules.question_processor import QuestionProcessor
from modules.reasoning_engine import InferenceRule, ReasoningEngine


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_TXT = os.path.join(ROOT_DIR, "sample_documents", "artificial_intelligence_overview.txt")
SAMPLE_DOCX = os.path.join(ROOT_DIR, "sample_documents", "knowledge_based_systems_guide.docx")
SAMPLE_PDF = os.path.join(ROOT_DIR, "sample_documents", "expert_systems_case_study.pdf")
SAMPLE_DATASET = os.path.join(ROOT_DIR, "data", "sample_qa_dataset.json")


class TestComplianceNoNLPOrRAG(unittest.TestCase):
    """Verify strict compliance with the prohibition on NLP, RAG, and LLM libraries."""

    PROHIBITED_IMPORTS = (
        "nltk", "spacy", "transformers", "langchain", "llama_index",
        "openai", "anthropic", "google.generativeai", "google.genai",
        "sentence_transformers", "chromadb", "faiss", "pinecone", "gensim",
    )

    def test_no_prohibited_imports_in_source(self) -> None:
        files_to_check = [os.path.join(ROOT_DIR, "app.py")]
        modules_dir = os.path.join(ROOT_DIR, "modules")
        for fname in os.listdir(modules_dir):
            if fname.endswith(".py"):
                files_to_check.append(os.path.join(modules_dir, fname))

        for path in files_to_check:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            for lib in self.PROHIBITED_IMPORTS:
                pattern = rf"^\s*(?:import|from)\s+{re.escape(lib)}\b"
                self.assertIsNone(
                    re.search(pattern, content, re.MULTILINE),
                    f"Prohibited library '{lib}' imported in {path}",
                )


class TestDocumentProcessor(unittest.TestCase):
    def setUp(self) -> None:
        self.dp = DocumentProcessor()

    def test_process_txt_docx_pdf_samples(self) -> None:
        txt_doc = self.dp.process_file(SAMPLE_TXT)
        docx_doc = self.dp.process_file(SAMPLE_DOCX)
        pdf_doc = self.dp.process_file(SAMPLE_PDF)

        self.assertEqual(txt_doc.file_type, "TXT")
        self.assertGreater(txt_doc.stats["total_sentences"], 15)
        self.assertGreater(txt_doc.stats["total_sections"], 3)

        self.assertEqual(docx_doc.file_type, "DOCX")
        self.assertGreater(docx_doc.stats["total_sentences"], 10)
        self.assertIn("1. Architecture of a Knowledge-Based System", docx_doc.sections)

        self.assertEqual(pdf_doc.file_type, "PDF")
        self.assertEqual(pdf_doc.stats["total_pages"], 3)
        page_nums = {s.page_number for s in pdf_doc.sentences}
        self.assertEqual(page_nums, {1, 2, 3})

    def test_sentence_splitting_protects_abbreviations_and_decimals(self) -> None:
        sample = (
            "Dr. Alan Turing proposed tests, e.g. the Turing Test, with values like 3.14 and -1.0. "
            "Prof. McCarthy coined AI in 1956."
        )
        sents = self.dp.split_sentences(sample)
        self.assertEqual(len(sents), 2)
        self.assertIn("3.14 and -1.0.", sents[0])

    def test_unsupported_and_empty_files_raise(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            self.dp.process_file(b"hello", filename="notes.csv")
        with self.assertRaises(DocumentProcessingError):
            self.dp.process_file(b"", filename="empty.txt")


class TestKnowledgeBaseAndInvertedIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dp = DocumentProcessor()
        cls.docs = [
            dp.process_file(SAMPLE_TXT),
            dp.process_file(SAMPLE_DOCX),
            dp.process_file(SAMPLE_PDF),
        ]
        cls.kb = KnowledgeBase.from_documents(cls.docs)
        cls.index = InvertedIndex.build_from_kb(cls.kb)

    def test_canonical_spo_triple_extraction(self) -> None:
        matches = [
            f for f in self.kb.facts
            if "enables machines to perform tasks" in f.sentence_text
        ]
        self.assertEqual(len(matches), 1)
        triple = matches[0].to_triple_dict()
        self.assertEqual(triple["subject"], "Artificial Intelligence")
        self.assertEqual(triple["relationship"], "enables")
        self.assertIn("machines to perform tasks", triple["object"])
        self.assertEqual(triple["source_page"], 1)

    def test_json_and_sqlite_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "kb.json")
            db_path = os.path.join(tmpdir, "kb.db")
            self.kb.save_json(json_path)
            self.kb.save_sqlite(db_path)

            reloaded = KnowledgeBase.load_json(json_path)
            self.assertEqual(len(reloaded.facts), len(self.kb.facts))
            self.assertEqual(len(reloaded.sentences), len(self.kb.sentences))

            conn = sqlite3.connect(db_path)
            try:
                fact_count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
                self.assertEqual(fact_count, len(self.kb.facts))
            finally:
                conn.close()

    def test_inverted_index_lookup_and_search(self) -> None:
        postings = self.index.lookup("MYCIN")
        self.assertGreaterEqual(len(postings), 3)
        results = self.index.search(["mycin", "production", "rules"], query_phrases=["production rules"])
        self.assertGreater(len(results), 0)
        self.assertIn("600 production rules", results[0].sentence_text)


class TestQuestionReasoningAndAnswerGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dp = DocumentProcessor()
        cls.kb = KnowledgeBase.from_documents([
            dp.process_file(SAMPLE_TXT),
            dp.process_file(SAMPLE_DOCX),
            dp.process_file(SAMPLE_PDF),
        ])
        cls.index = InvertedIndex.build_from_kb(cls.kb)
        cls.qp = QuestionProcessor()
        cls.re_engine = ReasoningEngine()
        cls.ag = AnswerGenerator()

    def test_question_classification_categories(self) -> None:
        cases = [
            ("What is Artificial Intelligence?", "DEFINITION"),
            ("Who coined the term Artificial Intelligence?", "WHO"),
            ("When was DENDRAL initiated?", "WHEN"),
            ("Where was the Dartmouth Conference held?", "WHERE"),
            ("Why do rule-based systems provide complete transparency?", "WHY"),
            ("How does forward chaining work?", "HOW"),
            ("How many production rules did MYCIN contain?", "NUMERICAL"),
            ("What are the four primary components of a Knowledge-Based System?", "LIST"),
        ]
        for q, expected_cat in cases:
            pq = self.qp.process(q)
            self.assertEqual(pq.question_type, expected_cat, f"Failed for: {q}")

    def test_grounded_qa_with_evidence_and_rule_trace(self) -> None:
        pq = self.qp.process("How many production rules did MYCIN contain?")
        rr = self.re_engine.reason(pq, self.index, self.kb)
        ans = self.ag.generate(rr, self.kb)

        self.assertFalse(ans.insufficient_evidence)
        self.assertIn("600", ans.answer_text)
        self.assertEqual(ans.page_number, 2)
        self.assertEqual(ans.source_document, "expert_systems_case_study.pdf")
        self.assertIn('<mark class="kb-highlight">', ans.highlighted_evidence_html)
        rule_ids = {r["rule_id"] for r in ans.activated_rules}
        self.assertIn("RULE-04", rule_ids)
        self.assertIn("RULE-10", rule_ids)
        self.assertIn("RULE-11", rule_ids)

    def test_insufficient_evidence_prevents_hallucination(self) -> None:
        for unanswerable in [
            "Who won the FIFA World Cup in 2022?",
            "What is the population of Stanford University?",
            "What is the boiling point of liquid nitrogen?",
        ]:
            pq = self.qp.process(unanswerable)
            rr = self.re_engine.reason(pq, self.index, self.kb)
            ans = self.ag.generate(rr, self.kb)
            self.assertTrue(ans.insufficient_evidence, f"Should abstain for: {unanswerable}")
            self.assertEqual(ans.answer_text, INSUFFICIENT_MESSAGE)
            self.assertGreater(len(ans.related_sections), 0)

    def test_modular_custom_rule_registration(self) -> None:
        custom_engine = ReasoningEngine()
        initial_count = len(custom_engine.get_rule_catalog())
        custom_engine.register_rule(
            InferenceRule(
                rule_id="RULE-CUSTOM-99",
                name="Custom Domain Rule",
                priority=99,
                condition_text="IF query mentions MYCIN",
                action_text="THEN boost MYCIN facts",
                applies_to_query=lambda pq: "mycin" in pq.normalized_question.lower(),
                evaluate_candidate=lambda pq, cand: (0.05, "custom rule fired") if "mycin" in cand.sentence_text.lower() else (0.0, ""),
            )
        )
        self.assertEqual(len(custom_engine.get_rule_catalog()), initial_count + 1)


class TestEvaluator(unittest.TestCase):
    def test_token_prf_math(self) -> None:
        # Exact match -> 1.0, 1.0, 1.0
        exact = QAEvaluator.compute_token_prf(
            "Alan Turing published Computing Machinery",
            "Alan Turing published Computing Machinery",
        )
        self.assertEqual(exact, {"precision": 1.0, "recall": 1.0, "f1": 1.0})

        # 2 overlap out of 4 generated tokens (P=0.5) and 2 expected tokens (R=1.0) -> F1 = 2*0.5*1.0/1.5 = 0.6667
        partial = QAEvaluator.compute_token_prf(
            "Alan Turing published Intelligence paper",
            "Alan Turing",
        )
        self.assertAlmostEqual(partial["precision"], 0.4, places=3)
        self.assertAlmostEqual(partial["recall"], 1.0, places=3)

    def test_full_18_question_benchmark(self) -> None:
        dp = DocumentProcessor()
        kb = KnowledgeBase.from_documents([
            dp.process_file(SAMPLE_TXT),
            dp.process_file(SAMPLE_DOCX),
            dp.process_file(SAMPLE_PDF),
        ])
        index = InvertedIndex.build_from_kb(kb)
        ev = QAEvaluator()
        cases = ev.load_dataset(SAMPLE_DATASET)
        self.assertGreaterEqual(len(cases), 15)

        report = ev.evaluate_suite(cases, index, kb)
        summary = report["summary"]
        self.assertEqual(summary["total_questions"], len(cases))
        self.assertGreaterEqual(summary["overall_accuracy"], 0.85)
        self.assertGreaterEqual(summary["macro_f1"], 0.80)
        self.assertEqual(
            summary["correct_answers"] + summary["incorrect_answers"] + summary["unanswered_questions"],
            summary["total_questions"],
        )


if __name__ == "__main__":
    unittest.main()
