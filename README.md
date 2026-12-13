# KnowBase — AI-Based Document Question Answering System (Symbolic AI)

A complete, explainable **Document Question Answering System** built with **traditional Symbolic Artificial Intelligence** techniques—**Knowledge Representation**, **Inverted Index Information Retrieval**, and a **Rule-Based Inference Engine**—paired with an interactive 6-page **Streamlit** dashboard.

> **Strict Assignment Compliance:** This project intentionally uses **zero NLP libraries** (no NLTK, spaCy, Transformers, Gensim), **zero RAG**, **zero vector databases or embeddings**, and **zero external LLM APIs** (no OpenAI, Gemini, or Claude). All parsing, knowledge extraction, retrieval, reasoning, and evaluation are 100% deterministic and auditable.

---

## System Architecture

![KnowBase Architecture](assets/architecture_diagram.svg)

---

## Project Structure

```text
KnowBase/
├── app.py                              # 6-page Streamlit web dashboard
├── requirements.txt                    # Python dependencies (no NLP/LLM/RAG libs)
├── README.md                           # Setup, workflow, and documentation
│
├── modules/
│   ├── __init__.py
│   ├── document_processor.py           # Module 1: PDF/DOCX/TXT extraction & string-rule segmentation
│   ├── knowledge_base.py               # Module 2: S-P-O triple & facet extraction + JSON/SQLite storage
│   ├── inverted_index.py               # Module 2B/3A: Inverted Index & deterministic IDF-TF ranking
│   ├── question_processor.py           # Module 3B: IF-THEN question classification & keyword extraction
│   ├── reasoning_engine.py             # Module 4: Modular production-rule inference & grounding gate
│   ├── answer_generator.py             # Module 5: Grounded answer synthesis & keyword highlighting
│   └── evaluator.py                    # Module 6: Accuracy, Precision, Recall, F1, & Latency evaluation
│
├── sample_documents/
│   ├── artificial_intelligence_overview.txt
│   ├── knowledge_based_systems_guide.docx
│   └── expert_systems_case_study.pdf   # 3-page PDF for multi-page provenance testing
│
├── data/
│   ├── knowledge_base.json             # Persisted structured Knowledge Base (JSON)
│   ├── knowledge_base.db               # Persisted Knowledge Base (SQLite)
│   ├── sample_qa_dataset.json          # 18-question benchmark dataset across categories
│   └── evaluation_results.json         # Latest benchmark output report
│
├── docs/
│   └── ACADEMIC_DOCUMENTATION.md       # Full 16-section academic report & IEEE 6-page outline
│
├── assets/
│   └── architecture_diagram.svg        # System architecture vector diagram
│
└── tests/
    └── test_system.py                  # Unit, integration, & non-NLP compliance tests
```

---

## Key Features

1. **Document Upload & Processing (`modules/document_processor.py`)**
   - Supports `.pdf` (PyMuPDF / `pdfplumber` / `pypdf`), `.docx` (`python-docx` / pure-Python XML parser), and `.txt`.
   - Preserves page numbers, detects headings/sections, cleans formatting artifacts, and splits paragraphs & sentences using abbreviation-safe deterministic rules.
2. **Knowledge Base Construction (`modules/knowledge_base.py`)**
   - Extracts Subject-Relationship-Object triples (e.g., `{"subject": "Artificial Intelligence", "relationship": "enables", "object": "...", "source_page": 1}`), semantic facets (`is_definition`, `has_date`, `has_number`, `has_named_entity`, `has_location_cue`, `is_causal`, `is_procedural`), keywords, and important phrases.
   - Persists dynamically to both `data/knowledge_base.json` and `data/knowledge_base.db`.
3. **Inverted Index & Ranked Search (`modules/inverted_index.py`)**
   - Maps keywords and phrases to sentence posting lists with term frequency and positions.
   - Computes deterministic IDF-weighted term frequency, keyword coverage, phrase proximity, section overlap, and focus-target alignment scores.
4. **Rule-Based Question Processing & Reasoning (`modules/question_processor.py`, `modules/reasoning_engine.py`)**
   - Classifies questions (`DEFINITION`, `WHAT`, `WHO`, `WHEN`, `WHERE`, `WHY`, `HOW`, `NUMERICAL`, `LIST`, `YES_NO`).
   - Fires modular `IF-THEN` rules (`RULE-01` through `RULE-12`), performs 1-hop forward-chaining fact linking, and enforces a strict Grounding Gate to prevent unsupported answers.
5. **Grounded Answer Generation (`modules/answer_generator.py`)**
   - Outputs readable answers with verbatim supporting evidence, `<mark>` keyword highlighting, document/page/section citations, confidence score, and full rule-activation explanation.
   - Safely returns `"Sorry, the uploaded document does not contain sufficient information to answer this question."` when evidence is missing, along with related sections and suggested questions.
6. **Quantitative Evaluation (`modules/evaluator.py`)**
   - Measures **Answer Accuracy**, **Token Precision**, **Token Recall**, **F1-Score**, **Correct Answer Rate**, and **Response Time (ms)** across an 18-question benchmark (`data/sample_qa_dataset.json`) plus user-added test cases.

---

## Installation & Running Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Note: If running on a system where only `streamlit`, `pandas`, `altair`, `pdfplumber`/`pypdf` are installed, `document_processor.py` and `app.py` include built-in fallbacks for DOCX XML parsing and Altair charts so the application still runs cleanly.)*

### 2. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the URL displayed in your terminal (typically `http://localhost:8501`).

### 3. Quick Demonstration Workflow

1. On **Home Dashboard**, click **Load Sample Knowledge Base** (or upload your own `.pdf`, `.docx`, or `.txt` files).
2. Inspect extracted pages, sections, and statistics in **Document Processing**.
3. Explore S-P-O triples, semantic facets, and keyword posting lists in **Knowledge Base**.
4. Switch to **Ask Questions**, click any sample question or type your own, and expand **Rule-Based Reasoning & Explanation Trace** to inspect activated rules and candidate scoring.
5. Open **Evaluation** and click **Run Evaluation on Active KB** to view accuracy, Precision, Recall, F1-Score, latency metrics, and charts.

---

## Running Unit & Compliance Tests

```bash
python3 -m unittest discover -s tests -v
```

The test suite verifies:
- Zero prohibited NLP/RAG/LLM imports across `app.py` and `modules/`
- PDF, DOCX, and TXT extraction and abbreviation-safe sentence segmentation
- S-P-O triple extraction and JSON/SQLite persistence
- Inverted index lookup and deterministic ranking
- Question classification, rule activation, custom rule registration, and anti-hallucination abstention
- Exact token Precision/Recall/F1 math and full 18-question benchmark execution

---

## Academic Documentation

Complete academic documentation—covering all 16 sections (Problem Statement through References), traditional AI compliance justification, observed evaluation results, and an **IEEE ≤ 6-page report outline**—is available in [`docs/ACADEMIC_DOCUMENTATION.md`](docs/ACADEMIC_DOCUMENTATION.md).
