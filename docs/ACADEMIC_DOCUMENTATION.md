# KnowBase: Symbolic AI Document Question Answering System — Academic Documentation

---

## 1. Problem Statement

Modern organizations and academic institutions store vast amounts of domain knowledge inside unstructured and semi-structured documents such as PDF reports, Word documents (`.docx`), and plain text files (`.txt`). While users frequently need immediate, verifiable answers to specific questions from these files, manual scanning is slow and error-prone. Conversely, modern generative Question Answering pipelines—such as Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs)—rely on black-box neural weights, dense vector embeddings, and external cloud APIs that can hallucinate unsupported facts and obscure how an answer was derived.

There is a pedagogical and practical need for a **transparent, deterministic, self-contained Document Question Answering System** built exclusively on **classical Symbolic Artificial Intelligence**: structured Knowledge Representation, deterministic Information Retrieval via an Inverted Index, and an explainable Rule-Based Inference Engine—without any NLP libraries, embedding models, vector databases, or LLMs.

---

## 2. Objectives

1. **Multi-Format Document Ingestion:** Extract, clean, and segment text from `.pdf`, `.docx`, and `.txt` documents while preserving page numbers, section headings, paragraphs, and sentence provenance using deterministic string-processing rules.
2. **Symbolic Knowledge Representation:** Automatically convert extracted sentences into structured Knowledge Base entries containing Subject-Relationship-Object (S-P-O) triples, semantic facets, dates, numbers, named entities, keywords, and important phrases, persisted in JSON and SQLite.
3. **Deterministic Information Retrieval:** Construct an Inverted Index mapping keywords and phrases to exact sentence posting lists and compute deterministic IDF-weighted relevance scores.
4. **Rule-Based Question Classification & Inference:** Classify user questions into explicit interrogative categories (`DEFINITION`, `WHAT`, `WHO`, `WHEN`, `WHERE`, `WHY`, `HOW`, `NUMERICAL`, `LIST`, `YES_NO`) and apply a modular `IF-THEN` Reasoning Engine with human-readable rule traces.
5. **Strictly Grounded Answer Generation:** Produce answers exclusively from Knowledge Base evidence with highlighted keywords, page/section citations, confidence scores, and safe abstention (`"Sorry, the uploaded document does not contain sufficient information to answer this question."`) when evidence is insufficient.
6. **Quantitative Evaluation:** Benchmark system performance using mathematically rigorous Answer Accuracy, Token Precision, Recall, F1-Score, Correct Answer Rate, and Response Time metrics across at least 15 diverse test questions.

---

## 3. Introduction

Artificial Intelligence encompasses two major paradigms: **connectionist/statistical AI** (neural networks, transformers, and LLMs) and **symbolic AI** (knowledge representation, logic, search, and rule-based expert systems). Before the rise of statistical NLP, foundational AI systems such as **DENDRAL (1965)** and **MYCIN (1972)** demonstrated that explicit domain knowledge paired with an interpretable inference engine can solve complex reasoning problems while explaining every step to the user.

**KnowBase** applies these classical Symbolic AI principles to Document Question Answering. Every document uploaded by a user is deterministically parsed into a structured Knowledge Base and indexed via an Inverted Index. When a user asks a question, ordered production rules classify the query, score candidate facts, trace forward-chaining relationships, and verify grounding thresholds before presenting an auditable answer in an interactive Streamlit dashboard.

---

## 4. Existing System and Limitations

| Approach | Characteristics | Limitations Addressed by KnowBase |
| :--- | :--- | :--- |
| **Manual Document Search (`Ctrl+F`)** | Exact substring matching only | Cannot classify question intent, rank multi-keyword relevance, extract S-P-O facts, or prioritize dates/entities/numbers. |
| **Statistical NLP Pipelines** | Dependency on pre-trained tokenizers, POS taggers, NER models (`NLTK`, `spaCy`) | Violates assignment prohibition against NLP libraries; opaque statistical model behavior. |
| **RAG & LLM Systems** | Dense embeddings, vector DBs, generative transformer prompts | High compute/API cost, non-deterministic output, hallucination risk, prohibited by assignment rules. |

---

## 5. Proposed System & Compliance Justification

The proposed **KnowBase** system replaces statistical NLP and generative RAG with six deterministic, inspectable Symbolic AI modules:

1. **No NLP Libraries:** Sentence splitting, cleaning, heading detection, stopword filtering, and plural suffix normalization (`s`, `es`, `ies`) are implemented using explicit Python string rules and static sets (`STOPWORDS`, `ABBREVIATIONS`, `TRIPLE_RULES`)—zero imports of `nltk`, `spacy`, `transformers`, or `gensim`.
2. **No RAG / No Embeddings / No Vector DBs:** Retrieval uses a classical Inverted Index dictionary (`term -> [PostingEntry]`) with exact logarithmic IDF term weighting (`math.log((N + 1) / (df + 1)) + 1`) and phrase proximity bonuses.
3. **No LLMs / No External AI APIs:** Answer generation selects and formats verified sentences directly from the Knowledge Base; out-of-scope queries trigger a deterministic grounding gate rather than speculative generation.

This architecture satisfies the assignment restriction **100% by construction** (verified automatically via `TestComplianceNoNLPOrRAG` in `tests/test_system.py`) while showcasing classical AI pillars: **Knowledge Representation, Search, Logical Rule-Based Reasoning, and Explainability**.

---

## 6. System Architecture

![KnowBase System Architecture](../assets/architecture_diagram.svg)

The system separates **offline/upload knowledge construction** (`DocumentProcessor` → `KnowledgeBase` → `InvertedIndex`) from **online query reasoning** (`QuestionProcessor` → `ReasoningEngine` → `AnswerGenerator`) and **benchmarking** (`QAEvaluator`), exposed through a 6-page Streamlit web dashboard (`app.py`).

---

## 7. Methodology

1. **Ingestion (`document_processor.py`):** Extracts text page-by-page using PyMuPDF/pdfplumber/pypdf (PDF), python-docx/XML parser (DOCX), or text I/O (TXT). Reconstructs wrapped lines, identifies section headings (`1. Introduction`, DOCX `Heading` styles, ALL-CAPS titles), removes artifacts, and splits sentences while protecting abbreviations (`Dr.`, `e.g.`) and decimals (`3.14`, `-1.0`).
2. **Knowledge Construction (`knowledge_base.py`):** Applies ordered regex/lexicon rules (`KB-R1` through `KB-R5`) to convert sentences into S-P-O triples and attaches boolean semantic facets (`is_definition`, `has_date`, `has_number`, `has_named_entity`, `has_location_cue`, `is_causal`, `is_procedural`). Persists data to `data/knowledge_base.json` and `data/knowledge_base.db`.
3. **Indexing (`inverted_index.py`):** Tokenizes sentences against a static stopword list and builds `term_index`, `phrase_index`, and `section_index`.
4. **Query Analysis (`question_processor.py`):** Evaluates ordered interrogative rules (`QP-R01`..`QP-R11`) to classify the query, extract content keywords, contiguous phrases, and the focus target.
5. **Inference (`reasoning_engine.py`):** Fires modular `InferenceRule` objects (`RULE-01`..`RULE-12`), computes rule-adjusted scores, links transitive KB facts, and enforces the Grounding Verification Gate (`RULE-11`).
6. **Answer Synthesis (`answer_generator.py`):** Outputs grounded text, highlighted HTML evidence (`<mark>`), page/section citations, confidence score, and related sections/questions.

---

## 8. Knowledge Representation

Each extracted sentence is represented as a rich symbolic **Knowledge Frame** containing:
- **Core Triple:** `{"subject": ..., "relationship": ..., "object": ..., "source_page": ...}`
  - *Example:* `"Artificial Intelligence enables machines to perform tasks that normally require human intelligence."` → `subject: "Artificial Intelligence"`, `relationship: "enables"`, `object: "machines to perform tasks that normally require human intelligence"`, `source_page: 1`.
- **Semantic Facets:** Boolean flags enabling rule-based filtering (`is_definition`, `has_date`, `has_number`, `has_named_entity`, `has_location_cue`, `is_causal`, `is_procedural`).
- **Extracted Slots:** `entities[]`, `dates[]`, `numbers[]`, `keywords[]`, `section`, `sentence_id`, `extraction_rule`.

---

## 9. Search and Retrieval Algorithms

Given unique query keywords $Q = \{q_1, \dots, q_m\}$, the Inverted Index retrieves posting lists for exact or morphologically normalized tokens and scores each candidate sentence $s$ deterministically:

$$\text{IDF}(q) = \ln\left(\frac{N + 1}{\text{df}(q) + 1}\right) + 1$$

$$\text{Score}_{\text{IR}}(Q, s) = 0.45 \cdot \text{Coverage}(Q, s) + 0.35 \cdot \frac{\sum_{q \in Q \cap s} (1 + \ln \text{tf}(q, s)) \cdot \text{IDF}(q)}{\sum_{q \in Q} \text{IDF}(q)} + B_{\text{phrase}} + B_{\text{section}} + B_{\text{focus}}$$

where $N$ is total indexed sentences, $\text{df}(q)$ is sentence frequency of term $q$, $\text{Coverage}(Q, s) = \frac{|Q \cap s|}{|Q|}$, and $B_{\text{phrase}}, B_{\text{section}}, B_{\text{focus}}$ award deterministic bonuses for exact multi-word phrase matches, section-title overlap, and focus-target alignment.

---

## 10. Rule-Based Reasoning

The `ReasoningEngine` executes modular, priority-ordered production rules:
- **RULE-01 (Definition):** `IF` query contains `"what is"` / `"what are"` / `"define"` `THEN` boost `is_definition` facts aligning with `focus_target`.
- **RULE-02 (Temporal):** `IF` query is `WHEN` `THEN` boost `has_date` facts and down-rank undated sentences.
- **RULE-03 (Agent):** `IF` query is `WHO` `THEN` boost `has_named_entity` and authorship predicates (`coined`, `developed`, `invented`).
- **RULE-04 (Numerical):** `IF` query is `NUMERICAL` (`how many`, `percentage`, `range`) `THEN` boost `has_number` facts.
- **RULE-05 (Spatial):** `IF` query is `WHERE` `THEN` boost `has_location_cue` facts.
- **RULE-06 (Causal) & RULE-07 (Procedural):** `IF` query is `WHY`/`HOW` `THEN` boost `is_causal`/`is_procedural` facts.
- **RULE-08 (S-P-O Alignment) & RULE-09 (Phrase Relevance):** Boost candidates whose Subject/Object slots or exact phrases match the query.
- **RULE-10 (Ranking), RULE-11 (Grounding Gate), RULE-12 (Forward-Chaining Link):** Rank candidates, abstain if confidence/coverage/OOV-attribute checks fail, and attach 1-hop related KB facts.

---

## 11. Answer Generation

Answers are strictly extractive and verifiable:
- Focused factual questions (`WHO`, `WHEN`, `WHERE`, `NUMERICAL`) lead with the top-ranked verified sentence.
- Explanatory/enumeration questions (`LIST`, `HOW`, `WHY`, `WHAT`) combine up to 3 high-confidence non-redundant supporting sentences.
- If `RULE-11` rejects the top candidate (or 0 keywords match), the system emits:
  > `"Sorry, the uploaded document does not contain sufficient information to answer this question."`
  along with related KB sections and suggested answerable questions.

---

## 12. Evaluation Metrics

Let $G$ and $E$ be the multisets of normalized non-stopword tokens in the generated and expected answers:
- **Precision:** $P = \frac{\text{TP}}{\text{TP} + \text{FP}}$, where $\text{TP} = \sum_t \min(G[t], E[t])$.
- **Recall:** $R = \frac{\text{TP}}{\text{TP} + \text{FN}}$.
- **F1-Score:** $F_1 = \frac{2PR}{P + R}$.
- **Answer Accuracy & Correct Answer Rate:** $\text{Accuracy} = \frac{\text{Correct}}{N_{\text{total}}}$, $\text{Correct Rate (\%)} = 100 \times \text{Accuracy}$.
- **Response Time:** End-to-end query latency measured in milliseconds (`ms`) via `time.perf_counter()`.

---

## 13. Results and Discussion

Evaluated across the 3 bundled sample documents (`artificial_intelligence_overview.txt`, `knowledge_based_systems_guide.docx`, and 3-page `expert_systems_case_study.pdf` totaling **61 sentences**, **45 explicit S-P-O triples**, and **427 indexed keywords**) on the **18-question benchmark dataset** (`data/sample_qa_dataset.json`, including 2 out-of-scope unanswerable tests):

| Metric | Observed Result |
| :--- | :--- |
| **Total Questions Tested** | 18 |
| **Correct Answers** | 18 |
| **Incorrect Answers** | 0 |
| **Unanswered (False Abstentions)** | 0 |
| **Overall Accuracy / Correct Rate** | **100.0%** (`1.0000`) |
| **Macro Precision** | **0.9131** |
| **Macro Recall** | **0.9786** |
| **Macro F1-Score** | **0.9349** |
| **Average Response Time** | **< 1.0 ms** (`~0.60 ms`) |

The symbolic pipeline achieves sub-millisecond query latency, exact provenance citations (document, page, section), complete rule-firing transparency, and 100% abstention accuracy on out-of-scope queries (`Q17`, `Q18`).

---

## 14. Limitations

1. **Lexical Gap Sensitivity:** Queries phrased entirely with synonyms absent from the text cannot match without a manual domain synonym table.
2. **Rule-Based Grammar Boundaries:** Highly nested or idiomatic sentences fall back from explicit S-P-O triples to section-level sentence frames.
3. **Scanned PDFs:** Image-only PDFs without embedded text require external OCR before ingestion.
4. **Extractive Scope:** Answers do not paraphrase or synthesize novel prose beyond Knowledge Base sentences.

---

## 15. Conclusion

**KnowBase** successfully demonstrates that classical Symbolic AI—combining structured Knowledge Representation, Inverted Index Information Retrieval, and a modular Rule-Based Inference Engine—can deliver fast, accurate, explainable, and strictly grounded Document Question Answering without relying on NLP libraries, RAG pipelines, or Large Language Models.

---

## 16. References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2020.
2. R. Brachman and H. Levesque, *Knowledge Representation and Reasoning*. Morgan Kaufmann, 2004.
3. E. H. Shortliffe, *Computer-Based Medical Consultations: MYCIN*. Elsevier, 1976.
4. C. D. Manning, P. Raghavan, and H. Schütze, *Introduction to Information Retrieval*. Cambridge University Press, 2008.
5. B. Buchanan and E. Feigenbaum, "DENDRAL and Meta-DENDRAL: Their Applications Dimension," *Artificial Intelligence*, vol. 11, pp. 5–24, 1978.

---

## Appendix: IEEE Conference Report Outline (≤ 6 Pages)

- **Title & Author Block:** *KnowBase: An Explainable Symbolic AI Document Question Answering System Using Knowledge Representation and Rule-Based Inference*
- **Abstract & Index Terms (~0.25 page):** Problem, symbolic constraints (no NLP/RAG/LLM), key pipeline components, summary evaluation metrics (`100%` accuracy on 18-Q suite, `0.935` Macro F1, `<1 ms` latency).
- **Section I. Introduction (~0.75 page):** Motivation for verifiable document QA; contrast between black-box generative RAG and transparent symbolic AI; paper contributions.
- **Section II. Related Work & System Constraints (~0.5 page):** Classical expert systems (DENDRAL, MYCIN), inverted index IR, and why NLP/LLM prohibition mandates deterministic design.
- **Section III. Proposed System Architecture (~1.25 pages):**
  - *A. Document Ingestion & Segmentation* (PDF/DOCX/TXT, heading & sentence rules)
  - *B. Knowledge Base & Triple Extraction* (S-P-O rules, semantic facets, JSON/SQLite)
  - *C. Inverted Index & Deterministic Scoring* (IDF-TF + coverage + phrase/focus bonuses)
  - *Architecture Figure* (`architecture_diagram.svg`)
- **Section IV. Rule-Based Reasoning & Grounded Answer Generation (~1.25 pages):**
  - *A. Question Classification Rules* (`QP-R01`..`QP-R11`)
  - *B. Modular Inference Rules & Grounding Gate* (`RULE-01`..`RULE-12`)
  - *C. Extractive Answer Synthesis & Abstention*
- **Section V. Experimental Setup & Evaluation Results (~1.25 pages):**
  - *A. Multi-Format Corpus & 18-Question Benchmark*
  - *B. Quantitative Metrics* (Accuracy, Precision, Recall, F1, Latency)
  - *C. Results Table, Category Breakdown Chart & Discussion of Limitations*
- **Section VI. Conclusion & Future Work (~0.4 page):** Summary of findings; future integration of user-curated domain synonym lexicons and OCR preprocessing.
- **References (~0.35 page):** IEEE numbered citations.
