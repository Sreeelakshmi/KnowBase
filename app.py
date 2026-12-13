"""
KnowBase: A workspace for everything you know.

Minimalist, editorial Knowledge Management and Symbolic AI Document Question Answering
application inspired by Linear, Notion, and modern research workspaces.
Connected strictly to deterministic Symbolic AI modules (zero NLP, zero RAG, zero LLMs).
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

try:
    import plotly.express as px  # type: ignore
    import plotly.graph_objects as go  # type: ignore
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import networkx as nx  # type: ignore
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

from modules.answer_generator import AnswerGenerator, GeneratedAnswer
from modules.document_processor import DocumentProcessingError, DocumentProcessor, ProcessedDocument
from modules.evaluator import EvaluationCase, QAEvaluator
from modules.inverted_index import InvertedIndex
from modules.knowledge_base import KnowledgeBase
from modules.question_processor import QuestionProcessor
from modules.reasoning_engine import ReasoningEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_documents")
KB_JSON_PATH = os.path.join(DATA_DIR, "knowledge_base.json")
KB_DB_PATH = os.path.join(DATA_DIR, "knowledge_base.db")
SAMPLE_DATASET_PATH = os.path.join(DATA_DIR, "sample_qa_dataset.json")
EVAL_REPORT_PATH = os.path.join(DATA_DIR, "evaluation_results.json")

NAV_ITEMS: List[Tuple[str, str]] = [
    ("Dashboard", ":material/space_dashboard:"),
    ("Documents", ":material/description:"),
    ("Knowledge Base", ":material/database:"),
    ("Ask KnowBase", ":material/chat_bubble_outline:"),
    ("Evaluation Lab", ":material/analytics:"),
    ("About", ":material/info:"),
]
PAGE_KEYS = [item[0] for item in NAV_ITEMS]


# ----------------------------------------------------------------------
# Page Config & Editorial Design System
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="KnowBase — A workspace for everything you know.",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_editorial_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

        :root {
            --bg-main: #F7F6F2;
            --bg-card: #FFFFFF;
            --bg-subtle: #F1F0EB;
            --text-primary: #252B27;
            --text-muted: #858982;
            --accent-sage: #71816B;
            --accent-sage-hover: #5E6D59;
            --accent-sage-tint: #EEF1EC;
            --border-soft: #E8E8E2;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
        }

        h1, h2, h3, h4 {
            font-family: 'DM Sans', 'Inter', sans-serif !important;
            color: var(--text-primary) !important;
            letter-spacing: -0.02em;
        }
        h1 {
            font-size: 1.55rem !important;
            font-weight: 600 !important;
            margin-bottom: 0.25rem !important;
        }
        h2 {
            font-size: 1.12rem !important;
            font-weight: 600 !important;
        }
        h3 {
            font-size: 0.96rem !important;
            font-weight: 600 !important;
        }

        /* Warm Off-White Canvas */
        .stApp {
            background-color: var(--bg-main);
            color: var(--text-primary);
        }
        [data-testid="stHeader"] {
            background-color: transparent;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        /* Narrow Clean Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--bg-card);
            border-right: 1px solid var(--border-soft);
            min-width: 228px;
            max-width: 248px;
        }
        [data-testid="stSidebar"] .stButton > button {
            border-radius: 6px;
            justify-content: flex-start;
            font-size: 0.86rem;
            font-weight: 500;
            padding: 0.44rem 0.72rem;
            border: 1px solid transparent;
            box-shadow: none;
            transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: transparent;
            color: var(--text-muted);
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: var(--bg-main);
            color: var(--text-primary);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: var(--accent-sage-tint);
            color: var(--text-primary);
            border-color: var(--border-soft);
            border-left: 3px solid var(--accent-sage);
            font-weight: 600;
        }

        /* Consistent Buttons */
        .stButton > button[kind="primary"] {
            background-color: var(--accent-sage);
            color: #FFFFFF;
            border: 1px solid var(--accent-sage);
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 500;
            box-shadow: none;
            transition: background-color 0.14s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: var(--accent-sage-hover);
            border-color: var(--accent-sage-hover);
        }
        .stButton > button[kind="secondary"] {
            background-color: var(--bg-card);
            color: var(--text-primary);
            border: 1px solid var(--border-soft);
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 500;
            box-shadow: none;
            transition: background-color 0.14s ease, border-color 0.14s ease;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: var(--bg-subtle);
            border-color: #D5D5CE;
        }

        /* Compact Metric Cards */
        [data-testid="stMetric"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 8px;
            padding: 0.78rem 0.95rem;
        }
        [data-testid="stMetricLabel"] {
            color: var(--text-muted) !important;
            font-size: 0.74rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--text-primary) !important;
            font-family: 'DM Sans', sans-serif !important;
            font-size: 1.35rem !important;
            font-weight: 600 !important;
        }

        /* Minimal Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.25rem;
            background: transparent;
            border-bottom: 1px solid var(--border-soft);
            padding-bottom: 0;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            color: var(--text-muted);
            font-size: 0.86rem;
            font-weight: 500;
            padding: 0.48rem 0.85rem;
            border-bottom: 2px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            color: var(--text-primary) !important;
            font-weight: 600 !important;
            border-bottom: 2px solid var(--accent-sage) !important;
        }

        /* File Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--bg-card);
            border: 1px dashed #D3D4CC;
            border-radius: 8px;
            padding: 1.15rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--accent-sage);
            background-color: #FAF9F6;
        }

        /* Editorial Surfaces */
        .kb-page-head {
            border-bottom: 1px solid var(--border-soft);
            padding-bottom: 0.85rem;
            margin-bottom: 1.2rem;
        }
        .kb-page-sub {
            color: var(--text-muted);
            font-size: 0.9rem;
            margin-top: 0.2rem;
            line-height: 1.5;
        }
        .kb-surface {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.6rem;
            transition: border-color 0.14s ease;
        }
        .kb-surface:hover {
            border-color: #D2D3CB;
        }
        .kb-doc-row {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 8px;
            padding: 0.78rem 1rem;
            margin-bottom: 0.45rem;
            transition: border-color 0.14s ease;
        }
        .kb-doc-row:hover {
            border-color: var(--accent-sage);
        }
        .kb-doc-title {
            font-family: 'DM Sans', sans-serif;
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--text-primary);
        }
        .kb-doc-meta {
            font-size: 0.79rem;
            color: var(--text-muted);
            margin-top: 0.18rem;
        }

        /* Minimal Pills & Tags */
        .kb-tag {
            display: inline-block;
            padding: 0.12rem 0.48rem;
            border-radius: 4px;
            font-size: 0.71rem;
            font-weight: 600;
            border: 1px solid var(--border-soft);
            background-color: var(--bg-main);
            color: var(--text-muted);
            margin-right: 0.3rem;
        }
        .kb-tag-sage {
            background-color: var(--accent-sage-tint);
            color: #485643;
            border-color: #D7DED3;
        }

        /* Research Q&A Typography (No AI Avatar) */
        .kb-qa-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 8px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .kb-qa-question {
            display: flex;
            align-items: flex-start;
            gap: 0.65rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-soft);
            margin-bottom: 0.8rem;
        }
        .kb-user-badge {
            flex-shrink: 0;
            width: 24px;
            height: 24px;
            border-radius: 4px;
            background-color: var(--bg-subtle);
            border: 1px solid var(--border-soft);
            color: var(--text-primary);
            font-size: 0.72rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-top: 1px;
        }
        .kb-q-text {
            font-family: 'DM Sans', sans-serif;
            font-size: 0.96rem;
            font-weight: 600;
            color: var(--text-primary);
            line-height: 1.45;
        }
        .kb-a-text {
            font-size: 0.92rem;
            line-height: 1.65;
            color: var(--text-primary);
            margin-bottom: 0.65rem;
        }
        .kb-citation-line {
            font-size: 0.78rem;
            color: var(--text-muted);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.4rem;
        }
        .kb-evidence-quote {
            background-color: var(--bg-main);
            border-left: 2px solid var(--accent-sage);
            border-radius: 0 6px 6px 0;
            padding: 0.7rem 0.9rem;
            font-size: 0.85rem;
            line-height: 1.6;
            color: var(--text-primary);
            margin: 0.4rem 0 0.6rem 0;
        }
        mark.kb-highlight {
            background-color: #E3E9DF;
            color: #252B27;
            padding: 0.04rem 0.25rem;
            border-radius: 3px;
            font-weight: 600;
        }

        /* Clean Empty State */
        .kb-empty {
            background-color: var(--bg-card);
            border: 1px dashed #D7D7CF;
            border-radius: 8px;
            padding: 1.75rem 1.25rem;
            text-align: center;
            color: var(--text-muted);
            margin: 0.5rem 0;
        }
        .kb-empty-title {
            font-family: 'DM Sans', sans-serif;
            color: var(--text-primary);
            font-size: 0.94rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .kb-empty-sub {
            font-size: 0.83rem;
            color: var(--text-muted);
            max-width: 460px;
            margin: 0 auto;
        }

        /* Responsive Stacking */
        @media (max-width: 960px) {
            .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.65rem !important;
            }
            [data-testid="stHorizontalBlock"] > div {
                min-width: min(100%, 300px) !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Session State & Backend Integration
# ----------------------------------------------------------------------

def init_session_state() -> None:
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"
    if "processed_docs" not in st.session_state:
        st.session_state.processed_docs = {}
    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBase()
    if "inverted_index" not in st.session_state:
        st.session_state.inverted_index = InvertedIndex.build_from_kb(st.session_state.kb)
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "activity_log" not in st.session_state:
        st.session_state.activity_log = []
    if "eval_cases" not in st.session_state:
        st.session_state.eval_cases = (
            QAEvaluator.load_dataset(SAMPLE_DATASET_PATH)
            if os.path.exists(SAMPLE_DATASET_PATH)
            else []
        )
    if "eval_report" not in st.session_state:
        st.session_state.eval_report = None
    if "processing_log" not in st.session_state:
        st.session_state.processing_log = []
    if "show_file_viewer" not in st.session_state:
        st.session_state.show_file_viewer = True
    if "show_knowledge_graph" not in st.session_state:
        st.session_state.show_knowledge_graph = False


def record_activity(action: str, detail: str) -> None:
    stamp = datetime.now().strftime("%H:%M")
    st.session_state.activity_log.insert(0, {"time": stamp, "action": action, "detail": detail})
    st.session_state.activity_log = st.session_state.activity_log[:20]


def sync_kb_and_index(persist: bool = True) -> None:
    kb: KnowledgeBase = st.session_state.kb
    st.session_state.inverted_index = InvertedIndex.build_from_kb(kb)
    if persist and kb.documents:
        kb.save_json(KB_JSON_PATH)
        kb.save_sqlite(KB_DB_PATH)


def navigate_to(page_name: str) -> None:
    if page_name in PAGE_KEYS:
        st.session_state.current_page = page_name
        st.rerun()


def ingest_uploaded_files(uploaded_files: List[Any], show_progress: bool = True) -> int:
    dp = DocumentProcessor()
    kb: KnowledgeBase = st.session_state.kb
    added = 0
    logs: List[str] = []

    prog = st.progress(0, text="Validating uploaded files...") if show_progress else None
    total = max(1, len(uploaded_files))

    for i, uf in enumerate(uploaded_files):
        step_pct = int((i / total) * 75) + 10
        if prog:
            prog.progress(step_pct, text=f"Extracting text from {uf.name}...")
        try:
            proc_doc = dp.process_file(uf, filename=uf.name)
            st.session_state.processed_docs[proc_doc.doc_id] = proc_doc
            kb.add_document(proc_doc)
            added += 1
            logs.append(
                f"Indexed {proc_doc.doc_name} ({proc_doc.file_type}) — "
                f"{proc_doc.stats['total_pages']} page(s), {proc_doc.stats['total_sentences']} sentences"
            )
            record_activity("Indexed document", f"{proc_doc.doc_name} ({proc_doc.stats['total_sentences']} sentences)")
        except DocumentProcessingError as exc:
            st.error(f"Error processing '{uf.name}': {exc}")
            logs.append(f"Error: {uf.name} — {exc}")

    if added > 0:
        if prog:
            prog.progress(92, text="Updating Knowledge Base and Inverted Index...")
        sync_kb_and_index(persist=True)
        if prog:
            prog.progress(100, text="Completed.")
        st.toast(f"Added {added} document(s) to KnowBase.", icon="✅")
    elif prog:
        prog.empty()

    st.session_state.processing_log = logs
    return added


def load_sample_documents() -> int:
    dp = DocumentProcessor()
    kb: KnowledgeBase = st.session_state.kb
    sample_files = [
        "artificial_intelligence_overview.txt",
        "knowledge_based_systems_guide.docx",
        "expert_systems_case_study.pdf",
    ]
    loaded = 0
    logs: List[str] = []
    for fname in sample_files:
        fpath = os.path.join(SAMPLE_DIR, fname)
        if not os.path.exists(fpath):
            continue
        try:
            proc_doc = dp.process_file(fpath)
            st.session_state.processed_docs[proc_doc.doc_id] = proc_doc
            kb.add_document(proc_doc)
            loaded += 1
            logs.append(
                f"Indexed {proc_doc.doc_name} ({proc_doc.file_type}) — "
                f"{proc_doc.stats['total_pages']} page(s), {proc_doc.stats['total_sentences']} sentences"
            )
            record_activity("Loaded sample", f"{proc_doc.doc_name} ({proc_doc.file_type})")
        except DocumentProcessingError as exc:
            logs.append(f"Error: {fname} — {exc}")

    if loaded > 0:
        sync_kb_and_index(persist=True)
        st.toast(f"Loaded {loaded} sample documents.", icon="✅")
    st.session_state.processing_log = logs
    return loaded


def run_qa_query(
    question: str,
    doc_filter: Optional[str] = None,
    min_confidence: float = 0.34,
) -> GeneratedAnswer:
    qp = QuestionProcessor()
    re_engine = ReasoningEngine(min_confidence=min_confidence)
    ag = AnswerGenerator()

    pq = qp.process(question)
    rr = re_engine.reason(
        pq,
        st.session_state.inverted_index,
        st.session_state.kb,
        doc_filter=doc_filter,
        min_confidence_override=min_confidence,
    )
    ans = ag.generate(rr, st.session_state.kb)
    st.session_state.qa_history.append(ans.to_dict())
    record_activity("Asked question", question[:65] + ("..." if len(question) > 65 else ""))
    return ans


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kb-page-head">
            <h1>{title}</h1>
            <div class="kb-page-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Confirmation Dialogs
# ----------------------------------------------------------------------

@st.dialog("Reset Workspace")
def confirm_reset_kb_dialog() -> None:
    st.write("Remove all uploaded documents, Knowledge Base entries, and conversation history?")
    c1, c2 = st.columns(2)
    if c1.button("Confirm Reset", type="primary", use_container_width=True):
        st.session_state.processed_docs = {}
        st.session_state.kb.clear()
        st.session_state.inverted_index = InvertedIndex.build_from_kb(st.session_state.kb)
        st.session_state.qa_history = []
        st.session_state.eval_report = None
        record_activity("Reset workspace", "Cleared all documents and facts")
        st.toast("Workspace cleared.", icon="✅")
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


@st.dialog("Clear Conversation")
def confirm_clear_chat_dialog() -> None:
    st.write("Delete all questions and answers from the current Ask KnowBase session?")
    c1, c2 = st.columns(2)
    if c1.button("Delete Conversation", type="primary", use_container_width=True):
        st.session_state.qa_history = []
        record_activity("Cleared conversation", "Removed Q&A thread")
        st.toast("Conversation cleared.", icon="✅")
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


@st.dialog("Remove Document")
def confirm_remove_doc_dialog(doc_id: str, doc_name: str) -> None:
    st.write(f"Remove **{doc_name}** from KnowBase and rebuild the Inverted Index?")
    c1, c2 = st.columns(2)
    if c1.button("Remove", type="primary", use_container_width=True):
        st.session_state.processed_docs.pop(doc_id, None)
        st.session_state.kb.remove_document(doc_id)
        sync_kb_and_index(persist=True)
        record_activity("Removed document", doc_name)
        st.toast(f"Removed '{doc_name}'.", icon="✅")
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


# ----------------------------------------------------------------------
# Minimal Charts & Optional Knowledge Graph
# ----------------------------------------------------------------------

def render_minimal_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    color_col: Optional[str] = None,
    horizontal: bool = False,
) -> None:
    if df.empty:
        st.info("No data available.")
        return

    sage_palette = ["#71816B", "#252B27", "#A4B09E", "#858982", "#C79A6B"]

    if HAS_PLOTLY:
        if horizontal:
            fig = px.bar(
                df, x=y_col, y=x_col, color=color_col, orientation="h",
                title=title, template="plotly_white", color_discrete_sequence=sage_palette,
            )
        else:
            fig = px.bar(
                df, x=x_col, y=y_col, color=color_col,
                title=title, template="plotly_white", barmode="group",
                color_discrete_sequence=sage_palette,
            )
        fig.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", color="#252B27", size=12),
            margin=dict(l=12, r=12, t=38, b=12),
            height=290,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        if horizontal:
            chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X(f"{y_col}:Q", title=y_col),
                y=alt.Y(f"{x_col}:N", sort="-x", title=None),
                color=(
                    alt.Color(f"{color_col}:N", scale=alt.Scale(range=sage_palette))
                    if color_col
                    else alt.value("#71816B")
                ),
                tooltip=list(df.columns),
            )
        else:
            chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X(f"{x_col}:N", title=x_col, axis=alt.Axis(labelAngle=-20)),
                y=alt.Y(f"{y_col}:Q", title=y_col),
                color=(
                    alt.Color(f"{color_col}:N", scale=alt.Scale(range=sage_palette))
                    if color_col
                    else alt.value("#71816B")
                ),
                tooltip=list(df.columns),
            )
        configured = (
            chart.properties(title=title, height=285)
            .configure(background="#FFFFFF")
            .configure_axis(gridColor="#ECECE6", labelColor="#858982", titleColor="#252B27")
            .configure_title(color="#252B27", font="DM Sans", fontSize=13, anchor="start")
            .configure_legend(labelColor="#252B27", titleColor="#252B27")
            .configure_view(stroke="#E8E8E2")
        )
        st.altair_chart(configured, use_container_width=True)


def render_knowledge_graph(kb: KnowledgeBase, max_triples: int = 24, doc_filter: str = "All Documents") -> None:
    triples = [
        f for f in kb.facts
        if f.facets.get("has_explicit_triple")
        and (doc_filter == "All Documents" or f.doc_name == doc_filter)
    ][:max_triples]

    if not triples:
        st.info("No explicit Subject-Relationship-Object triples available for the current filter.")
        return

    def short_lbl(txt: str, limit: int = 24) -> str:
        t = txt.strip()
        return t if len(t) <= limit else t[: limit - 3] + "..."

    edges_raw: List[Tuple[str, str, str, int, str]] = []
    nodes_meta: Dict[str, Dict[str, Any]] = {}
    for f in triples:
        s_lbl = short_lbl(f.subject, 24)
        o_lbl = short_lbl(f.object, 26)
        edges_raw.append((s_lbl, o_lbl, f.relationship, f.source_page, f.doc_name))
        nodes_meta.setdefault(s_lbl, {"role": "Subject", "full": f.subject, "degree": 0})
        nodes_meta.setdefault(o_lbl, {"role": "Object", "full": f.object, "degree": 0})
        nodes_meta[s_lbl]["degree"] += 1
        nodes_meta[o_lbl]["degree"] += 1

    pos: Dict[str, Tuple[float, float]] = {}
    if HAS_NETWORKX:
        g = nx.DiGraph()
        for n in nodes_meta:
            g.add_node(n)
        for s, o, rel, _, _ in edges_raw:
            g.add_edge(s, o, label=rel)
        pos = nx.spring_layout(g, k=1.45, iterations=60, seed=42)
    else:
        node_names = list(nodes_meta.keys())
        total_n = max(1, len(node_names))
        for idx, name in enumerate(node_names):
            angle = (2.0 * math.pi * idx) / total_n
            pos[name] = (math.cos(angle), math.sin(angle))

    nodes_df = pd.DataFrame([
        {
            "node": n,
            "full_text": meta["full"],
            "role": meta["role"],
            "degree": meta["degree"],
            "x": float(pos[n][0]),
            "y": float(pos[n][1]),
        }
        for n, meta in nodes_meta.items()
    ])
    edge_rows = []
    for eid, (s, o, rel, pg, docn) in enumerate(edges_raw):
        x0, y0 = pos[s]
        x1, y1 = pos[o]
        edge_rows.append({"edge_id": eid, "x": float(x0), "y": float(y0), "relation": f"{s} --({rel})--> {o}", "page": pg, "doc": docn})
        edge_rows.append({"edge_id": eid, "x": float(x1), "y": float(y1), "relation": f"{s} --({rel})--> {o}", "page": pg, "doc": docn})
    edges_df = pd.DataFrame(edge_rows)

    if HAS_PLOTLY:
        fig = go.Figure()
        for eid in edges_df["edge_id"].unique():
            sub = edges_df[edges_df["edge_id"] == eid]
            fig.add_trace(
                go.Scatter(
                    x=sub["x"], y=sub["y"], mode="lines",
                    line=dict(width=1.1, color="#D4D5CE"),
                    hoverinfo="text", text=sub["relation"].iloc[0], showlegend=False,
                )
            )
        for role, col in [("Subject", "#71816B"), ("Object", "#252B27")]:
            sub_n = nodes_df[nodes_df["role"] == role]
            if not sub_n.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sub_n["x"], y=sub_n["y"], mode="markers+text", name=role,
                        text=sub_n["node"], textposition="top center",
                        marker=dict(size=9 + sub_n["degree"] * 3, color=col, line=dict(width=1, color="#FFFFFF")),
                        hovertext=sub_n["full_text"], hoverinfo="text",
                    )
                )
        fig.update_layout(
            title=f"Knowledge Graph ({len(triples)} S-P-O relationships)",
            template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            height=420, margin=dict(l=10, r=10, t=38, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        edge_layer = (
            alt.Chart(edges_df)
            .mark_line(color="#C9CBC3", opacity=0.7, strokeWidth=1.2)
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                detail="edge_id:N",
                tooltip=["relation:N", "doc:N", "page:Q"],
            )
        )
        node_layer = (
            alt.Chart(nodes_df)
            .mark_circle(opacity=0.92, stroke="#FFFFFF", strokeWidth=1.2)
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                size=alt.Size("degree:Q", scale=alt.Scale(range=[110, 420]), legend=None),
                color=alt.Color(
                    "role:N",
                    scale=alt.Scale(domain=["Subject", "Object"], range=["#71816B", "#252B27"]),
                    legend=alt.Legend(title="Node Role"),
                ),
                tooltip=["full_text:N", "role:N", "degree:Q"],
            )
        )
        text_layer = (
            alt.Chart(nodes_df)
            .mark_text(dy=-12, fontSize=11, font="Inter")
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                text="node:N",
                color=alt.value("#252B27"),
            )
        )
        graph = (
            (edge_layer + node_layer + text_layer)
            .properties(title=f"Knowledge Graph ({len(triples)} S-P-O relationships)", height=420)
            .configure(background="#FFFFFF")
            .configure_view(stroke="#E8E8E2")
            .configure_title(color="#252B27", font="DM Sans", fontSize=13, anchor="start")
            .configure_legend(labelColor="#252B27", titleColor="#252B27")
            .interactive()
        )
        st.altair_chart(graph, use_container_width=True)


# ----------------------------------------------------------------------
# Clean Narrow Sidebar
# ----------------------------------------------------------------------

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:0.6rem;padding:0.2rem 0 0.55rem 0;">
                <div style="width:28px;height:28px;border-radius:6px;background:#252B27;
                    color:#F7F6F2;display:flex;align-items:center;justify-content:center;
                    font-family:'DM Sans',sans-serif;font-weight:700;font-size:0.78rem;letter-spacing:-0.03em;">
                    KB
                </div>
                <div>
                    <div style="font-family:'DM Sans',sans-serif;font-weight:700;font-size:1.0rem;color:#252B27;line-height:1.1;">KnowBase</div>
                    <div style="font-size:0.71rem;color:#858982;">Symbolic AI Workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        for key, icon_name in NAV_ITEMS:
            is_active = st.session_state.current_page == key
            if st.button(
                key,
                key=f"nav_{key}",
                icon=icon_name,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state.current_page = key
                    st.rerun()

        st.divider()
        kb_stats = st.session_state.kb.get_statistics()
        idx_stats = st.session_state.inverted_index.get_statistics()
        st.caption("WORKSPACE")
        st.markdown(
            f"""
            <div style="font-size:0.8rem;color:#252B27;line-height:1.75;margin-bottom:0.6rem;">
                <div style="display:flex;justify-content:space-between;"><span style="color:#858982;">Documents</span><b>{kb_stats['total_documents']}</b></div>
                <div style="display:flex;justify-content:space-between;"><span style="color:#858982;">Facts</span><b>{kb_stats['total_facts']}</b></div>
                <div style="display:flex;justify-content:space-between;"><span style="color:#858982;">Index terms</span><b>{idx_stats['vocabulary_size']}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if kb_stats["total_documents"] > 0:
            if st.button("Reset workspace", icon=":material/restart_alt:", key="sidebar_reset_kb", use_container_width=True):
                confirm_reset_kb_dialog()
        else:
            if st.button("Load sample files", icon=":material/folder_open:", key="sidebar_load_sample", type="primary", use_container_width=True):
                load_sample_documents()
                st.rerun()

        st.caption("Deterministic Symbolic AI · No NLP · No RAG")

    return st.session_state.current_page


# ----------------------------------------------------------------------
# Page 1: Dashboard
# ----------------------------------------------------------------------

def render_dashboard_page() -> None:
    render_page_header(
        "A workspace for everything you know.",
        "Upload documents to extract structured facts, inspect the Knowledge Base, and ask verifiable questions using symbolic reasoning.",
    )

    kb: KnowledgeBase = st.session_state.kb
    docs: Dict[str, ProcessedDocument] = st.session_state.processed_docs
    kb_stats = kb.get_statistics()
    idx_stats = st.session_state.inverted_index.get_statistics()
    total_words = sum(d.stats["total_words"] for d in docs.values())

    # Compact Statistics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", kb_stats["total_documents"])
    m2.metric("Extracted Sentences", kb_stats["total_sentences"])
    m3.metric("S-P-O Triples", kb_stats["explicit_spo_triples"])
    m4.metric("Indexed Words / Terms", f"{total_words} / {idx_stats['vocabulary_size']}")

    st.write("")
    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    with left_col:
        # Simple Document Upload Area
        st.subheader("Add Documents")
        uploaded = st.file_uploader(
            "Upload PDF, DOCX, or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="dash_uploader",
        )
        u_col1, u_col2 = st.columns([1.2, 1.0])
        if uploaded:
            if u_col1.button("Process uploaded files", icon=":material/upload_file:", type="primary", use_container_width=True):
                ingest_uploaded_files(uploaded, show_progress=True)
                st.rerun()
        else:
            if u_col1.button("Load sample documents", icon=":material/folder_open:", type="secondary", use_container_width=True, key="dash_load_samples"):
                load_sample_documents()
                st.rerun()
        if u_col2.button("Ask KnowBase", icon=":material/chat_bubble_outline:", use_container_width=True, key="dash_ask_btn"):
            navigate_to("Ask KnowBase")

        st.divider()

        # Recently Opened / Ingested Documents
        st.subheader("Recently Opened Documents")
        if not docs:
            st.markdown(
                """
                <div class="kb-empty">
                    <div class="kb-empty-title">No documents in your workspace</div>
                    <div class="kb-empty-sub">Upload a PDF, DOCX, or TXT document above or load the three sample documents to get started.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for doc_id, doc in list(docs.items()):
                st.markdown(
                    f"""
                    <div class="kb-doc-row">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                            <div class="kb-doc-title">{doc.doc_name}</div>
                            <span class="kb-tag kb-tag-sage">{doc.file_type}</span>
                        </div>
                        <div class="kb-doc-meta">
                            {doc.stats['total_pages']} page(s) · {doc.stats['total_sections']} sections ·
                            {doc.stats['total_sentences']} sentences · {doc.stats['total_words']} words
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                b1, b2, _ = st.columns([0.85, 0.85, 2.4])
                if b1.button("Open", key=f"dash_open_{doc_id}"):
                    st.session_state.selected_doc_preview = doc.doc_name
                    navigate_to("Documents")
                if b2.button("Query", key=f"dash_query_{doc_id}"):
                    st.session_state.ask_doc_scope = doc.doc_name
                    navigate_to("Ask KnowBase")

    with right_col:
        st.subheader("Recent Activity")
        if not st.session_state.activity_log:
            st.markdown(
                """
                <div class="kb-empty">
                    <div class="kb-empty-title">No activity recorded yet</div>
                    <div class="kb-empty-sub">Document uploads, queries, and evaluations performed in this session will appear here.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for act in st.session_state.activity_log[:8]:
                st.markdown(
                    f"""
                    <div class="kb-surface" style="padding:0.65rem 0.85rem;margin-bottom:0.45rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-size:0.83rem;font-weight:600;color:#252B27;">{act['action']}</span>
                            <span style="font-size:0.74rem;color:#858982;">{act['time']}</span>
                        </div>
                        <div style="font-size:0.79rem;color:#858982;margin-top:0.15rem;">{act['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ----------------------------------------------------------------------
# Page 2: Documents (Minimal File Browser)
# ----------------------------------------------------------------------

def render_documents_page() -> None:
    render_page_header(
        "Documents",
        "Manage uploaded files, inspect processing status, search across documents, and preview extracted text.",
    )

    with st.expander("Upload new documents (.pdf, .docx, .txt)", expanded=(len(st.session_state.processed_docs) == 0)):
        u1, u2 = st.columns([2.2, 1.0])
        with u1:
            uploaded = st.file_uploader(
                "Drop PDF, DOCX, or TXT files",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
                key="docs_uploader",
            )
            if uploaded:
                val_rows = []
                valid_files = []
                for uf in uploaded:
                    ext = os.path.splitext(uf.name)[1].lower()
                    sz = getattr(uf, "size", 0) or 0
                    ok = ext in DocumentProcessor.SUPPORTED_EXTENSIONS and sz > 0
                    if ok:
                        valid_files.append(uf)
                    val_rows.append({
                        "Filename": uf.name,
                        "Format": ext.lstrip(".").upper(),
                        "Size (KB)": round(sz / 1024.0, 2),
                        "Status": "Ready" if ok else "Unsupported / Empty",
                    })
                st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)
                if valid_files and st.button("Process & Index", icon=":material/check:", type="primary"):
                    ingest_uploaded_files(valid_files, show_progress=True)
                    st.rerun()
        with u2:
            st.caption("Quick Demonstration")
            st.write("Load the bundled `.txt`, `.docx`, and 3-page `.pdf` documents.")
            if st.button("Load sample files", icon=":material/folder_open:", use_container_width=True, key="docs_load_sample"):
                load_sample_documents()
                st.rerun()

    docs: Dict[str, ProcessedDocument] = st.session_state.processed_docs
    if not docs:
        st.markdown(
            '<div class="kb-empty"><div class="kb-empty-title">No documents available</div>'
            '<div class="kb-empty-sub">Upload a file above or load the sample documents to browse and preview extracted text.</div></div>',
            unsafe_allow_html=True,
        )
        return

    # Search and Filters
    f1, f2 = st.columns([2.2, 1.0])
    search_q = f1.text_input("Search documents", placeholder="Filter by filename or text...", key="docs_search")
    fmt_filter = f2.selectbox("Format", ["All", "PDF", "DOCX", "TXT"], key="docs_fmt_filter")

    filtered_docs = []
    for doc_id, doc in docs.items():
        if fmt_filter != "All" and doc.file_type != fmt_filter:
            continue
        if search_q.strip():
            ql = search_q.strip().lower()
            if ql not in doc.doc_name.lower() and ql not in doc.cleaned_text.lower():
                continue
        filtered_docs.append((doc_id, doc))

    if not filtered_docs:
        st.info("No documents match the current search and format filter.")
        return

    browser_col, preview_col = st.columns([1.0, 1.55], gap="large")

    with browser_col:
        st.subheader(f"Files ({len(filtered_docs)})")
        selected_name = st.session_state.get("selected_doc_preview")
        if selected_name not in [d.doc_name for _, d in filtered_docs]:
            selected_name = filtered_docs[0][1].doc_name
            st.session_state.selected_doc_preview = selected_name

        for doc_id, doc in filtered_docs:
            is_sel = doc.doc_name == selected_name
            icon_map = {"PDF": ":material/picture_as_pdf:", "DOCX": ":material/article:", "TXT": ":material/description:"}
            btn_icon = icon_map.get(doc.file_type, ":material/description:")
            if st.button(
                f"{doc.doc_name}  ({doc.file_type})",
                key=f"doc_pick_{doc_id}",
                icon=btn_icon,
                type="primary" if is_sel else "secondary",
                use_container_width=True,
            ):
                st.session_state.selected_doc_preview = doc.doc_name
                st.rerun()
            st.caption(
                f"Status: Indexed · {doc.stats['total_pages']}p · {doc.stats['total_sentences']} sentences · {doc.extractor_used}"
            )

    with preview_col:
        active_doc = next(d for _, d in filtered_docs if d.doc_name == st.session_state.selected_doc_preview)
        h1, h2 = st.columns([3.0, 1.0])
        h1.subheader(active_doc.doc_name)
        if h2.button("Remove", icon=":material/delete:", key=f"doc_del_{active_doc.doc_id}", use_container_width=True):
            confirm_remove_doc_dialog(active_doc.doc_id, active_doc.doc_name)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pages", active_doc.stats["total_pages"])
        c2.metric("Paragraphs", active_doc.stats["total_paragraphs"])
        c3.metric("Sentences", active_doc.stats["total_sentences"])
        c4.metric("Words", active_doc.stats["total_words"])

        t_page, t_clean, t_sent = st.tabs(["Page Preview", "Full Cleaned Text", "Sentences & Sections"])
        with t_page:
            pg = st.selectbox("Page", [p.page_number for p in active_doc.pages], key=f"prev_pg_{active_doc.doc_id}")
            p_obj = next(p for p in active_doc.pages if p.page_number == pg)
            st.caption("Sections: " + ", ".join(p_obj.sections))
            st.text_area("Extracted Content", p_obj.cleaned_text, height=340, key=f"prev_txt_{active_doc.doc_id}_{pg}")
        with t_clean:
            st.text_area("Cleaned Text", active_doc.cleaned_text, height=380, key=f"prev_full_{active_doc.doc_id}")
        with t_sent:
            st.dataframe(
                pd.DataFrame([
                    {"Page": s.page_number, "Section": s.section, "Words": s.word_count, "Sentence": s.text}
                    for s in active_doc.sentences
                ]),
                use_container_width=True,
                hide_index=True,
            )


# ----------------------------------------------------------------------
# Page 3: Knowledge Base
# ----------------------------------------------------------------------

def render_knowledge_base_page() -> None:
    render_page_header(
        "Knowledge Base",
        "Inspect structured facts, indexed keywords, Inverted Index postings, and Subject-Relationship-Object links.",
    )

    kb: KnowledgeBase = st.session_state.kb
    idx: InvertedIndex = st.session_state.inverted_index

    if not kb.documents:
        st.markdown(
            '<div class="kb-empty"><div class="kb-empty-title">Knowledge Base is empty</div>'
            '<div class="kb-empty-sub">Ingest documents in Dashboard or Documents to populate Facts, Keywords, Inverted Index, and Relationships.</div></div>',
            unsafe_allow_html=True,
        )
        return

    stats = kb.get_statistics()
    idx_stats = idx.get_statistics()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Facts", stats["total_facts"])
    k2.metric("Explicit S-P-O Triples", stats["explicit_spo_triples"])
    k3.metric("Keywords", idx_stats["vocabulary_size"])
    k4.metric("Sections", stats["total_sections"])

    tab_facts, tab_keywords, tab_index, tab_rel = st.tabs([
        "Facts",
        "Keywords",
        "Inverted Index",
        "Relationships",
    ])

    with tab_facts:
        f1, f2, f3 = st.columns([1.15, 1.15, 1.7])
        sel_doc = f1.selectbox("Document", ["All Documents"] + [d["doc_name"] for d in kb.documents.values()], key="kb_f_doc")
        sel_facet = f2.selectbox(
            "Facet",
            ["All", "Definitions", "Dates", "Numbers", "Named Entities"],
            key="kb_f_facet",
        )
        q_str = f3.text_input("Search facts", placeholder="Filter by keyword, subject, or sentence...", key="kb_f_q")

        facts_list = []
        for f in kb.facts:
            if sel_doc != "All Documents" and f.doc_name != sel_doc:
                continue
            if sel_facet == "Definitions" and not f.facets.get("is_definition"):
                continue
            elif sel_facet == "Dates" and not f.facets.get("has_date"):
                continue
            elif sel_facet == "Numbers" and not f.facets.get("has_number"):
                continue
            elif sel_facet == "Named Entities" and not f.facets.get("has_named_entity"):
                continue
            if q_str.strip():
                ql = q_str.strip().lower()
                if ql not in f.sentence_text.lower() and ql not in f.subject.lower() and ql not in f.object.lower():
                    continue
            facts_list.append(f)

        st.dataframe(
            pd.DataFrame([
                {
                    "ID": f.fact_id,
                    "Document": f.doc_name,
                    "Page": f.source_page,
                    "Section": f.section,
                    "Sentence": f.sentence_text,
                    "Dates": ", ".join(f.dates),
                    "Numbers": ", ".join(f.numbers),
                }
                for f in facts_list
            ]),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Export knowledge_base.json",
            data=json.dumps(kb.to_dict(), indent=2, ensure_ascii=False),
            file_name="knowledge_base.json",
            mime="application/json",
        )

    with tab_keywords:
        kw_q = st.text_input("Search keywords", placeholder="Filter vocabulary...", key="kb_kw_q")
        kw_rows = [
            {"Keyword": kw, "Frequency": info["count"], "Sentences": info["sentence_count"]}
            for kw, info in kb.keywords.items()
            if not kw_q.strip() or kw_q.strip().lower() in kw
        ]
        c_t, c_c = st.columns([1.0, 1.3])
        with c_t:
            st.dataframe(pd.DataFrame(kw_rows[:150]), use_container_width=True, hide_index=True)
        with c_c:
            render_minimal_bar_chart(pd.DataFrame(kw_rows[:12]), "Keyword", "Frequency", "Top Keywords", horizontal=True)

    with tab_index:
        terms = sorted(idx.term_index.keys())
        term_filter = st.text_input("Filter terms", placeholder="Type a keyword...", key="idx_search_in")
        vis = [t for t in terms if term_filter.strip().lower() in t] if term_filter.strip() else terms
        if not vis:
            st.info("No matching terms found in Inverted Index.")
        else:
            def_i = vis.index("intelligence") if "intelligence" in vis else 0
            chosen_term = st.selectbox("Inspect posting list", vis, index=def_i)
            postings = idx.lookup(chosen_term)
            st.caption(f"Term `{chosen_term}` appears in **{len(postings)}** sentence(s)")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Sentence ID": p.sentence_id,
                        "Document": p.doc_name,
                        "Page": p.page_number,
                        "Section": p.section,
                        "Term Freq": p.term_freq,
                        "Positions": str(p.positions),
                        "Sentence": kb.sentences[p.sentence_id].text if p.sentence_id in kb.sentences else "",
                    }
                    for p in postings
                ]),
                use_container_width=True,
                hide_index=True,
            )

    with tab_rel:
        r1, r2, r3 = st.columns([1.2, 1.4, 1.0])
        rel_doc = r1.selectbox("Document", ["All Documents"] + [d["doc_name"] for d in kb.documents.values()], key="rel_doc_sel")
        rel_q = r2.text_input("Filter relationships", placeholder="Search subject, predicate, or object...", key="rel_q")
        show_graph = r3.toggle("Show Knowledge Graph", value=st.session_state.show_knowledge_graph, key="rel_graph_toggle")
        st.session_state.show_knowledge_graph = show_graph

        triples = [
            f for f in kb.facts
            if f.facets.get("has_explicit_triple")
            and (rel_doc == "All Documents" or f.doc_name == rel_doc)
            and (
                not rel_q.strip()
                or rel_q.strip().lower() in f.subject.lower()
                or rel_q.strip().lower() in f.relationship.lower()
                or rel_q.strip().lower() in f.object.lower()
            )
        ]

        st.dataframe(
            pd.DataFrame([
                {
                    "Subject": f.subject,
                    "Relationship": f.relationship,
                    "Object": f.object,
                    "Page": f.source_page,
                    "Document": f.doc_name,
                    "Extraction Rule": f.extraction_rule,
                }
                for f in triples
            ]),
            use_container_width=True,
            hide_index=True,
        )

        if show_graph:
            render_knowledge_graph(kb, max_triples=24, doc_filter=rel_doc)


# ----------------------------------------------------------------------
# Page 4: Ask KnowBase (Minimal Research Workspace)
# ----------------------------------------------------------------------

def render_ask_knowbase_page() -> None:
    render_page_header(
        "Ask KnowBase",
        "Ask questions grounded exclusively in your Knowledge Base, with source citations and transparent rule traces.",
    )

    kb: KnowledgeBase = st.session_state.kb
    docs: Dict[str, ProcessedDocument] = st.session_state.processed_docs
    if not kb.documents:
        st.markdown(
            '<div class="kb-empty"><div class="kb-empty-title">No documents in Knowledge Base</div>'
            '<div class="kb-empty-sub">Load the sample documents or upload your own files to start asking questions.</div></div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        if c1.button("Load sample files", icon=":material/folder_open:", type="primary", use_container_width=True, key="ask_load_sample"):
            load_sample_documents()
            st.rerun()
        if c2.button("Go to Documents", icon=":material/description:", use_container_width=True, key="ask_go_docs"):
            navigate_to("Documents")
        return

    # Minimal Research Toolbar (Inspired by the reference UI)
    tb1, tb2, tb3, tb4, tb5 = st.columns([1.25, 1.5, 1.0, 1.0, 1.15])
    with tb1:
        viewer_label = "Hide document" if st.session_state.show_file_viewer else "File viewer"
        if st.button(viewer_label, icon=":material/menu_book:", use_container_width=True, key="toggle_viewer_btn"):
            st.session_state.show_file_viewer = not st.session_state.show_file_viewer
            st.rerun()
    with tb2:
        doc_choices = ["All Documents"] + [d["doc_name"] for d in kb.documents.values()]
        default_scope = st.session_state.get("ask_doc_scope", "All Documents")
        scope_idx = doc_choices.index(default_scope) if default_scope in doc_choices else 0
        selected_scope = st.selectbox("Document Scope", doc_choices, index=scope_idx, label_visibility="collapsed", key="ask_scope_sel")
        st.session_state.ask_doc_scope = selected_scope
        doc_filter = None if selected_scope == "All Documents" else selected_scope
    with tb3:
        with st.popover("Threshold", icon=":material/tune:", use_container_width=True):
            min_conf = st.slider("Grounding Threshold", 0.20, 0.70, 0.34, 0.02, key="ask_conf_slider")
            st.caption("Minimum confidence score required before emitting an answer.")
    with tb4:
        with st.popover("Prompts", icon=":material/list:", use_container_width=True):
            sample_prompts = [
                "What is Artificial Intelligence?",
                "Who coined the term Artificial Intelligence?",
                "When was DENDRAL initiated at Stanford University?",
                "How many production rules did MYCIN contain?",
                "What are the four primary components of a Knowledge-Based System?",
                "Who won the FIFA World Cup in 2022?",
            ]
            for sp_i, sp_txt in enumerate(sample_prompts):
                if st.button(sp_txt, key=f"pop_q_{sp_i}", use_container_width=True):
                    run_qa_query(sp_txt, doc_filter=doc_filter, min_confidence=st.session_state.get("ask_conf_slider", 0.34))
                    st.rerun()
    with tb5:
        if st.button("Clear thread", icon=":material/delete_outline:", use_container_width=True, key="ask_clear_btn"):
            if st.session_state.qa_history:
                confirm_clear_chat_dialog()

    st.write("")

    # Split Research Layout: Document Viewer (left) + Research Q&A (right)
    if st.session_state.show_file_viewer and docs:
        viewer_col, qa_col = st.columns([1.0, 1.55], gap="large")
        with viewer_col:
            doc_names = [d.doc_name for d in docs.values()]
            viewer_default = selected_scope if selected_scope in doc_names else doc_names[0]
            chosen_doc_name = st.selectbox("File Viewer", doc_names, index=doc_names.index(viewer_default), key="fv_doc_sel")
            v_doc = next(d for d in docs.values() if d.doc_name == chosen_doc_name)
            pg_nums = [p.page_number for p in v_doc.pages]
            v_pg = st.selectbox("Page", pg_nums, format_func=lambda n: f"Page {n} of {len(pg_nums)}", key=f"fv_pg_{v_doc.doc_id}")
            p_obj = next(p for p in v_doc.pages if p.page_number == v_pg)

            with st.container(height=510, border=True):
                st.caption(f"{v_doc.doc_name} · Page {v_pg} · {', '.join(p_obj.sections)}")
                st.text(p_obj.cleaned_text)
    else:
        qa_col = st.container()

    with qa_col:
        thread_container = st.container(height=505, border=True)
        with thread_container:
            if not st.session_state.qa_history:
                st.markdown(
                    """
                    <div class="kb-empty">
                        <div class="kb-empty-title">Start researching your documents</div>
                        <div class="kb-empty-sub">
                            Enter a question below or pick a prompt from <b>Prompts</b> above. Answers are retrieved
                            deterministically from the Knowledge Base with explicit source citations and rule traces.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                for idx, item in enumerate(st.session_state.qa_history):
                    is_insuff = item["insufficient_evidence"]
                    conf_pct = f"{item['confidence_score'] * 100:.1f}%"
                    citation_html = (
                        f"<span><b>Source:</b> {item['source_document']} · Page {item['page_number']} · {item['section']}</span>"
                        if not is_insuff
                        else "<span>No matching source met grounding threshold</span>"
                    )
                    st.markdown(
                        f"""
                        <div class="kb-qa-card">
                            <div class="kb-qa-question">
                                <div class="kb-user-badge">Q</div>
                                <div class="kb-q-text">{item['question']}</div>
                            </div>
                            <div class="kb-a-text">{item['answer_text']}</div>
                            <div class="kb-citation-line">
                                <span class="kb-tag kb-tag-sage">{item['question_type']}</span>
                                <span class="kb-tag">{item['confidence_label']} ({conf_pct})</span>
                                {citation_html}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.expander("Reasoning & retrieval details", expanded=False):
                        if not is_insuff:
                            st.caption("SUPPORTING EVIDENCE")
                            st.markdown(f'<div class="kb-evidence-quote">{item["highlighted_evidence_html"]}</div>', unsafe_allow_html=True)
                        else:
                            if item.get("related_sections"):
                                st.caption("RELEVANT DOCUMENT SECTIONS")
                                for sec in item["related_sections"]:
                                    st.write(f"• {sec}")
                            if item.get("related_questions"):
                                st.caption("SUGGESTED QUESTIONS")
                                for rq_i, rq in enumerate(item["related_questions"][:3]):
                                    if st.button(rq, key=f"rel_btn_{idx}_{rq_i}"):
                                        run_qa_query(rq, doc_filter=doc_filter, min_confidence=st.session_state.get("ask_conf_slider", 0.34))
                                        st.rerun()

                        if item.get("supporting_fact"):
                            st.caption("EXTRACTED S-P-O TRIPLE")
                            st.json(item["supporting_fact"])

                        if item.get("activated_rules"):
                            st.caption("ACTIVATED RULES")
                            st.dataframe(
                                pd.DataFrame([
                                    {"Rule": r["rule_id"], "Stage": r["stage"], "Detail": r["detail"]}
                                    for r in item["activated_rules"]
                                ]),
                                use_container_width=True,
                                hide_index=True,
                            )

                        if item.get("explanation_steps"):
                            st.caption("INFERENCE TRACE")
                            for s_i, step_txt in enumerate(item["explanation_steps"], start=1):
                                st.write(f"{s_i}. {step_txt}")

                        if item.get("ranked_candidates"):
                            st.caption("RANKED CANDIDATES")
                            st.dataframe(
                                pd.DataFrame([
                                    {
                                        "Page": c["page_number"],
                                        "Coverage": f"{c['keyword_coverage']:.0%}",
                                        "Score": c["final_score"],
                                        "Sentence": c["sentence_text"][:110] + ("..." if len(c["sentence_text"]) > 110 else ""),
                                    }
                                    for c in item["ranked_candidates"]
                                ]),
                                use_container_width=True,
                                hide_index=True,
                            )

        user_prompt = st.chat_input("Ask a question about your documents...")
        if user_prompt:
            run_qa_query(
                user_prompt,
                doc_filter=doc_filter,
                min_confidence=st.session_state.get("ask_conf_slider", 0.34),
            )
            st.rerun()


# ----------------------------------------------------------------------
# Page 5: Evaluation Lab
# ----------------------------------------------------------------------

def render_evaluation_lab_page() -> None:
    render_page_header(
        "Evaluation Lab",
        "Measure system performance using Answer Accuracy, Token Precision, Recall, F1-Score, Correct Answer Rate, and Response Time.",
    )

    kb: KnowledgeBase = st.session_state.kb
    cases: List[EvaluationCase] = st.session_state.eval_cases

    b1, b2, b3 = st.columns([1.3, 1.5, 1.1])
    with b1:
        if st.button("Run evaluation", icon=":material/play_arrow:", type="primary", use_container_width=True, key="eval_run_btn"):
            if not kb.documents:
                st.warning("No documents indexed. Load sample documents or upload files first.")
            elif not cases:
                st.warning("No test cases loaded.")
            else:
                ev = QAEvaluator()
                report = ev.evaluate_suite(cases, st.session_state.inverted_index, kb)
                ev.save_report(report, EVAL_REPORT_PATH)
                st.session_state.eval_report = report
                record_activity("Ran evaluation", f"{report['summary']['correct_answer_rate_pct']:.1f}% accuracy on {report['summary']['total_questions']} questions")
                st.toast("Evaluation completed.", icon="✅")
    with b2:
        if st.button("Load sample docs & run 18-Q suite", icon=":material/science:", use_container_width=True, key="eval_sample_run"):
            load_sample_documents()
            if os.path.exists(SAMPLE_DATASET_PATH):
                st.session_state.eval_cases = QAEvaluator.load_dataset(SAMPLE_DATASET_PATH)
                cases = st.session_state.eval_cases
            ev = QAEvaluator()
            report = ev.evaluate_suite(cases, st.session_state.inverted_index, st.session_state.kb)
            ev.save_report(report, EVAL_REPORT_PATH)
            st.session_state.eval_report = report
            record_activity("Ran 18-Q benchmark", f"{report['summary']['correct_answer_rate_pct']:.1f}% accuracy")
            st.toast("Benchmark completed.", icon="✅")
            st.rerun()
    with b3:
        if st.button("Reset test suite", icon=":material/refresh:", use_container_width=True, key="eval_reset_ds"):
            if os.path.exists(SAMPLE_DATASET_PATH):
                st.session_state.eval_cases = QAEvaluator.load_dataset(SAMPLE_DATASET_PATH)
                st.toast("Test suite reset to 18 sample questions.", icon="✅")
                st.rerun()

    with st.expander(f"Test dataset ({len(cases)} questions)", expanded=False):
        with st.form("eval_add_form", clear_on_submit=True):
            fc1, fc2 = st.columns([2, 1])
            q_in = fc1.text_input("Test question")
            cat_in = fc2.selectbox(
                "Category",
                ["DEFINITION", "WHAT", "WHO", "WHEN", "WHERE", "WHY", "HOW", "NUMERICAL", "LIST", "UNANSWERABLE"],
            )
            exp_in = st.text_area("Expected answer")
            fc3, fc4 = st.columns([2, 1])
            kws_in = fc3.text_input("Expected keywords (comma-separated, optional)")
            ans_in = fc4.checkbox("Answerable from document", value=True)
            if st.form_submit_button("Add test question", type="primary") and q_in.strip() and exp_in.strip():
                cases.append(
                    EvaluationCase(
                        case_id=f"Q{len(cases) + 1:02d}",
                        question=q_in.strip(),
                        expected_answer=exp_in.strip(),
                        category=cat_in,
                        expected_keywords=[k.strip() for k in kws_in.split(",") if k.strip()],
                        is_answerable=ans_in,
                    )
                )
                st.toast("Test question added.", icon="✅")
                st.rerun()

        st.dataframe(
            pd.DataFrame([
                {"ID": c.case_id, "Category": c.category, "Question": c.question, "Expected Answer": c.expected_answer, "Answerable": c.is_answerable}
                for c in cases
            ]),
            use_container_width=True,
            hide_index=True,
        )

    report = st.session_state.eval_report
    if not report:
        st.markdown(
            '<div class="kb-empty"><div class="kb-empty-title">No evaluation results yet</div>'
            '<div class="kb-empty-sub">Click <b>Run evaluation</b> or <b>Load sample docs & run 18-Q suite</b> to compute live accuracy, precision, recall, F1, and latency.</div></div>',
            unsafe_allow_html=True,
        )
        return

    summary = report["summary"]
    st.divider()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Accuracy", f"{summary['correct_answer_rate_pct']:.1f}%")
    k2.metric("Precision", f"{summary['macro_precision']:.4f}")
    k3.metric("Recall", f"{summary['macro_recall']:.4f}")
    k4.metric("F1-Score", f"{summary['macro_f1']:.4f}")
    k5.metric("Avg Latency", f"{summary['avg_response_time_ms']:.2f} ms")
    k6.metric("Correct / Total", f"{summary['correct_answers']} / {summary['total_questions']}")

    st.caption(
        f"Incorrect: {summary['incorrect_answers']} · Unanswered: {summary['unanswered_questions']} · "
        f"Min latency: {summary['min_response_time_ms']:.2f} ms · Max latency: {summary['max_response_time_ms']:.2f} ms"
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        cat_df = pd.DataFrame(report["category_metrics"])
        if not cat_df.empty:
            melted = cat_df.melt(
                id_vars=["category"],
                value_vars=["avg_precision", "avg_recall", "avg_f1"],
                var_name="Metric",
                value_name="Score",
            )
            render_minimal_bar_chart(melted, "category", "Score", "Precision, Recall & F1 by Category", color_col="Metric")
    with ch2:
        outcome_df = pd.DataFrame([
            {"Outcome": "Correct", "Count": summary["correct_answers"]},
            {"Outcome": "Incorrect", "Count": summary["incorrect_answers"]},
            {"Outcome": "Unanswered", "Count": summary["unanswered_questions"]},
        ])
        render_minimal_bar_chart(outcome_df, "Outcome", "Count", "Answer Outcomes", color_col="Outcome")

    res_df = pd.DataFrame(report["results"])
    if not res_df.empty:
        render_minimal_bar_chart(res_df, "case_id", "response_time_ms", "Response Time per Question (ms)", color_col="status")

    st.subheader("Test Results")
    filter_status = st.multiselect(
        "Filter by Status",
        ["Correct", "Incorrect", "Unanswered"],
        default=["Correct", "Incorrect", "Unanswered"],
    )
    filtered_res = res_df[res_df["status"].isin(filter_status)] if not res_df.empty else res_df
    st.dataframe(
        filtered_res[[
            "case_id", "category", "predicted_category", "question",
            "status", "precision", "recall", "f1_score",
            "confidence_score", "response_time_ms", "source_document", "page_number",
        ]],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Expected vs. generated comparison", expanded=False):
        for r in report["results"]:
            st.markdown(f"**{r['case_id']} ({r['category']} · {r['status']}) — {r['question']}**")
            ec, gc = st.columns(2)
            ec.text_area("Expected", r["expected_answer"], height=80, disabled=True, key=f"ev_exp_{r['case_id']}")
            gc.text_area("Generated", r["generated_answer"], height=80, disabled=True, key=f"ev_gen_{r['case_id']}")

    with st.expander("Metric formulas & definitions", expanded=False):
        for m_name, m_desc in report["metric_definitions"].items():
            st.markdown(f"- **{m_name}:** {m_desc}")

    st.download_button(
        "Export evaluation_results.json",
        data=json.dumps(report, indent=2),
        file_name="evaluation_results.json",
        mime="application/json",
    )


# ----------------------------------------------------------------------
# Page 6: About
# ----------------------------------------------------------------------

def render_about_page() -> None:
    render_page_header(
        "About KnowBase",
        "A workspace for everything you know — built on deterministic Symbolic AI without NLP libraries, RAG, or LLMs.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="kb-surface">
                <div class="kb-doc-title">Symbolic AI Methods Implemented</div>
                <div class="kb-doc-meta" style="font-size:0.84rem;line-height:1.6;margin-top:0.4rem;">
                    • <b>Knowledge Representation:</b> Explicit Subject-Relationship-Object triples, semantic facets, and section frames.<br>
                    • <b>Inverted Index Retrieval:</b> Deterministic term posting lists with IDF-weighted term frequency and phrase scoring.<br>
                    • <b>Rule-Based Question Classification:</b> Ordered IF-THEN interrogative pattern rules.<br>
                    • <b>Inference Engine:</b> Priority production rules, 1-hop forward chaining, and strict grounding abstention.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="kb-surface">
                <div class="kb-doc-title">Assignment Compliance & Stack</div>
                <div class="kb-doc-meta" style="font-size:0.84rem;line-height:1.6;margin-top:0.4rem;">
                    • <b>Zero Prohibited Libraries:</b> No NLTK, spaCy, Transformers, LangChain, OpenAI, Gemini, or vector databases.<br>
                    • <b>Stack:</b> Python 3, Streamlit, PyMuPDF / pdfplumber, python-docx / XML, JSON, SQLite, Altair / Plotly.<br>
                    • <b>Traceability:</b> Every answer links to its source document, page, section, S-P-O fact, and activated rules.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Registered Inference Rules")
    st.dataframe(pd.DataFrame(ReasoningEngine().get_rule_catalog()), use_container_width=True, hide_index=True)

    st.subheader("Limitations")
    st.markdown(
        """
        1. **Lexical Matching Scope:** Queries phrased entirely with synonyms absent from the text trigger abstention rather than guessing.
        2. **Clause Complexity:** Deeply nested sentences fall back to section-level sentence frames when explicit S-P-O patterns do not match.
        3. **Scanned PDFs:** Image-only PDFs require OCR before text extraction.
        """
    )


# ----------------------------------------------------------------------
# Main Router
# ----------------------------------------------------------------------

def main() -> None:
    init_session_state()
    inject_editorial_css()
    page = render_sidebar()

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Documents":
        render_documents_page()
    elif page == "Knowledge Base":
        render_knowledge_base_page()
    elif page == "Ask KnowBase":
        render_ask_knowbase_page()
    elif page == "Evaluation Lab":
        render_evaluation_lab_page()
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
