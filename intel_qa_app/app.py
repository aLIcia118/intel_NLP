import os
import re
from pathlib import Path

import streamlit as st
import pdfplumber

from core import build_index, answer_extractive

st.set_page_config(page_title="Intel QA", page_icon="📊", layout="wide")
st.title("📊 Intel Report QA (Extractive + optional ChatGPT UI helpers)")
st.caption("Answers come only from the pre-loaded Intel PDFs/TXT. LLM is used only for query rewrite / explanation / follow-ups.")

# -------- Intel-only data sources (edit filenames if needed) ----------
st.sidebar.header("Data Source")
st.sidebar.write("Intel reports are pre-loaded for this demo.")

REPORT_PATHS = [
    "data/intel_q2_2025_call_transcript.pdf",    
    "data/intel_q2_2025_earnings_release.pdf",    
]
DOC_NAMES = [Path(p).name for p in REPORT_PATHS]

# Prefer the earnings release for numeric metrics
def _preferred_doc_ids_by_name(paths) -> set[int]:
    prefs = set()
    for i, p in enumerate(paths, start=1):
        name = Path(p).name.lower()
        if any(k in name for k in ["earnings", "release", "10-k", "10k"]):
            prefs.add(i)
    # fallback: if none matched, prefer the first document
    if not prefs:
        prefs = {1}
    return prefs

PREFERRED_DOC_IDS = _preferred_doc_ids_by_name(REPORT_PATHS)

# Optional: toggle UI helpers
helpers = st.sidebar.toggle("Use ChatGPT helpers (UI only)", value=True)
st.sidebar.caption("Set OPENAI_API_KEY in your environment to enable helpers.")

def _clean_pdf_text(raw: str) -> str:
    # join hyphenated line breaks: "in-\ncome" -> "income"
    raw = re.sub(r'-\s*\n', '', raw)
    # collapse line breaks inside paragraphs
    raw = re.sub(r'(?<!\n)\n(?!\n)', ' ', raw)
    # normalize whitespace
    raw = re.sub(r'[ \t]+', ' ', raw)
    # drop super-short lines (likely headers/footers)
    raw = '\n'.join([ln for ln in raw.splitlines() if len(ln.strip()) > 3])
    return raw.strip()

def read_pdf(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path} (check your data/ folder and filename)")
    pages = []
    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            txt = pg.extract_text() or ""
            pages.append(txt)
    return _clean_pdf_text("\n".join(pages))

@st.cache_data(show_spinner=False)
def _load_and_index(paths):
    docs = [read_pdf(p) if p.lower().endswith(".pdf") else open(p, "r", encoding="utf-8", errors="ignore").read()
            for p in paths]
    id2sent, tfidf, idf = build_index(docs)
    return id2sent, tfidf, idf

def _source_name_from_sid(sid: str) -> str:
    try:
        d, _ = sid.split(":")
        did = int(d[1:]) - 1
        return DOC_NAMES[did] if 0 <= did < len(DOC_NAMES) else "source.pdf"
    except Exception:
        return "source.pdf"

# -------- Build index from the two Intel PDFs ----------
with st.spinner("Building index from Intel PDFs…"):
    id2sent, tfidf, idf = _load_and_index(REPORT_PATHS)
st.success(f"Indexed {len(id2sent)} sentences from Intel reports.")

# -------- Chat UI ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

q = st.chat_input("Ask about the Intel reports…")
if q:
    st.session_state.messages.append({"role":"user","content":q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.spinner("Retrieving…"):
        use_helpers = helpers and bool(os.getenv("OPENAI_API_KEY"))
        res = answer_extractive(
            q, id2sent, tfidf, idf,
            topn=3, min_score=0.05,
            use_ui_helpers=use_helpers,
            preferred_doc_ids=PREFERRED_DOC_IDS,
        )

    # ---------- Render: concise sentence + source only ----------
    parts = []
    if getattr(res, "concise_text", None):
        parts.append(f"✅ **Concise:** {res.concise_text}")
    elif getattr(res, "concise_answer", None):
        parts.append(f"✅ **Concise:** `{res.concise_answer}`")

    src = _source_name_from_sid(res.citations[0]) if res.citations else "source.pdf"
    parts.append(f"**Source:** {src}")

    answer_md = "\n\n".join(parts)

    with st.chat_message("assistant"):
        st.markdown(answer_md)

    st.session_state.messages.append({"role":"assistant","content":answer_md})

    # Optional: expandable evidence/info for graders
    with st.expander("Show evidence & details", expanded=False):
        if res.citations:
            st.markdown("**Citations**")
            for sid, txt in zip(res.citations, res.evidence_text):
                st.markdown(f"- **{sid}** — {txt}")
        if res.ui_rewrite and res.ui_rewrite != q:
            st.markdown(f"*UI rewrite:* {res.ui_rewrite}")
        if res.ui_explanation:
            st.markdown(f"*Explanation:* {res.ui_explanation}")
        if res.ui_followups:
            st.markdown("**Follow-ups:**")
            for fup in res.ui_followups:
                st.markdown(f"- {fup}")