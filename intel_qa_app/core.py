# core.py — Intel QA logic (extractive only) + optional UI helpers
# Final version: precise numeric extraction + concise sentence answers
# + preferred_doc_ids to favor specific PDFs (e.g., earnings release).

import os
import re
import math
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Set

# =========================
# Tokenization & Splitting
# =========================

# Finance-friendly tokens: words, numbers (with $/() and units), percents, quarters, ticker
WORD = re.compile(
    r"""
    (?:[A-Za-z]+(?:[-'][A-Za-z]+)*)          # words (allow in-word - or ')
  | (?:\$)?\(?\d[\d,]*(?:\.\d+)?\)?          # numbers, $numbers, (1,234.56)
  | (?:%|percent|basis\s*points)             # percents
  | (?:billion|million|thousand|bn|mm|k)     # units
  | Q[1-4][- ]\d{4}                          # Q2-2024 / Q2 2024
  | INTC                                     # ticker example
  """,
  re.VERBOSE | re.IGNORECASE,
)

def tokenize_whitespace(s: str) -> List[str]:
    s = s.replace("\u00A0", " ")
    rough = s.split()
    out: List[str] = []
    for tok in rough:
        out.extend(WORD.findall(tok))
    return [t.lower() for t in out]

# Robust sentence splitter (handles PDF artifacts)
SENT_SPLIT = re.compile(
    r"""
    (?<=[\.\!\?])\s+    # after .,!,? followed by whitespace
    | \n{2,}            # or paragraph breaks
    """,
    re.VERBOSE,
)

def split_sentences(doc_text: str) -> List[str]:
    sents = [s.strip() for s in SENT_SPLIT.split(doc_text) if s.strip()]
    # filter out garbage lines (tiny header/footer bits)
    return [s for s in sents if sum(c.isalnum() for c in s) >= 6]


# =========================
# Indexing (TF-IDF)
# =========================

def _sid_to_tuple(sid: str) -> Tuple[int, int]:
    d, s = sid.split(":")
    return int(d[1:]), int(s[1:])

def build_index(docs: List[str]):
    """
    Build a sentence-level TF-IDF index.
    Returns:
      id2sent: { "D1:S3": "sentence text", ... }
      tfidf:  { sid: {token: weight, ...}, "_BY_DOC_": {doc_id: [sentences...] } }
      idf:    { token: idf_weight }
    """
    id2sent: Dict[str, str] = {}
    by_doc: Dict[int, List[str]] = {}

    for d_i, sents in enumerate((split_sentences(t) for t in docs), start=1):
        lst: List[str] = []
        for s_i, s in enumerate(sents, start=1):
            sid = f"D{d_i}:S{s_i}"
            id2sent[sid] = s
            lst.append(s)
        by_doc[d_i] = lst

    toks = {sid: tokenize_whitespace(txt) for sid, txt in id2sent.items()}

    # DF / IDF
    df = Counter()
    for tt in toks.values():
        for t in set(tt):
            df[t] += 1
    N = len(toks)
    idf = {t: math.log((N + 1) / (df_t + 1)) + 1.0 for t, df_t in df.items()}

    # Sentence vectors
    tfidf: Dict[str, Dict[str, float]] = {}
    for sid, tt in toks.items():
        if not tt:
            tfidf[sid] = {}
            continue
        tf = Counter(tt)
        tfidf[sid] = {t: (tf[t] / len(tt)) * idf.get(t, 0.0) for t in tf}

    # store per-doc sentences so we can take a window around hits
    tfidf["_BY_DOC_"] = by_doc  # type: ignore
    return id2sent, tfidf, idf


# =========================
# Retrieval
# =========================

def cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) & set(b)
    dot = 0.0
    for k in keys:
        try:
            dot += float(a[k]) * float(b[k])
        except Exception:
            pass
    na = math.sqrt(sum(float(v) * float(v) for v in a.values())) or 1e-9
    nb = math.sqrt(sum(float(v) * float(v) for v in b.values())) or 1e-9
    return dot / (na * nb)

def vec_query(q: str, idf: Dict[str, float]) -> Dict[str, float]:
    tt = tokenize_whitespace(q)
    if not tt:
        return {}
    tf = Counter(tt)
    return {t: (tf[t] / len(tt)) * idf.get(t, 0.0) for t in tf}

# Field aliases to boost (exact/near phrases)
FIELD_ALIASES = {
    "net income": ["net income", "net loss", "net earnings"],
    "revenue": ["revenue", "net sales", "sales"],
    "operating income": ["operating income", "operating loss", "operating profit"],
    "gross margin": ["gross margin", "gross profit margin"],
    "free cash flow": ["free cash flow", "adjusted free cash flow", "fcf"],
}

# strong/any money patterns
# strong/any money patterns
MONEY_STRONG = re.compile(
    r"\$?\(?\d[\d,]*(?:\.\d+)?\)?\s*(?:billion|million)\b",
    re.I,
)

# Treat as money only if it has a $ OR an explicit unit.
MONEY_ANY = re.compile(
    r"(?:\$\(?\d[\d,]*(?:\.\d+)?\)?|\(?\d[\d,]*(?:\.\d+)?\)?\s*(?:billion|million|thousand|bn|mm|k))\b",
    re.I,
)

def _needs_numeric(q: str) -> bool:
    ql = q.lower()
    return any(k in ql for k in [
        "how much", "what is", "amount", "value",
        "net income", "revenue", "operating income", "gross margin", "free cash flow"
    ])

def _boost_score(q: str, sent: str, base: float) -> float:
    ql = q.lower()
    s = sent.lower()

    for _, aliases in FIELD_ALIASES.items():
        if any(a in ql for a in aliases) and any(a in s for a in aliases):
            base *= 1.6

    if _needs_numeric(q) and (MONEY_STRONG.search(s) or MONEY_ANY.search(s)):
        base *= 1.3

    toks_q = set(tokenize_whitespace(ql))
    toks_s = set(tokenize_whitespace(s))
    if len(toks_q & toks_s) >= 2:
        base *= 1.1

    # NEW: prefer GAAP unless the question asks for non-GAAP
    base *= _prefer_gaap(q, sent)

    return base
    
def _sid_doc_id(sid: str) -> int:
    d, _ = sid.split(":")
    return int(d[1:])

def _doc_preference_boost(sid: str, preferred_doc_ids: Set[int]) -> float:
    return 1.25 if _sid_doc_id(sid) in preferred_doc_ids else 1.0

def _window_text(id2sent: Dict[str, str], tfidf: Dict[str, Dict[str, float]], sid: str, radius: int = 1) -> Tuple[str, List[str]]:
    by_doc = tfidf["_BY_DOC_"]  # type: ignore
    d, s = _sid_to_tuple(sid)
    sents = by_doc[d]
    idx = s - 1
    lo, hi = max(0, idx - radius), min(len(sents), idx + radius + 1)
    window_sents = sents[lo:hi]
    return " ".join(window_sents), window_sents

def retrieve(
    q: str,
    id2sent: Dict[str, str],
    tfidf: Dict[str, Dict[str, float]],
    idf: Dict[str, float],
    k: int = 10,
    preferred_doc_ids: Optional[Set[int]] = None,  # <— NEW
):
    preferred_doc_ids = preferred_doc_ids or set()
    vq = vec_query(q, idf)

    scored: List[Tuple[str, float]] = []
    for sid, vec in tfidf.items():
        if sid == "_BY_DOC_":  # skip internal
            continue
        if not isinstance(vec, dict):
            continue
        sc = cosine_sparse(vq, vec)
        sc = _boost_score(q, id2sent[sid], sc)
        sc *= _doc_preference_boost(sid, preferred_doc_ids)  # prefer certain PDFs
        scored.append((sid, sc))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


# =========================
# Optional ChatGPT UI helpers (NOT used for final answer text)
# =========================

def _make_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        c = OpenAI(api_key=api_key)
        c._is_new = True
        return c
    except Exception:
        try:
            import openai
            openai.api_key = api_key
            openai._legacy = True
            return openai
        except Exception:
            return None

_client = _make_openai_client()

def _chat_min(prompt: str) -> str:
    if _client is None:
        return ""
    try:
        if getattr(_client, "_is_new", False):
            r = _client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Be concise and precise."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=200,
            )
            return r.choices[0].message.content.strip()
        elif getattr(_client, "_legacy", False):
            r = _client.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Be concise and precise."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=200,
            )
            return r["choices"][0]["message"]["content"].strip()
    except Exception:
        return ""
    return ""

def llm_rewrite_query(user_q: str) -> str:
    p = f"""Rewrite the user's query for document retrieval.
Keep it short & keyword-style. Preserve numbers/units. No extra facts.

User query: {user_q}
Short rewritten query:"""
    out = _chat_min(p)
    return out if out else user_q

def llm_explain(citations_and_text: List[Tuple[str, str]]) -> str:
    joined = "\n".join([f"{sid}: {txt}" for sid, txt in citations_and_text])
    p = f"""Explain in <=3 sentences how the cited sentences answer the question.
Do not add any info beyond the citations.

Citations:
{joined}

Explanation:"""
    return _chat_min(p) or ""

def llm_followups(evidence_text: str, n: int = 3) -> List[str]:
    p = f"""Based on the evidence, propose {n} concise follow-up questions (<=12 words).
Ground them only in the evidence.

Evidence:
{evidence_text}

Follow-ups:"""
    out = _chat_min(p)
    if not out:
        return []
    lines = [l.strip("-• ").strip() for l in out.splitlines() if l.strip()]
    return lines[:n]


# =========================
# Concise extraction helpers
# =========================

METRIC_ALIASES = {
    "free cash flow": ["free cash flow", "adjusted free cash flow", "fcf"],
    "net income": ["net income", "net loss", "net earnings"],
    "revenue": ["revenue", "net sales", "sales"],
    "operating income": ["operating income", "operating loss", "operating profit"],
    "gross margin": ["gross margin", "gross profit margin"],
}

SENTENCE_IN_WINDOW = re.compile(r'(?<=[\.\!\?])\s+')

# --- Table-aware extraction for "Net income (loss)" style rows ---

ROW_LABELS = {
    "net income": [
        r"net\s*income\s*\(loss\)",   # Net income (loss)
        r"net\s*income\b",            # Net income
        r"net\s*loss\b",              # Net loss
        r"net\s*earnings\b",          # Net earnings
    ]
}

TABLE_CONTEXT = re.compile(r"(?i)(consolidated.*statements.*operations|in\s+millions|unaudited)")

# number like (2,918) or 2,918 or 2,918.0 (no unit, typical in tables)
PLAIN_TABLE_NUMBER = re.compile(r"\(?\d[\d,]*(?:\.\d+)?\)?")

def _prefer_gaap(question: str, text: str) -> float:
    """Prefer GAAP unless user asks for non-GAAP."""
    ql = question.lower()
    tl = text.lower()
    wants_nongaap = "non-gaap" in ql or "adjusted" in ql
    has_nongaap = "non-gaap" in tl or "adjusted" in tl
    if wants_nongaap and has_nongaap:
        return 1.15
    if (not wants_nongaap) and has_nongaap:
        return 0.8
    return 1.0

def _extract_table_row_value(question: str, window_text: str) -> Optional[str]:
    """
    If window looks like a financial table and contains a Net income row,
    return the nearest numeric cell from that row. Append 'million' if table context.
    """
    if not TABLE_CONTEXT.search(window_text):
        return None

    # Normalize multipace to a single space to make regex matching easier,
    # but keep parentheses and commas.
    norm = re.sub(r"[ \t]+", " ", window_text)
    norm_low = norm.lower()

    # Find the first label match
    metric = _infer_metric_from_question(question) or "net income"
    labels = ROW_LABELS.get(metric, ROW_LABELS["net income"])

    for lab in labels:
        m = re.search(lab, norm_low, flags=re.I)
        if not m:
            continue
        # Take the substring from the end of the label to ~100 chars forward,
        # then grab the first plausible table number.
        start = m.end()
        snippet = norm[start:start+120]
        n = PLAIN_TABLE_NUMBER.search(snippet)
        if n:
            val = n.group(0)
            # Add unit if table context indicates "in millions"
            val_clean = val
            in_millions = bool(re.search(r"(?i)in\s+millions", window_text))
            if in_millions and not re.search(r"(?i)\b(million|billion|bn|mm|k)\b", val_clean):
                # keep parentheses (negative) and add " million"
                if val_clean.startswith("(") and val_clean.endswith(")"):
                    val_clean = f"{val_clean} million"
                else:
                    val_clean = f"{val_clean} million"
            # If it already has a $, leave it; otherwise do not auto prepend '$'
            return val_clean.strip()

    return None


def _infer_metric_from_question(q: str) -> Optional[str]:
    ql = q.lower()
    for metric, aliases in METRIC_ALIASES.items():
        if any(a in ql for a in aliases):
            return metric
    return None

def _extract_money_any(text: str) -> Optional[str]:
    m = MONEY_ANY.search(text or "")
    return m.group(0) if m else None

def _best_numeric_for_metric(question: str, evidence_texts: List[str]) -> Optional[str]:
    """Prefer table row values (e.g., Net income (loss)) before sentence candidates."""
    # 1) Try table-row extraction in each window (GAAP preferred)
    best_row = None
    best_row_score = -1.0
    for win in evidence_texts:
        val = _extract_table_row_value(question, win)
        if val:
            score = 1.0 * _prefer_gaap(question, win)
            # parenthesis (loss) bonus
            if "(" in val and ")" in val:
                score += 0.2
            if score > best_row_score:
                best_row_score = score
                best_row = val
    if best_row:
        return best_row

    # 2) Fall back to sentence-based money candidates (requires $ or unit)
    metric = _infer_metric_from_question(question)
    aliases = METRIC_ALIASES.get(metric or "", [])

    best_val = None
    best_score = -1.0

    for win in evidence_texts:
        for s in SENTENCE_IN_WINDOW.split(win):
            sl = s.lower()
            if metric and not any(a in sl for a in aliases):
                continue

            candidates = [m.group(0) for m in MONEY_STRONG.finditer(s)]
            if not candidates:
                candidates = [m.group(0) for m in MONEY_ANY.finditer(s)]
            for val in candidates:
                score = 0.0
                if MONEY_STRONG.search(val):
                    score += 2.0
                if "(" in val and ")" in val:
                    score += 0.6
                overlap = len(set(tokenize_whitespace(question)) & set(tokenize_whitespace(sl)))
                score += 0.1 * overlap
                # prefer GAAP sentences unless the user requested non-GAAP
                score *= _prefer_gaap(question, s)

                if val.strip().startswith("$") and not MONEY_STRONG.search(val):
                    try:
                        num = float(re.sub(r"[^\d.]", "", val)) if re.search(r"\d", val) else 0.0
                    except Exception:
                        num = 0.0
                    if num < 50:
                        score -= 1.5

                if score > best_score:
                    best_score = score
                    best_val = val

    return best_val

def _label_from_question(q: str) -> str:
    metric = _infer_metric_from_question(q)
    return metric if metric else "value"

def _format_concise_sentence(q: str, value: str) -> str:
    label = _label_from_question(q)
    # normalize spacing like '1.1billion' -> '1.1 billion'
    value = re.sub(r'(?i)(\d)(billion|million|thousand|bn|mm|k)', r'\1 \2', value.strip())
    # Do NOT auto-prepend $ anymore — keep exactly what the doc shows
    return f"The {label} is {value}."

# =========================
# Answering (extractive)
# =========================

@dataclass
class QAResult:
    question: str
    final_text: str
    citations: List[str]
    evidence_text: List[str]
    scores: List[float]
    ui_rewrite: str = ""
    ui_explanation: str = ""
    ui_followups: Optional[List[str]] = None
    detected_number: Optional[str] = None
    concise_answer: Optional[str] = None     # e.g., "$1.1 billion"
    concise_text: Optional[str] = None       # e.g., "The net income is $1.1 billion."

def answer_extractive(
    question: str,
    id2sent: Dict[str, str],
    tfidf: Dict[str, Dict[str, float]],
    idf: Dict[str, float],
    *,
    topn: int = 3,
    min_score: float = 0.05,
    use_ui_helpers: bool = True,
    preferred_doc_ids: Optional[Set[int]] = None,   # <— NEW
) -> QAResult:
    # UI-only rewrite
    rewrite = llm_rewrite_query(question) if use_ui_helpers else question
    q_used = rewrite or question

    preferred_doc_ids = preferred_doc_ids or set()

    hits = retrieve(
        q_used, id2sent, tfidf, idf,
        k=20,
        preferred_doc_ids=preferred_doc_ids,  # <— pass through
    )
    hits = [(sid, sc) for sid, sc in hits if sc >= min_score]
    chosen = hits[:topn]

    if not chosen:
        return QAResult(
            question=question,
            final_text="Not found in the report.",
            citations=[],
            evidence_text=[],
            scores=[],
            ui_rewrite=rewrite or "",
            ui_explanation="",
            ui_followups=[],
            detected_number=None,
            concise_answer=None,
            concise_text=None,
        )

    # Build answer from a window around each hit
    evidence_ids: List[str] = []
    evidence_texts: List[str] = []
    scores: List[float] = []
    for sid, sc in chosen:
        window_txt, _ = _window_text(id2sent, tfidf, sid, radius=1)
        evidence_ids.append(sid)
        evidence_texts.append(window_txt)
        scores.append(float(sc))

    final_text = " ".join(evidence_texts)

    # Optional UI aids
    ui_exp = llm_explain(list(zip(evidence_ids, evidence_texts))) if use_ui_helpers else ""
    ui_fu = llm_followups("\n".join(evidence_texts), n=3) if use_ui_helpers else []

    # Numeric previews / concise sentence
    num_preview = _extract_money_any(final_text) if _needs_numeric(question) else None
    concise = _best_numeric_for_metric(question, evidence_texts) if _needs_numeric(question) else None
    if not concise:
        concise = num_preview
    concise_text = _format_concise_sentence(question, concise) if concise else None

    return QAResult(
        question=question,
        final_text=final_text,
        citations=evidence_ids,
        evidence_text=evidence_texts,
        scores=scores,
        ui_rewrite=rewrite or "",
        ui_explanation=ui_exp,
        ui_followups=ui_fu,
        detected_number=num_preview,
        concise_answer=concise,
        concise_text=concise_text,
    )