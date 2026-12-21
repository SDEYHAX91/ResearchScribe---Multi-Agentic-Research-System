"""
rag_assistant.py — Multimodal RAG Q&A over a ResearchScribe report.

Flow (mirrors the Build_Multimodal_RAG reference notebook):

    Report PDF ──► text chunks ┐
               ├─► tables      ├─► embeddings ─► in-memory vector store
               └─► visuals ──► VLM summary ┘      (original images kept alongside)

    Question ─► (standalone rewrite) ─► retrieve top-k
              ├─ visuals retrieved? ─► VLM (Cohere command-a-vision) + images
              └─ otherwise          ─► LLM (NVIDIA NIM nemotron)
              ─► NOT_FOUND?  ─► Tavily web search ─► LLM answer with source links

Models
    VLM : command-a-vision-07-2025               (langchain-cohere  / COHERE_API_KEY)
    LLM : nvidia/nemotron-3.5-lightning-30b-a3b  (langchain-nvidia-ai-endpoints / NVIDIA_API_KEY)
    Web : Tavily                                 (TAVILY_API_KEY)
"""
from __future__ import annotations

import base64
import io
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional
try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older install
    import fitz
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_cohere import CohereEmbeddings
from langchain_tavily import TavilySearch
from langchain_community.tools.tavily_search import TavilySearchResults
from PIL import Image

# ------------------------------------------------------------------ #
# Configuration
# ------------------------------------------------------------------ #
VISION_MODEL = "command-a-vision-07-2025"
TEXT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
EMBEDDING_MODEL = "embed-v5.0-fast"   # Cohere Embed 5 Fast (uses COHERE_API_KEY)
COHERE_EMBED_BATCH = 96              # Cohere accepts at most 96 texts per embed request

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# Semantic chunking (see "Semantic chunking" section below)
SEMANTIC_BREAKPOINT_PERCENTILE = 85   # sentence-to-sentence distances above this percentile become cuts
SEMANTIC_BUFFER = 1                   # neighbouring sentences blended into each sentence's embedding
MIN_SENTENCES_FOR_SEMANTIC = 6        # below this, fall back to the recursive splitter
MIN_CHUNK_CHARS = 350                 # smaller chunks are merged into their most similar neighbour
MAX_CHUNK_CHARS = 1400                # larger chunks are re-split at their biggest topic shift
TOP_K = 6
MAX_VISUALS_INDEXED = 10      # cap VLM calls per report
MAX_VISUALS_IN_ANSWER = 3     # images sent to the VLM per question
MIN_IMAGE_SIDE = 120          # skip icons / logos / bullets
WEB_RESULTS = 5
NOT_FOUND = "NOT_FOUND"

LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_RETRY_MAX_TOKENS = LLM_MAX_TOKENS * 2

Progress = Optional[Callable[[float, str], None]]


# ------------------------------------------------------------------ #
# Small helpers
# ------------------------------------------------------------------ #
def missing_keys() -> list[str]:
    """API keys this feature needs that are not set in the environment."""
    return [k for k in ("COHERE_API_KEY", "NVIDIA_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]


def _report(cb: Progress, frac: float, msg: str) -> None:
    if cb:
        cb(frac, msg)


def _to_text(content) -> str:
    """Normalise LangChain message content (str or list of blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _clean(text: str) -> str:
    """Drop any <think>…</think> reasoning a model may emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _is_not_found(text: str) -> bool:
    return text.strip().strip("`*_\"' .").upper().startswith(NOT_FOUND)


def _data_uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("utf-8")


# ------------------------------------------------------------------ #
# Models (created lazily, cached)
# ------------------------------------------------------------------ #
@lru_cache(maxsize=4)
def _llm(max_tokens: int = LLM_MAX_TOKENS):
    return ChatNVIDIA(model=TEXT_MODEL, temperature=0.2, max_tokens=max_tokens)


def _generate(messages) -> str:
    """
    Call the NVIDIA LLM and return clean text. Retries once with a larger token budget when the
    reply was cut off (finish_reason == "length") or came back empty because reasoning used it all.
    """
    text, truncated = "", False
    for max_tokens in (LLM_MAX_TOKENS, LLM_RETRY_MAX_TOKENS):
        msg = _llm(max_tokens).invoke(messages)
        text = _clean(_to_text(msg.content))
        finish = (getattr(msg, "response_metadata", None) or {}).get("finish_reason")
        truncated = finish == "length"
        if text and not truncated:
            return text
    if not text:
        raise RuntimeError("The model ran out of tokens before producing an answer. Please try again.")
    return text + "\n\n*(Answer cut off: token limit reached.)*"


@lru_cache(maxsize=1)
def _vlm():
    from langchain_cohere import ChatCohere

    return ChatCohere(model=VISION_MODEL, temperature=0)


class _BatchedCohereEmbeddings(Embeddings):
    """Splits embed_documents() into <=96-text requests so large reports never hit Cohere's batch limit."""

    def __init__(self, inner: Embeddings):
        self._inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), COHERE_EMBED_BATCH):
            vectors.extend(self._inner.embed_documents(texts[i : i + COHERE_EMBED_BATCH]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


@lru_cache(maxsize=1)
def _embeddings():
    return _BatchedCohereEmbeddings(CohereEmbeddings(model=EMBEDDING_MODEL))


def _tavily():
    try:
        return TavilySearch(max_results=WEB_RESULTS)
    except ImportError:  # if older stacks not working
        return TavilySearchResults(max_results=WEB_RESULTS)


# ------------------------------------------------------------------ #
# Index
# ------------------------------------------------------------------ #
@dataclass
class RagIndex:
    topic: str
    store: InMemoryVectorStore
    images: dict            # image_id -> JPEG bytes (originals, for the VLM and display)
    stats: dict             # chunks / text / tables / visuals / pages
    skipped_visuals: int = 0


def _table_to_markdown(rows) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in (rows or []) if r]
    if len(rows) < 2 or not any(any(c for c in r) for r in rows):
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _prepare_image(raw: bytes) -> Optional[bytes]:
    """Return a ≤1600px JPEG, or None if the image is too small / unreadable."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if min(img.size) < MIN_IMAGE_SIDE:
                return None
            img = img.convert("RGB")
            img.thumbnail((1600, 1600))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _summarize_visual(vlm, jpeg: bytes, page: int, topic: str) -> str:
    prompt = (
        f"This visual was extracted from page {page} of a research report about '{topic}'.\n"
        "Describe the useful factual information visible in it.\n"
        "- Chart/graph: mention the title, axes, important values, highest/lowest values and the main trend.\n"
        "- Diagram: identify the components and explain the flow or relationships.\n"
        "- Photo/illustration: describe what it shows and any visible text or labels.\n"
        "Keep it concise and factual."
    )
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _data_uri(jpeg)}},
        ]
    )
    return _clean(_to_text(vlm.invoke([msg]).content))


# ------------------------------------------------------------------ #
# Semantic chunking
#
#   1. Structure   - headings are detected (font size / bold in the PDF, "#" in Markdown), so a
#                    section heading always starts a new chunk and stays with its first sentence;
#                    page numbers and repeated headers/footers are dropped.
#   2. Semantics   - text is split into sentences; each is embedded together with its neighbours,
#                    and a chunk boundary is placed wherever consecutive sentences drift apart
#                    (cosine distance above a percentile threshold).
#   3. Size limits - oversized chunks are re-split at their largest internal topic shift;
#                    tiny chunks are merged into the more similar neighbour (section
#                    boundaries are only crossed for very small chunks).
#   Falls back to the recursive character splitter if there is too little text or embedding fails.
# ------------------------------------------------------------------ #
@dataclass
class _Unit:
    """One text block (paragraph / heading) with the style info needed to spot headings."""
    text: str
    page: int
    size: float = 0.0
    bold: float = 0.0
    is_heading: bool = False


@dataclass
class _Sent:
    text: str
    page: int
    section: str
    is_heading: bool = False


_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(/|of)\s*\d+)?\s*$", re.IGNORECASE)
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\u201c(\[])')
_BULLET = re.compile(r"^\s*([\u2022\u25cf\u25e6*\-\u2013]|\d+[.)])\s+")


def _join_lines(parts: list) -> str:
    out = ""
    for p in parts:
        if not out:
            out = p
        elif out.endswith("-") and p[:1].islower():  
            out = out[:-1] + p
        else:
            out += " " + p
    return re.sub(r"\s+", " ", out).strip()


def _pdf_units(page, pno: int) -> list:
    """Text blocks of a PDF page, in reading order, with average font size and bold share."""
    units = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        if block.get("type") != 0:
            continue
        parts, size_sum, bold_chars, total = [], 0.0, 0, 0
        for line in block["lines"]:
            line_text = "".join(sp["text"] for sp in line["spans"]).strip()
            if line_text:
                parts.append(line_text)
            for sp in line["spans"]:
                n = len(sp["text"].strip())
                if not n:
                    continue
                total += n
                size_sum += sp["size"] * n
                if (sp["flags"] & 16) or "bold" in sp["font"].lower():
                    bold_chars += n
        text = _join_lines(parts)
        if text and total:
            units.append(_Unit(text, pno, size_sum / total, bold_chars / total))
    return units


def _drop_noise(units: list, n_pages: int) -> list:
    """Remove page numbers and short lines repeated on most pages (running headers/footers)."""
    pages_by_text = defaultdict(set)
    for u in units:
        pages_by_text[u.text.lower()].add(u.page)
    min_pages = max(3, int(0.6 * n_pages))
    kept = []
    for u in units:
        if _PAGE_NUM.match(u.text):
            continue
        if n_pages >= 4 and len(u.text) <= 80 and len(pages_by_text[u.text.lower()]) >= min_pages:
            continue
        kept.append(u)
    return kept


def _mark_headings(units: list) -> None:
    """Short, standalone blocks that are larger or bolder than the body text are headings."""
    if not units:
        return
    weights = Counter()
    for u in units:
        weights[round(u.size)] += len(u.text)
    body = weights.most_common(1)[0][0] or 1
    for u in units:
        short = (
            len(u.text.split()) <= 14
            and len(u.text) <= 120
            and not u.text.rstrip().endswith((".", "!", "?", ",", ";"))
            and not _BULLET.match(u.text)
        )
        bigger = u.size >= body * 1.12
        bold = u.bold >= 0.8 and u.size >= body * 0.98
        u.is_heading = short and (bigger or bold)


def _markdown_units(md: str) -> list:
    """Units from a Markdown report: '#' lines are headings, list items stand alone."""
    units, para = [], []

    def flush():
        if para:
            units.append(_Unit(_join_lines(para), 1))
            para.clear()

    for line in md.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith("#"):
            flush()
            units.append(_Unit(stripped.lstrip("#").strip(), 1, is_heading=True))
        elif _BULLET.match(stripped):
            flush()
            units.append(_Unit(stripped, 1))
        else:
            para.append(stripped)
    flush()
    return [u for u in units if u.text]



def _to_sentences(units: list) -> list:
    sents, section = [], ""
    for u in units:
        if u.is_heading:
            section = u.text
            sents.append(_Sent(u.text, u.page, section, True))
            continue
        for part in _SENT_SPLIT.split(u.text):
            part = part.strip()
            if part:
                sents.append(_Sent(part, u.page, section))
    return sents



def _sentence_distances(sents: list) -> np.ndarray:
    """Cosine distance between each sentence (blended with its neighbours) and the next one."""
    b = SEMANTIC_BUFFER
    windows = [" ".join(x.text for x in sents[max(0, i - b): i + b + 1]) for i in range(len(sents))]
    vecs = np.asarray(_embeddings().embed_documents(windows), dtype=float)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)



def _recursive_chunks(units: list) -> list:
    """Plain size-based splitting (fallback)."""
    by_page = defaultdict(list)
    for u in units:
        by_page[u.page].append(u.text)
    docs = [
        Document(page_content="\n\n".join(texts), metadata={"page": p, "modality": "text"})
        for p, texts in sorted(by_page.items())
    ]
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(docs)



def semantic_chunk(units: list) -> tuple:
    """Return (list[Document], method) where method is "semantic" or "recursive"."""
    sents = _to_sentences(units)
    n = len(sents)
    if n < MIN_SENTENCES_FOR_SEMANTIC:
        return _recursive_chunks(units), "recursive"
    try:
        dist = _sentence_distances(sents)
    except Exception:  # noqa: BLE001 - embedding API error etc.
        return _recursive_chunks(units), "recursive"


    
    is_h = np.array([x.is_heading for x in sents])
    forced_join = is_h[:-1]                    # never cut right after a heading
    hard_cut = is_h[1:] & ~is_h[:-1]           # always cut before a new section heading
    soft = dist[~forced_join & ~hard_cut]
    threshold = np.percentile(soft, SEMANTIC_BREAKPOINT_PERCENTILE) if soft.size else np.inf
    cut = hard_cut | ((dist > threshold) & ~forced_join)
    d = dist.copy()
    d[forced_join] = -1.0                      # least attractive place to split a big chunk
    d[hard_cut] = np.inf                       # always a boundary when merging decisions are made
    lens = np.cumsum([0] + [len(x.text) + 1 for x in sents])

    
    def chars(lo, hi):
        return int(lens[hi + 1] - lens[lo])

    
    chunks, start = [], 0
    for i in range(n - 1):
        if cut[i]:
            chunks.append((start, i))
            start = i + 1
    chunks.append((start, n - 1))

    # --- split oversized chunks at their largest internal topic shift ---
    def split(lo, hi):
        if chars(lo, hi) <= MAX_CHUNK_CHARS or hi == lo:
            return [(lo, hi)]
        if hi - lo == 1 and sents[lo].is_heading:   # keep heading with its only sentence
            return [(lo, hi)]
        k = max(range(lo, hi), key=lambda j: d[j])
        if d[k] < 0:
            k = (lo + hi) // 2
        return split(lo, k) + split(k + 1, hi)

    chunks = [piece for lo, hi in chunks for piece in split(lo, hi)]

    # --- merge undersized chunks into the most similar neighbour ---
    merged = True
    while merged and len(chunks) > 1:
        merged = False
        for idx, (lo, hi) in enumerate(chunks):
            if chars(lo, hi) >= MIN_CHUNK_CHARS:
                continue
            options = []
            if idx > 0:
                options.append((d[lo - 1], idx - 1, idx))
            if idx < len(chunks) - 1:
                options.append((d[hi], idx, idx + 1))
            options = [o for o in options if chars(chunks[o[1]][0], chunks[o[2]][1]) <= MAX_CHUNK_CHARS]
            if chars(lo, hi) >= MIN_CHUNK_CHARS // 2:  # only truly tiny chunks may cross a section heading
                options = [o for o in options if not np.isinf(o[0])]
            if not options:
                continue
            _, a, b = min(options)
            chunks[a: b + 1] = [(chunks[a][0], chunks[b][1])]
            merged = True
            break

    # --- build documents (a single giant sentence still gets a size-based split) ---
    fallback_splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS, chunk_overlap=100)
    docs = []
    for lo, hi in chunks:
        text = "".join(x.text + ("\n" if x.is_heading else " ") for x in sents[lo: hi + 1]).strip()
        meta = {
            "page": sents[lo].page,
            "page_end": sents[hi].page,
            "section": sents[lo].section,
            "modality": "text",
        }
        if len(text) > MAX_CHUNK_CHARS * 1.5:
            docs.extend(Document(page_content=t, metadata=dict(meta)) for t in fallback_splitter.split_text(text))
        else:
            docs.append(Document(page_content=text, metadata=meta))
    return docs, "semantic"



def _finish_index(topic, units, table_docs, visual_docs, images, pages, skipped, progress) -> RagIndex:
    _report(progress, 0.86, "Semantic chunking…")
    text_chunks, chunking = semantic_chunk(units)
    _report(progress, 0.94, "Embedding chunks…")
    all_docs = text_chunks + table_docs + visual_docs
    if not all_docs:
        raise ValueError("The report has no indexable content.")

    store = InMemoryVectorStore(embedding=_embeddings())
    store.add_documents(all_docs)
    _report(progress, 1.0, "Index ready.")

    return RagIndex(
        topic=topic,
        store=store,
        images=images,
        skipped_visuals=skipped,
        stats={
            "chunks": len(all_docs),
            "text": len(text_chunks),
            "tables": len(table_docs),
            "visuals": len(visual_docs),
            "pages": pages,
            "chunking": chunking,
        },)



def build_index(pdf_bytes: bytes, topic: str, progress: Progress = None) -> RagIndex:
    """Extract text, tables and visuals from the report PDF and index them."""
    _report(progress, 0.02, "Reading the report PDF…")
    units, table_docs, raw_visuals = [], [], []
    seen_xrefs: set = set()

    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        n_pages = len(pdf)
        for i, page in enumerate(pdf):
            pno = i + 1

            units.extend(_pdf_units(page, pno))

            try:
                for t_no, table in enumerate(page.find_tables().tables, start=1):
                    md = _table_to_markdown(table.extract())
                    if md:
                        table_docs.append(
                            Document(
                                page_content=md,
                                metadata={"page": pno, "modality": "table", "table_number": t_no},
                            )
                        )
            except Exception:  
                pass

            for info in page.get_images(full=True):
                xref = info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    jpeg = _prepare_image(pdf.extract_image(xref)["image"])
                except Exception:  
                    jpeg = None
                if jpeg:
                    raw_visuals.append((pno, xref, jpeg))

            _report(progress, 0.05 + 0.25 * (i + 1) / max(n_pages, 1), f"Extracting page {pno} of {n_pages}…")
    finally:
        pdf.close()
    units = _drop_noise(units, n_pages)
    _mark_headings(units)

    # Visuals -> VLM text summaries (the originals are kept for answering/display)
    raw_visuals = raw_visuals[:MAX_VISUALS_INDEXED]
    visual_docs, images, skipped = [], {}, 0
    if raw_visuals:
        vlm = _vlm()  # raises early if COHERE_API_KEY is missing
        for j, (pno, xref, jpeg) in enumerate(raw_visuals, start=1):
            _report(progress, 0.30 + 0.55 * (j - 1) / len(raw_visuals), f"Describing visual {j} of {len(raw_visuals)}…")
            try:
                summary = _summarize_visual(vlm, jpeg, pno, topic)
            except Exception:  
                summary = ""
            if not summary:
                skipped += 1
                continue
            image_id = f"p{pno}_x{xref}"
            images[image_id] = jpeg
            visual_docs.append(
                Document(
                    page_content=summary,
                    metadata={"page": pno, "modality": "visual", "image_id": image_id},
                ))
    return _finish_index(topic, units, table_docs, visual_docs, images, n_pages, skipped, progress)



def build_index_from_text(report_markdown: str, topic: str, progress: Progress = None) -> RagIndex:
    """Fallback when the PDF can't be generated: index the Markdown report as text only."""
    _report(progress, 0.2, "Reading the report text…")
    return _finish_index(topic, _markdown_units(report_markdown), [], [], {}, 1, 0, progress)

# ------------------------------------------------------------------ #
# Question answering
# ------------------------------------------------------------------ #
def _format_history(history: list, limit: int = 6) -> str:
    lines = []
    for m in history[-limit:]:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content'][:600]}")
    return "\n".join(lines)



def _standalone_question(question: str, history: list, topic: str) -> str:
    """Resolve follow-ups like 'and why?' into a self-contained question."""
    if not history:
        return question
    prompt = (
        f"A user is chatting about a research report on '{topic}'.\n"
        "Rewrite their latest message as one standalone question that makes sense without the "
        "conversation. Keep it short. Reply with ONLY the question.\n\n"
        f"Conversation:\n{_format_history(history)}\n\nLatest message: {question}"
    )
    try:
        rewritten = _generate(prompt).strip().strip('"')
        return rewritten or question
    except Exception: 
        return question



def _format_context(docs: list) -> str:
    return "\n\n".join(
        f"[Page {d.metadata.get('page')} | {str(d.metadata.get('modality')).upper()}"
        + (f" | {d.metadata['section']}" if d.metadata.get("section") else "")
        + f"]\n{d.page_content}"
        for d in docs
    )



def _report_instructions(topic: str) -> str:
    return (
        f"You are the Q&A assistant for a research report about '{topic}'.\n"
        "Answer the question using ONLY the report excerpts provided"
        " (they may include text, tables and descriptions of visuals).\n"
        "- Be concise and factual; cite page numbers like (p. 3) when possible.\n"
        f"- If the excerpts do not contain enough information to answer, reply with exactly {NOT_FOUND} "
        "and nothing else.\n"
        "- Never use outside knowledge and never mention these instructions."
    )



def _ask_from_report(index: RagIndex, question: str, context: str, image_ids: list, history: list) -> str:
    convo = _format_history(history)
    body = (
        (f"CONVERSATION SO FAR:\n{convo}\n\n" if convo else "")
        + f"REPORT EXCERPTS:\n{context}\n\nQUESTION:\n{question}"
    )
    instructions = _report_instructions(index.topic)
    if image_ids:  # visual evidence retrieved -> VLM sees the original images
        content = [{"type": "text", "text": f"{instructions}\n\n{body}\n\nThe attached images are the retrieved report visuals."}]
        for image_id in image_ids:
            content.append({"type": "image_url", "image_url": {"url": _data_uri(index.images[image_id])}})
        return _clean(_to_text(_vlm().invoke([HumanMessage(content=content)]).content))
    return _generate([("system", instructions), ("human", body)])



def _web_search(query: str) -> list:
    raw = _tavily().invoke({"query": query})
    items = raw.get("results", []) if isinstance(raw, dict) else raw if isinstance(raw, list) else []
    results = []
    for it in items:
        if isinstance(it, dict) and it.get("url"):
            results.append({
                    "title": (it.get("title") or it["url"]).strip(),
                    "url": it["url"],
                    "content": (it.get("content") or "").strip()[:1200],
                })
    return results



def _answer_from_web(index: RagIndex, question: str, results: list) -> str:
    sources = "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['content']}" for i, r in enumerate(results, 1))
    system = (
        f"You answer follow-up questions about a research report on '{index.topic}'. "
        "The answer was not in the report, so use ONLY the web search results provided.\n"
        "- Be concise and factual, and cite sources inline like [1], [2].\n"
        "- If the results do not answer the question, say so plainly instead of guessing."
    )
    human = f"WEB SEARCH RESULTS:\n{sources}\n\nQUESTION:\n{question}"
    return _generate([("system", system), ("human", human)])



def answer_question(index: RagIndex, question: str, history: Optional[list] = None) -> dict:
    """
    Answer from the report; fall back to Tavily web search when it isn't covered.

    Returns {"answer", "source": "report"|"web"|"none", "pages", "images", "web_sources"}.
    `history` is the prior list of {"role", "content"} chat messages.
    """
    history = history or []
    standalone = _standalone_question(question, history, index.topic)

    docs = index.store.similarity_search(standalone, k=TOP_K)
    image_ids = []
    for d in docs:
        iid = d.metadata.get("image_id")
        if d.metadata.get("modality") == "visual" and iid in index.images and iid not in image_ids:
            image_ids.append(iid)
    image_ids = image_ids[:MAX_VISUALS_IN_ANSWER]

    answer = _ask_from_report(index, standalone, _format_context(docs), image_ids, history)
    if not answer.strip():  # if empty VLM reply: surface an error instead of silently going to the web
        raise RuntimeError("The model returned an empty answer. Please try again.")

    if answer and not _is_not_found(answer):
        pages = sorted({(d.metadata.get("page"), d.metadata.get("modality")) for d in docs})
        return {
            "answer": answer,
            "source": "report",
            "pages": [f"p.{p} {m}" for p, m in pages],
            "images": [(index.images[i], f"Report visual · page {i.split('_')[0][1:]}") for i in image_ids],
            "web_sources": [],
        }
    # ---- IF Not in the report -> web search ----
    try:
        results = _web_search(standalone)
    except Exception as exc:  
        return {
            "answer": f"I couldn't find that in the report, and web search is unavailable right now ({exc}).",
            "source": "none", "pages": [], "images": [], "web_sources": [],
        }
    if not results:
        return {
            "answer": "I couldn't find that in the report, and the web search returned nothing useful.",
            "source": "none", "pages": [], "images": [], "web_sources": [],
        }
    return {
        "answer": _answer_from_web(index, standalone, results),
        "source": "web",
        "pages": [],
        "images": [],
        "web_sources": [{"title": r["title"], "url": r["url"]} for r in results],
    }
