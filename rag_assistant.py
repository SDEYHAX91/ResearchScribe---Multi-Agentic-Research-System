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
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional
try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older install
    import fitz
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


def _finish_index(topic, text_docs, table_docs, visual_docs, images, pages, skipped, progress) -> RagIndex:
    _report(progress, 0.86, "Chunking and embedding…")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    text_chunks = splitter.split_documents(text_docs)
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
        },
    )


def build_index(pdf_bytes: bytes, topic: str, progress: Progress = None) -> RagIndex:
    """Extract text, tables and visuals from the report PDF and index them."""
    _report(progress, 0.02, "Reading the report PDF…")
    text_docs, table_docs, raw_visuals = [], [], []
    seen_xrefs: set = set()

    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        n_pages = len(pdf)
        for i, page in enumerate(pdf):
            pno = i + 1

            text = page.get_text("text").strip()
            if text:
                text_docs.append(Document(page_content=text, metadata={"page": pno, "modality": "text"}))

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
            except Exception:  # noqa: BLE001 - table detection is best-effort
                pass

            for info in page.get_images(full=True):
                xref = info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    jpeg = _prepare_image(pdf.extract_image(xref)["image"])
                except Exception:  # noqa: BLE001
                    jpeg = None
                if jpeg:
                    raw_visuals.append((pno, xref, jpeg))

            _report(progress, 0.05 + 0.25 * (i + 1) / max(n_pages, 1), f"Extracting page {pno} of {n_pages}…")
    finally:
        pdf.close()

    # Visuals -> VLM text summaries (the originals are kept for answering/display)
    raw_visuals = raw_visuals[:MAX_VISUALS_INDEXED]
    visual_docs, images, skipped = [], {}, 0
    if raw_visuals:
        vlm = _vlm()  # raises early if COHERE_API_KEY is missing
        for j, (pno, xref, jpeg) in enumerate(raw_visuals, start=1):
            _report(progress, 0.30 + 0.55 * (j - 1) / len(raw_visuals), f"Describing visual {j} of {len(raw_visuals)}…")
            try:
                summary = _summarize_visual(vlm, jpeg, pno, topic)
            except Exception:  # noqa: BLE001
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
                )
            )

    return _finish_index(topic, text_docs, table_docs, visual_docs, images, n_pages, skipped, progress)


def build_index_from_text(report_markdown: str, topic: str, progress: Progress = None) -> RagIndex:
    """Fallback when the PDF can't be generated: index the Markdown report as text only."""
    _report(progress, 0.2, "Reading the report text…")
    docs = [Document(page_content=report_markdown, metadata={"page": 1, "modality": "text"})]
    return _finish_index(topic, docs, [], [], {}, 1, 0, progress)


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
        f"[Page {d.metadata.get('page')} | {str(d.metadata.get('modality')).upper()}]\n{d.page_content}"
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
            results.append(
                {
                    "title": (it.get("title") or it["url"]).strip(),
                    "url": it["url"],
                    "content": (it.get("content") or "").strip()[:1200],
                }
            )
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
    if not answer.strip():  # e.g. empty VLM reply: surface an error instead of silently going to the web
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

    # ---- Not in the report -> web search ----
    try:
        results = _web_search(standalone)
    except Exception as exc:  # noqa: BLE001 - missing key, network, quota...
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
