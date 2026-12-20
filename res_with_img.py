"""
res_with_img.py

Runs the existing ResearchScribe pipeline (search -> reader -> writer -> critic)
and then fetches DATA images that support the research: charts, graphs,
statistics and infographics (not stock photos, wallpapers or page thumbnails).

How the images are chosen
  1. Several Tavily image searches that ask for charts / statistics / forecasts
     (uses your existing TAVILY_API_KEY).
  2. Every candidate gets a "data score" from its AI description + URL:
       + chart / graph / infographic words, statistic words, numbers with % or $
       - stock-photo words (wearing, futuristic, hologram, background ...)
     Only candidates that look like real data visuals AND match the topic survive.
  3. Survivors are validated in parallel (reachable, real raster image, https).

Public API used by app.py (unchanged signatures):
    fetch_relevant_images(topic, source_urls, max_images=6)
    extract_sources(*texts)
    build_markdown_report(result, include_critic=True)

Usage:
    python res_with_img.py "Impact of AI on healthcare"
"""
import base64
import io
import markdown as md_lib
from PIL import Image
from xhtml2pdf import pisa
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

_tavily_client = None


def _get_tavily() -> TavilyClient:
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = TavilyClient()
    return _tavily_client


OUTPUT_DIR = Path("outputs")
HEADERS = {"User-Agent": "Mozilla/5.0"}

# Search angles that surface data visuals instead of stock imagery.
# Each one costs one Tavily search; trim the list to save credits.
DATA_QUERY_TEMPLATES = (
    "{topic} statistics chart",
    "{topic} market size growth forecast graph",
    "{topic} infographic data",
)

# A candidate needs at least this data score to count as a data visual.
MIN_DATA_SCORE = 3
# Real charts are rarely tiny; skip files whose Content-Length says < 8 KB.
MIN_IMAGE_BYTES = 8_000

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "with", "is",
    "are", "what", "how", "why", "latest", "recent", "about", "impact", "new",
    "from", "by", "at", "as", "its", "their", "this", "that",
}

# UI chrome (matched as whole words, so "semiconductor" / "silicon" are NOT rejected)
JUNK_PATTERN = re.compile(
    r"(?<![a-z])(logos?|icons?|sprites?|favicons?|avatars?|badges?|tracking|placeholders?)(?![a-z])",
    re.IGNORECASE,
)
URL_PATTERN = re.compile(r"https?://[^\s\)\]\"'<>]+")

# ---- data-visual signals ------------------------------------------------- #
# The picture itself is a chart/graph/infographic
VISUAL_RE = re.compile(
    r"\b(chart|graph|infographic|bar chart|line chart|pie chart|histogram|plot|"
    r"heat ?map|scatter|dashboard|table|statistics|stats)\b",
    re.IGNORECASE,
)
# The description talks about quantities
STAT_RE = re.compile(
    r"\b(market size|cagr|forecast|projected|projection|growth|growing|rise|rising|"
    r"increase|decline|share|survey|percent|percentage|adoption rate|revenue|"
    r"billion|million|trillion|segment(?:ed|s)?|by region|breakdown|distribution|"
    r"compar(?:es|ison)|statistic|statistics|trend line)\b",
    re.IGNORECASE,
)
NUMBER_UNIT_RE = re.compile(r"\d[\d.,]*\s?(%|percent|billion|million|trillion|usd)|[$€£₹]\s?\d", re.IGNORECASE)
# URL hints (file / path names of chart images)
URL_HINT_RE = re.compile(
    r"(chart|graph|infographic|statistic|stats|market-size|marketsize|cagr|forecast|growth)",
    re.IGNORECASE,
)
# Typical stock / decorative imagery
STOCK_RE = re.compile(
    r"\b(stock photo|wallpaper|background|hologram|holographic|futuristic|wearing|"
    r"silhouette|portrait|3d render|cartoon|concept art|hero image|thumbnail|"
    r"stethoscope|handshake|smiling)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _keywords(text: str) -> set:
    words = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:60] or "research"


def _relevance(topic_kw: set, description: str, url: str) -> int:
    """How many topic keywords appear in the description / URL."""
    return len(topic_kw & _keywords(f"{description} {url}"))


def _data_score(description: str, url: str) -> int:
    """Higher = looks more like a chart / graph / statistics visual."""
    desc = description or ""
    score = 0
    if VISUAL_RE.search(desc):
        score += 3
    score += 2 * min(len(STAT_RE.findall(desc)), 2)
    if NUMBER_UNIT_RE.search(desc):
        score += 1
    if URL_HINT_RE.search(url):
        score += 2
    if STOCK_RE.search(desc):
        score -= 4
    return score


def _check_image(url: str):
    """
    Returns the usable (https) URL if it is reachable and really serves a raster
    image of reasonable size, else None. http:// is upgraded to https:// because
    browsers block mixed content on an https site.
    """
    if JUNK_PATTERN.search(urlparse(url).path):
        return None
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=6, stream=True)
        ctype = resp.headers.get("Content-Type", "").lower()
        length = resp.headers.get("Content-Length")
        ok = resp.status_code == 200 and ctype.startswith("image/") and "svg" not in ctype
        if ok and length and length.isdigit() and int(length) < MIN_IMAGE_BYTES:
            ok = False
        resp.close()
        return url if ok else None
    except requests.RequestException:
        return None


# --------------------------------------------------------------------------- #
# image sources
# --------------------------------------------------------------------------- #
def _search_one(query: str) -> list:
    try:
        res = _get_tavily().search(
            query=query,
            max_results=8,
            include_images=True,
            include_image_descriptions=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[images] Tavily image search failed for '{query}': {e}")
        return []

    found = []
    for img in res.get("images", []):
        if isinstance(img, dict):
            found.append(
                {
                    "url": img.get("url", ""),
                    "description": img.get("description", "") or "",
                    "source": "tavily",
                }
            )
        elif isinstance(img, str):
            found.append({"url": img, "description": "", "source": "tavily"})
    return found


def _tavily_images(topic: str) -> list:
    """Runs all data-oriented image searches in parallel."""
    queries = [t.format(topic=topic) for t in DATA_QUERY_TEMPLATES]
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        batches = list(pool.map(_search_one, queries))
    return [c for batch in batches for c in batch]


def _page_images(urls: list, limit: int = 4) -> list:
    """
    og:image / twitter:image of the pages the research used.
    NOTE: these are usually thumbnails, so they are NOT used by default
    (see include_page_thumbnails in fetch_relevant_images).
    """
    candidates = []
    for page_url in urls[:limit]:
        try:
            resp = requests.get(page_url, headers=HEADERS, timeout=8)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
        except requests.RequestException:
            continue

        title = soup.title.get_text(strip=True) if soup.title else ""
        for attrs in ({"property": "og:image"}, {"name": "twitter:image"}):
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                candidates.append(
                    {
                        "url": urljoin(page_url, tag["content"]),
                        "description": title,
                        "source": page_url,
                    }
                )
                break
    return candidates


def fetch_relevant_images(
    topic: str,
    source_urls: list,
    max_images: int = 6,
    data_only: bool = True,
    include_page_thumbnails: bool = False,
) -> list:
    """
    Returns up to `max_images` images that SHOW DATA (charts, graphs, stats,
    infographics) related to the topic.

    data_only                True  -> only candidates with data_score >= MIN_DATA_SCORE
                             False -> old behaviour (any topic-relevant image, ranked
                                      by data score first)
    include_page_thumbnails  also consider og:image thumbnails of the source pages
    """
    topic_kw = _keywords(topic)
    candidates = _tavily_images(topic)
    if include_page_thumbnails:
        candidates += _page_images(source_urls)

    seen, scored = set(), []
    for order, c in enumerate(candidates):
        raw = c["url"]
        key = raw.split("?")[0] if raw else ""
        if not key or key in seen:
            continue
        seen.add(key)
        c["topic_score"] = _relevance(topic_kw, c["description"], raw)
        c["data_score"] = _data_score(c["description"], raw)
        c["order"] = order
        scored.append(c)

    # Must be about the topic (when the topic has usable keywords)
    if topic_kw and any(c["topic_score"] > 0 for c in scored):
        scored = [c for c in scored if c["topic_score"] > 0]

    if data_only:
        scored = [c for c in scored if c["data_score"] >= MIN_DATA_SCORE]

    # Best data visual first; topic match breaks ties; then search-engine order.
    scored.sort(key=lambda c: (-c["data_score"], -c["topic_score"], c["order"]))

    # Validate the best few candidates in parallel, keep ranking order.
    pool_size = max_images * 3
    shortlist = scored[:pool_size]
    with ThreadPoolExecutor(max_workers=8) as pool:
        checked = list(pool.map(lambda c: _check_image(c["url"]), shortlist))

    final = []
    for c, good_url in zip(shortlist, checked):
        if good_url and len(final) < max_images:
            final.append(
                {
                    "url": good_url,
                    "description": c["description"],
                    "source": c["source"],
                    "relevance_score": c["topic_score"],
                    "data_score": c["data_score"],
                }
            )
    return final


def extract_sources(*texts: str) -> list:
    """Extract unique HTTP(S) URLs from one or more text blobs in appearance order."""
    text_blob = "\n".join(t for t in texts if t)
    return list(dict.fromkeys(u.rstrip(".,;") for u in URL_PATTERN.findall(text_blob)))


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def research_with_images(topic: str, max_images: int = 6, save: bool = True) -> dict:
    """Runs the full research pipeline and attaches data images."""
    # Imported here so the Streamlit app does not need pipeline.py to import this module.
    # pyrefly: ignore [missing-import]
    from pipeline import run_research_pipeline

    state = run_research_pipeline(topic)

    sources = extract_sources(state.get("search_result", ""), state.get("report", ""))

    print("\n" + "=" * 50)
    print("Step 5 - fetching data images (charts / stats) ...")
    print("=" * 50)
    images = fetch_relevant_images(topic, sources, max_images=max_images)
    print(f"Found {len(images)} data image(s).")

    result = {
        "topic": topic,
        "report": state.get("report", ""),
        "feedback": state.get("feedback", ""),
        "images": images,
        "sources": sources,
    }

    if save:
        paths = save_result(result)
        result["saved_to"] = {k: str(v) for k, v in paths.items()}
        print(f"Saved: {paths['markdown']}  |  {paths['json']}")

    return result


def build_markdown_report(result: dict, include_critic: bool = True) -> str:
    """Build a Markdown document combining the research report, images, and optional critic review."""
    lines = [f"# {result['topic']}", "", result.get("report", ""), ""]

    images = result.get("images") or []
    if images:
        lines += ["---", "", "## Supporting Charts & Data", ""]
        for i, img in enumerate(images, 1):
            raw_desc = (img.get("description") or "").replace("\n", " ").strip()
            alt = (raw_desc or f"{result['topic']} chart {i}").replace("[", "").replace("]", "")
            lines.append(f"![{alt}]({img['url']})")
            caption = raw_desc or "No description available"
            origin = urlparse(img["url"]).netloc
            lines.append(f"*{caption}* — {origin}")
            lines.append("")

    if include_critic and result.get("feedback"):
        lines += ["---", "", "## Critic Review", "", result["feedback"], ""]

    return "\n".join(lines)

_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\((https?://[^)\s]+)\)")

# Unicode fonts for the PDF (put the .ttf files in a "fonts" folder next to this file).
#   Required : DejaVuSans*.ttf, DejaVuSansMono.ttf
#   Optional : NotoSansSC-Regular.ttf / NotoSansSC-Bold.ttf  (Chinese / Japanese / Korean text)
FONT_DIR = Path(__file__).parent / "fonts"

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

# Characters LLMs like to emit that many fonts cannot draw -> safe equivalents.
_CHAR_MAP = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2043": "-",   # odd hyphens (non-breaking etc.)
    "\u00a0": " ", "\u202f": " ", "\u2009": " ",                  # odd spaces
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",       # zero-width characters
    "\u3010": "[", "\u3011": "]",                                 # 【 】 citation brackets
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',   # curly quotes
    "\u2026": "...",
}
_CHAR_TABLE = str.maketrans(_CHAR_MAP)


def _normalize_for_pdf(text: str, keep_cjk: bool) -> str:
    text = text.translate(_CHAR_TABLE)
    if not keep_cjk:
        text = _CJK_RE.sub("", text)  # no CJK font installed -> drop instead of black squares
    return text


def _pdf_css(use_cjk: bool) -> str:
    def face(family, file, weight="normal", style="normal"):
        return (
            f'@font-face {{ font-family: {family}; src: url("{(FONT_DIR / file).as_posix()}"); '
            f"font-weight: {weight}; font-style: {style}; }}\n"
        )

    if use_cjk:
        faces = face("Body", "NotoSansSC-Regular.ttf") + face("Body", "NotoSansSC-Bold.ttf", weight="bold")
    else:
        faces = (
            face("Body", "DejaVuSans.ttf")
            + face("Body", "DejaVuSans-Bold.ttf", weight="bold")
            + face("Body", "DejaVuSans-Oblique.ttf", style="italic")
            + face("Body", "DejaVuSans-BoldOblique.ttf", weight="bold", style="italic")
        )
    faces += face("Mono", "DejaVuSansMono.ttf")

    return faces + """
@page { size: A4; margin: 2cm; }
body { font-family: Body; font-size: 10.5pt; line-height: 1.45; color: #222; }
h1 { font-size: 22pt; margin-bottom: 8pt; }
h2 { font-size: 16pt; margin-top: 16pt; border-bottom: 1px solid #ccc; padding-bottom: 3pt; }
h3 { font-size: 13pt; margin-top: 12pt; }
code, pre { font-family: Mono; font-size: 9pt; background-color: #f3f3f3; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #bbb; padding: 4pt; font-size: 9.5pt; }
img { width: 440px; }
em { color: #555; }
"""


def _embed_image(match) -> str:
    """Download the image and inline it as a base64 JPEG (xhtml2pdf can't reliably fetch remote/webp images)."""
    alt, url = match.group(1), match.group(2)
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.thumbnail((1000, 1000))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f'<img src="data:image/jpeg;base64,{b64}" alt="{alt}" />'
    except Exception:  # noqa: BLE001
        return ""  # skip images that can't be downloaded


def build_pdf_report(result: dict, include_critic: bool = False) -> bytes:
    """Render the same Markdown report (with images) to PDF bytes."""
    md_text = build_markdown_report(result, include_critic=include_critic)

    # Replace unsupported characters; keep CJK only if a CJK font is available.
    has_cjk_font = (FONT_DIR / "NotoSansSC-Regular.ttf").exists()
    md_text = _normalize_for_pdf(md_text, keep_cjk=has_cjk_font)
    use_cjk = has_cjk_font and bool(_CJK_RE.search(md_text))  # CJK font only when needed

    md_text = _MD_IMG_RE.sub(_embed_image, md_text)
    body = md_lib.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    html_doc = (
        "<html><head><meta charset='utf-8'>"
        f"<style>{_pdf_css(use_cjk)}</style></head><body>{body}</body></html>"
    )
    out = io.BytesIO()
    status = pisa.CreatePDF(html_doc, dest=out, encoding="utf-8")
    if status.err:
        raise RuntimeError("PDF generation failed")
    return out.getvalue()


def save_result(result: dict) -> dict:
    OUTPUT_DIR.mkdir(exist_ok=True)
    slug = _slugify(result["topic"])
    md_path = OUTPUT_DIR / f"{slug}.md"
    json_path = OUTPUT_DIR / f"{slug}.json"

    md_path.write_text(build_markdown_report(result, include_critic=True), encoding="utf-8")
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"markdown": md_path, "json": json_path}


if __name__ == "__main__":
    topic_input = " ".join(sys.argv[1:]).strip() or input("\n Enter a research topic : ").strip()
    out = research_with_images(topic_input)

    print("\n" + "=" * 50)
    print("FINAL REPORT")
    print("=" * 50)
    print(out["report"])
    print("\nIMAGES")
    for img in out["images"]:
        print(f"- {img['url']}\n    {img['description'] or '(no description)'}")