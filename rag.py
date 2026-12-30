import math
import os
import re
import unicodedata
import zipfile
from xml.etree import ElementTree as ET

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(ROOT, "corpus_vi.txt")
NOTES_DIR = os.path.join(ROOT, "notes")
SUPPORTED_EXTS = (".txt", ".md", ".docx", ".pdf")
EDITABLE_EXTS = (".txt", ".md")

_RAG_CACHE = {"signature": None, "chunks": [], "df": {}, "avgdl": 1.0}
_TAG_CACHE = {}

_STOPWORDS = {
    "la", "gi", "cua", "va", "co", "cho", "trong", "khi", "khong",
    "nhu", "nao", "voi", "mot", "cac", "nhung", "ban", "minh", "toi",
    "the", "is", "are", "a", "an", "to", "of", "in", "on", "for", "what",
    "hay", "neu", "thi", "duoc", "nhieu", "rat", "nay", "kia",
}


def tokenize_list(text):
    """Tokenize Vietnamese/English text into lowercase ASCII keyword list (preserving TF)."""
    raw = (text or "").lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", raw)
    no_accent = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", no_accent)
        if tok not in _STOPWORDS
    ]


def normalize_tokens(text):
    """Unique keyword set for convenience."""
    return set(tokenize_list(text))


def _read_docx_text(path):
    """Extract plain paragraphs from a .docx file using Python stdlib only."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = []
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(texts).strip()
            if line:
                paras.append(line)
        return "\n\n".join(paras)
    except Exception:
        return ""


def _read_pdf_text(path):
    """Extract plain text from a .pdf file using pypdf, PyPDF2, or PyMuPDF if installed."""
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(path)
            pages = [(p.extract_text() or "").strip() for p in reader.pages]
            return "\n\n".join(p for p in pages if p)
        except Exception:
            continue
    try:
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            pages = [page.get_text().strip() for page in doc]
        return "\n\n".join(p for p in pages if p)
    except Exception:
        return ""


def _read_source_text(path):
    low = path.lower()
    if low.endswith(".docx"):
        return _read_docx_text(path)
    if low.endswith(".pdf"):
        return _read_pdf_text(path)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read().replace("\ufeff", "")


def _collect_sources():
    """Return list of (display_label, full_path) for corpus and notes/."""
    sources = []
    if os.path.isfile(CORPUS_PATH):
        sources.append(("corpus_vi.txt", CORPUS_PATH))
    if os.path.isdir(NOTES_DIR):
        for dirpath, _, filenames in os.walk(NOTES_DIR):
            for fname in sorted(filenames):
                if not fname.lower().endswith(SUPPORTED_EXTS):
                    continue
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, ROOT).replace("\\", "/")
                sources.append((rel, full))
    return sources


def _extract_tags_from_text(label, raw_text):
    """Extract tags from '#tags: a, b' line or filename prefix (e.g. ioe_vocab.md)."""
    tags = set()
    m = re.search(r"^\s*#?\s*tags\s*:\s*(.+)$", raw_text or "", re.IGNORECASE | re.MULTILINE)
    if m:
        for t in re.split(r"[,;\s]+", m.group(1)):
            tok = t.strip().lower().lstrip("#")
            if tok:
                tags.add(tok)
    stem = os.path.splitext(os.path.basename(label))[0].lower()
    if "_" in stem:
        prefix = stem.split("_", 1)[0].strip()
        if len(prefix) >= 2:
            tags.add(prefix)
    return sorted(tags)


def _load_index():
    """Load, deduplicate, and build Hybrid BM25 + heading index."""
    sources = _collect_sources()
    signature = tuple(
        (label, os.path.getmtime(path), os.path.getsize(path))
        for label, path in sources
        if os.path.exists(path)
    )
    if _RAG_CACHE["signature"] == signature:
        return _RAG_CACHE["chunks"], _RAG_CACHE["df"], _RAG_CACHE["avgdl"]

    seen = set()
    chunks = []
    df = {}
    total_len = 0

    for label, path in sources:
        try:
            raw = _read_source_text(path)
        except Exception:
            continue
        file_tags = _extract_tags_from_text(label, raw)
        title_tokens = normalize_tokens(os.path.splitext(os.path.basename(label))[0].replace("_", " "))
        current_heading = ""
        for block in re.split(r"\n\s*\n+", raw):
            text = block.strip()
            if len(text) < 20:
                continue
            first_line = text.splitlines()[0].strip()
            if first_line.startswith("#"):
                current_heading = first_line.lstrip("#").strip()
            key = re.sub(r"\s+", " ", text.lower())
            if key in seen:
                continue
            seen.add(key)
            toks = tokenize_list(text)
            if not toks:
                continue
            heading_tokens = normalize_tokens(current_heading) | title_tokens
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t in tf:
                df[t] = df.get(t, 0) + 1
            total_len += len(toks)
            chunks.append({
                "source": label,
                "heading": current_heading,
                "tags": file_tags,
                "text": text,
                "excerpt": re.sub(r"\s+", " ", text)[:180],
                "tf": tf,
                "heading_tokens": heading_tokens,
                "len": len(toks),
            })

    avgdl = (total_len / len(chunks)) if chunks else 1.0
    _RAG_CACHE["signature"] = signature
    _RAG_CACHE["chunks"] = chunks
    _RAG_CACHE["df"] = df
    _RAG_CACHE["avgdl"] = avgdl
    return chunks, df, avgdl


def search_rag(query, top_k=2, min_score=0.5, k1=1.5, b=0.75, tag=None):
    """Hybrid BM25 + heading/title boost ranking."""
    q_tokens = normalize_tokens(query)
    if not q_tokens:
        return []

    chunks, df, avgdl = _load_index()
    n_docs = len(chunks)
    if n_docs == 0:
        return []

    tag_filter = (tag or "").strip().lower().lstrip("#")
    scored = []
    for item in chunks:
        if tag_filter and tag_filter not in item.get("tags", []):
            continue
        tf = item["tf"]
        matched = [t for t in q_tokens if t in tf]
        if not matched:
            continue
        if len(q_tokens) >= 3 and len(matched) < 2:
            continue
        dl = item["len"]
        score = 0.0
        for t in matched:
            freq = tf[t]
            doc_freq = df.get(t, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-9)
        # Heading / filename boost for structured notes
        h_overlap = len(q_tokens & item.get("heading_tokens", set()))
        if h_overlap > 0:
            score += 0.85 * h_overlap
        if score >= min_score:
            scored.append((round(score, 3), len(matched), item))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [
        {
            "source": item["source"],
            "heading": item["heading"],
            "tags": item["tags"],
            "text": item["text"],
            "excerpt": item["excerpt"],
            "score": score,
        }
        for score, _, item in scored[:top_k]
    ]


def grep_notes(keyword, max_hits=12):
    """Case-insensitive substring search across corpus_vi.txt and notes/."""
    needle = (keyword or "").strip().lower()
    if len(needle) < 2:
        return "Từ khóa tìm kiếm quá ngắn (tối thiểu 2 ký tự)."

    hits = []
    for label, path in _collect_sources():
        try:
            text = _read_source_text(path)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    hits.append(f"- {label}:{lineno}: {line.strip()[:160]}")
                    if len(hits) >= max_hits:
                        break
        except Exception:
            continue
        if len(hits) >= max_hits:
            break

    if not hits:
        return f"Không tìm thấy '{keyword}' trong corpus_vi.txt hoặc notes/."
    return f"Kết quả tìm '{keyword}' ({len(hits)} dòng):\n" + "\n".join(hits)


def _safe_note_path(name):
    os.makedirs(NOTES_DIR, exist_ok=True)
    base = os.path.realpath(NOTES_DIR)
    clean = os.path.basename(str(name or "").strip())
    if not clean or not clean.lower().endswith(EDITABLE_EXTS):
        return None
    target = os.path.realpath(os.path.join(base, clean))
    if not target.startswith(base + os.sep):
        return None
    return target


def list_notes(tag=None):
    os.makedirs(NOTES_DIR, exist_ok=True)
    tag_filter = (tag or "").strip().lower().lstrip("#")
    items = []
    for fname in sorted(os.listdir(NOTES_DIR)):
        full = os.path.join(NOTES_DIR, fname)
        if os.path.isfile(full) and fname.lower().endswith(SUPPORTED_EXTS):
            tags = []
            if fname.lower().endswith(EDITABLE_EXTS):
                st = os.stat(full)
                sig = (st.st_mtime, st.st_size)
                cached = _TAG_CACHE.get(fname)
                if cached and cached[0] == sig:
                    tags = cached[1]
                else:
                    try:
                        raw = _read_source_text(full)
                    except Exception:
                        raw = ""
                    tags = _extract_tags_from_text(fname, raw)
                    _TAG_CACHE[fname] = (sig, tags)
            else:
                tags = _extract_tags_from_text(fname, "")
            if tag_filter and tag_filter not in tags:
                continue
            items.append({
                "name": fname,
                "size_bytes": os.path.getsize(full),
                "editable": fname.lower().endswith(EDITABLE_EXTS),
                "tags": tags,
            })
    return items


def read_note(name):
    path = _safe_note_path(name)
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def save_note(name, content):
    path = _safe_note_path(name)
    if not path:
        return None
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(content or ""))
    os.replace(tmp, path)
    _RAG_CACHE["signature"] = None
    return os.path.basename(path)


def delete_note(name):
    path = _safe_note_path(name)
    if not path or not os.path.isfile(path):
        return False
    os.remove(path)
    _RAG_CACHE["signature"] = None
    return True
