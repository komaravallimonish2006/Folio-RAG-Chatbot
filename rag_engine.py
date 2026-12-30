"""Self-contained Hybrid RAG engine with optional Gemini API integration.

Supports:
- Document ingestion: PDF, Markdown, TXT, CSV, JSON
- Structure-aware chunking with configurable chunk size and overlap
- Hybrid retrieval: BM25 lexical + TF-IDF cosine (+ optional Gemini embeddings)
- Grounded streaming generation: Local extractive synthesis OR live Gemini API
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generator, Iterable

import numpy as np
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".csv", ".json"}

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "had", "has", "have", "how", "i", "in", "is", "it",
    "its", "me", "my", "of", "on", "or", "our", "should", "so", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your", "about", "into",
    "also", "any", "all", "some", "more", "most", "much", "many", "very",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._+-]*", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(\[-])")

AVAILABLE_GEMINI_MODELS = [
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash Lite",
        "badge": "Fast",
        "description": "Ultra-fast, reliable streaming answers grounded in your documents.",
    },
    {
        "id": "gemini-3-flash-preview",
        "label": "Gemini 3 Flash",
        "badge": "Balanced",
        "description": "Stronger synthesis and reasoning across multiple documents.",
    },
    {
        "id": "gemini-3.8-flash",
        "label": "Gemini 3.8 Flash",
        "badge": "Pro Fast",
        "description": "Next-gen fast model (availability may vary during peak demand).",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen",
        "badge": "Reasoning",
        "description": "Highest-depth reasoning for complex multi-document questions.",
    },
]


def tokenize(text: str, remove_stop: bool = True) -> list[str]:
    tokens = [t.lower().strip("._-") for t in TOKEN_RE.findall(text)]
    tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
    if remove_stop:
        filtered = [t for t in tokens if t not in STOP_WORDS]
        return filtered if filtered else tokens
    return tokens


def make_bigrams(tokens: list[str]) -> list[str]:
    if len(tokens) < 2:
        return []
    return [f"{tokens[i]}::{tokens[i + 1]}" for i in range(len(tokens) - 1)]


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    section: str = ""
    page: int | None = None
    char_count: int = 0
    token_estimate: int = 0
    embedding: list[float] | None = None


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    stored_path: str
    extension: str
    size_bytes: int
    chunk_count: int
    enabled: bool = True
    is_sample: bool = False
    uploaded_at: float = field(default_factory=time.time)
    page_count: int | None = None


@dataclass
class EngineSettings:
    mode: str = "local"  # "local" | "gemini"
    model: str = "gemini-3.5-flash-lite"
    top_k: int = 5
    chunk_size: int = 650
    chunk_overlap: int = 100
    strict_grounding: bool = True
    use_gemini_embeddings: bool = False
    temperature: float = 0.2


def _extract_sections_from_markdown_or_text(text: str) -> list[tuple[str, int | None, str]]:
    """Split text into (section_title, page, body) blocks."""
    lines = text.splitlines()
    blocks: list[tuple[str, int | None, str]] = []
    current_section = ""
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            blocks.append((current_section, None, content))
        buffer.clear()

    heading_re = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")
    for line in lines:
        match = heading_re.match(line)
        if match:
            flush()
            current_section = match.group(2).strip()
            buffer.append(current_section)
        else:
            buffer.append(line)
    flush()
    return blocks if blocks else [("", None, text.strip())]


def parse_document(file_path: Path) -> tuple[list[tuple[str, int | None, str]], int | None]:
    """Parse a supported document into (section, page, text) blocks and optional page count."""
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        blocks: list[tuple[str, int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = (page.extract_text() or "").strip()
            if raw:
                cleaned = re.sub(r"[ \t]+", " ", raw)
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
                blocks.append((f"Page {idx}", idx, cleaned))
        return blocks, len(reader.pages)

    if ext in {".md", ".txt"}:
        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            return [], None
        return _extract_sections_from_markdown_or_text(content), None

    if ext == ".csv":
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(raw))
        rows: list[str] = []
        if reader.fieldnames:
            for i, row in enumerate(reader, start=1):
                pairs = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip()]
                if pairs:
                    rows.append(f"Row {i} — " + " | ".join(pairs))
        else:
            for i, line in enumerate(raw.splitlines(), start=1):
                if line.strip():
                    rows.append(f"Row {i}: {line.strip()}")
        if not rows:
            return [], None
        group_size = 8
        blocks = []
        for start in range(0, len(rows), group_size):
            end = min(start + group_size, len(rows))
            blocks.append((f"Rows {start + 1}-{end}", None, "\n".join(rows[start:end])))
        return blocks, None

    if ext == ".json":
        raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return [], None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return [("JSON Content", None, raw)], None
        if isinstance(data, list):
            blocks = []
            for idx, item in enumerate(data, start=1):
                blocks.append((f"Item {idx}", None, json.dumps(item, indent=2, ensure_ascii=False)))
            return blocks, None
        return [("JSON Data", None, json.dumps(data, indent=2, ensure_ascii=False))], None

    raise ValueError(f"Unsupported file extension: {ext}")


def chunk_blocks(
    blocks: list[tuple[str, int | None, str]],
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Chunk parsed blocks cleanly along paragraph/line boundaries with overlap."""
    chunk_size = max(250, min(2000, chunk_size))
    chunk_overlap = max(0, min(chunk_size // 2, chunk_overlap))
    results: list[dict[str, Any]] = []

    for section, page, text in blocks:
        text = text.strip()
        if not text:
            continue
        if len(text) <= chunk_size:
            results.append({"text": text, "section": section, "page": page})
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= chunk_size:
                units.append(para)
            else:
                lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
                if len(lines) > 1 and all(len(ln) <= chunk_size for ln in lines):
                    units.extend(lines)
                else:
                    sentences = SENTENCE_SPLIT_RE.split(para)
                    for sent in sentences:
                        sent = sent.strip()
                        if not sent:
                            continue
                        if len(sent) <= chunk_size:
                            units.append(sent)
                        else:
                            step = max(100, chunk_size - chunk_overlap)
                            for start in range(0, len(sent), step):
                                piece = sent[start : start + chunk_size].strip()
                                if piece:
                                    units.append(piece)

        current = ""
        for unit in units:
            separator = "\n\n" if current and not unit.startswith("-") else "\n"
            candidate = f"{current}{separator}{unit}" if current else unit
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    results.append({"text": current.strip(), "section": section, "page": page})
                    if chunk_overlap > 0:
                        tail = current[-chunk_overlap:].strip()
                        first_space = tail.find(" ")
                        if 0 < first_space < len(tail) // 2:
                            tail = tail[first_space + 1 :].strip()
                        current = f"{tail}\n{unit}".strip() if tail else unit
                    else:
                        current = unit
                else:
                    results.append({"text": unit[:chunk_size].strip(), "section": section, "page": page})
                    current = unit[chunk_size - chunk_overlap :].strip()
        if current.strip():
            results.append({"text": current.strip(), "section": section, "page": page})

    return results


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^a-zA-Z0-9._ -]+", "_", base).strip(" ._")
    return cleaned or f"document_{uuid.uuid4().hex[:6]}.txt"


class RAGEngine:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.sample_dir = base_dir / "sample_docs"
        # Vercel serverless deployments have a read-only bundle filesystem; use /tmp for runtime writes
        if os.getenv("VERCEL"):
            self.data_dir = Path("/tmp/folio_data")
        else:
            self.data_dir = base_dir / "data"
        self.uploads_dir = self.data_dir / "uploads"
        self.index_path = self.data_dir / "index.json"

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[ChunkRecord] = []
        self.settings = EngineSettings()

        # Runtime-only API key (never written to index.json)
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        self._runtime_api_key: str = ""
        self._env_api_key: str = env_key.strip()
        if self._env_api_key:
            self.settings.mode = "gemini"

        # Lexical index caches
        self._chunk_tokens: list[list[str]] = []
        self._chunk_tf: list[Counter[str]] = []
        self._chunk_bigrams: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._bigram_idf: dict[str, float] = {}
        self._avg_dl: float = 1.0

        self._load_index()
        if not self.documents and self.sample_dir.exists():
            self.seed_sample_docs()

    # ── API Key / Status ──────────────────────────────────────────────────
    def get_api_key(self) -> str:
        return (self._runtime_api_key or self._env_api_key).strip()

    def has_api_key(self) -> bool:
        return bool(self.get_api_key())

    def api_key_source(self) -> str:
        if self._runtime_api_key:
            return "session"
        if self._env_api_key:
            return "env"
        return "none"

    def set_runtime_api_key(self, key: str) -> None:
        self._runtime_api_key = key.strip()

    def get_public_settings(self) -> dict[str, Any]:
        return {
            **asdict(self.settings),
            "has_api_key": self.has_api_key(),
            "api_key_source": self.api_key_source(),
            "effective_mode": "gemini" if (self.settings.mode == "gemini" and self.has_api_key()) else "local",
            "available_models": AVAILABLE_GEMINI_MODELS,
            "total_documents": len(self.documents),
            "enabled_documents": sum(1 for d in self.documents.values() if d.enabled),
            "total_chunks": len(self.chunks),
            "embedded_chunks": sum(1 for c in self.chunks if c.embedding),
        }

    def update_settings(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        reindexed = False
        old_size = self.settings.chunk_size
        old_overlap = self.settings.chunk_overlap

        if "api_key" in payload and payload["api_key"] is not None:
            raw_key = str(payload["api_key"]).strip()
            if raw_key == "__CLEAR__":
                self._runtime_api_key = ""
            elif raw_key:
                self._runtime_api_key = raw_key

        if "mode" in payload and payload["mode"] in {"local", "gemini"}:
            self.settings.mode = payload["mode"]
        if "model" in payload and any(m["id"] == payload["model"] for m in AVAILABLE_GEMINI_MODELS):
            self.settings.model = payload["model"]
        if "top_k" in payload:
            self.settings.top_k = max(1, min(12, int(payload["top_k"])))
        if "chunk_size" in payload:
            self.settings.chunk_size = max(250, min(1600, int(payload["chunk_size"])))
        if "chunk_overlap" in payload:
            self.settings.chunk_overlap = max(0, min(self.settings.chunk_size // 2, int(payload["chunk_overlap"])))
        if "strict_grounding" in payload:
            self.settings.strict_grounding = bool(payload["strict_grounding"])
        if "use_gemini_embeddings" in payload:
            self.settings.use_gemini_embeddings = bool(payload["use_gemini_embeddings"])
        if "temperature" in payload:
            self.settings.temperature = max(0.0, min(1.0, float(payload["temperature"])))

        if self.settings.chunk_size != old_size or self.settings.chunk_overlap != old_overlap:
            self.reindex_all()
            reindexed = True
        else:
            self._save_index()

        if self.settings.use_gemini_embeddings and self.has_api_key():
            self._ensure_embeddings_for_chunks()

        return self.get_public_settings(), reindexed

    # ── Persistence & Indexing ────────────────────────────────────────────
    def _load_index(self) -> None:
        if not self.index_path.exists():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return

        saved_settings = raw.get("settings") or {}
        for field_name in (
            "mode", "model", "top_k", "chunk_size", "chunk_overlap",
            "strict_grounding", "use_gemini_embeddings", "temperature",
        ):
            if field_name in saved_settings:
                setattr(self.settings, field_name, saved_settings[field_name])

        # Automatically prefer Gemini API when an env key is loaded; else fall back cleanly
        if self._env_api_key:
            self.settings.mode = "gemini"
            if self.settings.model == "gemini-3.8-flash":
                self.settings.model = "gemini-3.5-flash-lite"
        elif not self.has_api_key() and self.settings.mode == "gemini":
            self.settings.mode = "local"

        self.documents = {}
        for d in raw.get("documents", []):
            path = Path(d["stored_path"])
            if path.exists():
                self.documents[d["doc_id"]] = DocumentRecord(**d)

        valid_ids = set(self.documents.keys())
        self.chunks = [
            ChunkRecord(**c) for c in raw.get("chunks", []) if c.get("doc_id") in valid_ids
        ]
        self._rebuild_lexical_index()

    def _save_index(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "settings": asdict(self.settings),
            "documents": [asdict(d) for d in self.documents.values()],
            "chunks": [asdict(c) for c in self.chunks],
        }
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def _rebuild_lexical_index(self) -> None:
        n = len(self.chunks)
        self._chunk_tokens = []
        self._chunk_tf = []
        self._chunk_bigrams = []
        df: Counter[str] = Counter()
        bdf: Counter[str] = Counter()

        for chunk in self.chunks:
            # Weight section titles slightly by appending them once
            enriched = f"{chunk.section} {chunk.text}" if chunk.section else chunk.text
            tokens = tokenize(enriched)
            bigrams = make_bigrams(tokens)
            tf = Counter(tokens)
            btf = Counter(bigrams)

            self._chunk_tokens.append(tokens)
            self._chunk_tf.append(tf)
            self._chunk_bigrams.append(btf)

            for term in tf:
                df[term] += 1
            for bg in btf:
                bdf[bg] += 1

        self._idf = {
            term: math.log((n - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        } if n else {}

        self._bigram_idf = {
            bg: math.log((n - count + 0.5) / (count + 0.5) + 1.0)
            for bg, count in bdf.items()
        } if n else {}

        total_len = sum(len(t) for t in self._chunk_tokens)
        self._avg_dl = (total_len / n) if n else 1.0

    # ── Document Operations ───────────────────────────────────────────────
    def seed_sample_docs(self) -> list[dict[str, Any]]:
        added: list[dict[str, Any]] = []
        existing_names = {d.filename for d in self.documents.values()}
        if not self.sample_dir.exists():
            return added
        for src in sorted(self.sample_dir.iterdir()):
            if src.is_file() and src.suffix.lower() in SUPPORTED_EXTENSIONS and src.name not in existing_names:
                raw_bytes = src.read_bytes()
                doc = self.ingest_bytes(src.name, raw_bytes, is_sample=True)
                added.append(asdict(doc))
        return added

    def ingest_bytes(self, filename: str, content: bytes, is_sample: bool = False) -> DocumentRecord:
        safe_name = _safe_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        doc_id = uuid.uuid4().hex[:10]
        dest = (self.uploads_dir / f"{doc_id}_{safe_name}").resolve()
        uploads_root = self.uploads_dir.resolve()
        if uploads_root not in dest.parents:
            raise ValueError("Invalid upload filename.")
        if ext == ".pdf" and not content.startswith(b"%PDF-"):
            raise ValueError("Uploaded file is not a valid PDF document.")
        if ext in {".md", ".txt", ".csv", ".json"} and b"\x00" in content[:4096]:
            raise ValueError("Binary content is not allowed for text documents.")
        dest.write_bytes(content)

        try:
            blocks, page_count = parse_document(dest)
            raw_chunks = chunk_blocks(
                blocks,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if not raw_chunks:
                raise ValueError("No readable text could be extracted from this file.")
        except Exception:
            if dest.exists():
                dest.unlink()
            raise

        new_chunks: list[ChunkRecord] = []
        for idx, rc in enumerate(raw_chunks):
            text = rc["text"]
            new_chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc_id}_c{idx}",
                    doc_id=doc_id,
                    filename=safe_name,
                    chunk_index=idx,
                    text=text,
                    section=rc["section"] or "",
                    page=rc["page"],
                    char_count=len(text),
                    token_estimate=max(1, round(len(text) / 4)),
                )
            )

        doc = DocumentRecord(
            doc_id=doc_id,
            filename=safe_name,
            stored_path=str(dest),
            extension=ext.lstrip("."),
            size_bytes=len(content),
            chunk_count=len(new_chunks),
            enabled=True,
            is_sample=is_sample,
            page_count=page_count,
        )

        self.documents[doc_id] = doc
        self.chunks.extend(new_chunks)
        self._rebuild_lexical_index()

        if self.settings.use_gemini_embeddings and self.has_api_key():
            self._embed_chunks(new_chunks)

        self._save_index()
        return doc

    def reindex_all(self) -> None:
        new_all_chunks: list[ChunkRecord] = []
        for doc in list(self.documents.values()):
            path = Path(doc.stored_path)
            if not path.exists():
                del self.documents[doc.doc_id]
                continue
            try:
                blocks, page_count = parse_document(path)
                raw_chunks = chunk_blocks(
                    blocks,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                doc.page_count = page_count
                doc.chunk_count = len(raw_chunks)
                for idx, rc in enumerate(raw_chunks):
                    text = rc["text"]
                    new_all_chunks.append(
                        ChunkRecord(
                            chunk_id=f"{doc.doc_id}_c{idx}",
                            doc_id=doc.doc_id,
                            filename=doc.filename,
                            chunk_index=idx,
                            text=text,
                            section=rc["section"] or "",
                            page=rc["page"],
                            char_count=len(text),
                            token_estimate=max(1, round(len(text) / 4)),
                        )
                    )
            except Exception:
                continue

        self.chunks = new_all_chunks
        self._rebuild_lexical_index()
        self._save_index()

    def set_document_enabled(self, doc_id: str, enabled: bool) -> DocumentRecord | None:
        doc = self.documents.get(doc_id)
        if not doc:
            return None
        doc.enabled = bool(enabled)
        self._save_index()
        return doc

    def delete_document(self, doc_id: str) -> bool:
        doc = self.documents.pop(doc_id, None)
        if not doc:
            return False
        path = Path(doc.stored_path)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._rebuild_lexical_index()
        self._save_index()
        return True

    def list_documents(self) -> list[dict[str, Any]]:
        docs = sorted(self.documents.values(), key=lambda d: d.uploaded_at, reverse=True)
        return [asdict(d) for d in docs]

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "section": c.section,
                "page": c.page,
                "char_count": c.char_count,
                "token_estimate": c.token_estimate,
                "has_embedding": bool(c.embedding),
            }
            for c in self.chunks
            if c.doc_id == doc_id
        ]

    # ── Optional Gemini Embeddings ────────────────────────────────────────
    def _make_genai_client(self):
        from google import genai
        from google.genai import types
        return genai.Client(
            api_key=self.get_api_key(),
            http_options=types.HttpOptions(timeout=25000),
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts or not self.has_api_key():
            return []
        client = self._make_genai_client()
        vectors: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
            )
            for emb in resp.embeddings or []:
                vectors.append(list(emb.values or []))
        return vectors

    def _embed_chunks(self, target_chunks: list[ChunkRecord]) -> None:
        if not target_chunks:
            return
        try:
            texts = [c.text for c in target_chunks]
            vectors = self._embed_texts(texts)
            if len(vectors) == len(target_chunks):
                for c, vec in zip(target_chunks, vectors):
                    c.embedding = vec
        except Exception:
            # Gracefully stay on hybrid lexical+TF-IDF if embedding call fails
            pass

    def _ensure_embeddings_for_chunks(self) -> None:
        missing = [c for c in self.chunks if not c.embedding]
        if missing:
            self._embed_chunks(missing)
            self._save_index()

    # ── Hybrid Retrieval ──────────────────────────────────────────────────
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        active_doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.chunks:
            return []

        k = top_k if top_k is not None else self.settings.top_k
        k = max(1, min(12, k))

        if active_doc_ids is not None:
            allowed_docs = set(active_doc_ids)
        else:
            allowed_docs = {d.doc_id for d in self.documents.values() if d.enabled}

        if not allowed_docs:
            return []

        q_tokens = tokenize(query)
        q_bigrams = make_bigrams(q_tokens)
        q_tf = Counter(q_tokens)
        q_btf = Counter(q_bigrams)
        query_lower = query.lower().strip()

        # Precompute query TF-IDF vector norm
        q_weights = {t: (1 + math.log(c)) * self._idf.get(t, 1.0) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        # Optional dense query embedding
        dense_q_vec: np.ndarray | None = None
        if self.settings.use_gemini_embeddings and self.has_api_key():
            if any(c.embedding and c.doc_id in allowed_docs for c in self.chunks):
                try:
                    vecs = self._embed_texts([query])
                    if vecs and vecs[0]:
                        arr = np.asarray(vecs[0], dtype=np.float32)
                        norm = np.linalg.norm(arr)
                        if norm > 0:
                            dense_q_vec = arr / norm
                except Exception:
                    dense_q_vec = None

        k1, b = 1.5, 0.75
        scored: list[dict[str, Any]] = []

        for i, chunk in enumerate(self.chunks):
            if chunk.doc_id not in allowed_docs:
                continue

            tf = self._chunk_tf[i]
            btf = self._chunk_bigrams[i]
            dl = max(1, len(self._chunk_tokens[i]))

            # 1. BM25 score
            bm25 = 0.0
            matched_terms: list[str] = []
            for term in q_tf:
                freq = tf.get(term, 0)
                if freq > 0:
                    matched_terms.append(term)
                    idf = self._idf.get(term, 0.5)
                    denom = freq + k1 * (1.0 - b + b * dl / self._avg_dl)
                    bm25 += idf * (freq * (k1 + 1.0)) / denom

            # Bigram phrase bonus
            bg_bonus = 0.0
            for bg in q_btf:
                freq = btf.get(bg, 0)
                if freq > 0:
                    bg_bonus += 0.65 * self._bigram_idf.get(bg, 1.0)

            # Exact substring match bonus
            if len(query_lower) >= 4 and query_lower in chunk.text.lower():
                bg_bonus += 1.5

            # 2. TF-IDF Cosine similarity
            dot = 0.0
            d_sq = 0.0
            for term, freq in tf.items():
                w = (1 + math.log(freq)) * self._idf.get(term, 0.5)
                d_sq += w * w
                if term in q_weights:
                    dot += w * q_weights[term]
            tfidf_cos = dot / ((math.sqrt(d_sq) or 1.0) * q_norm) if d_sq > 0 else 0.0

            # 3. Optional dense embedding cosine similarity
            dense_cos = 0.0
            if dense_q_vec is not None and chunk.embedding:
                c_arr = np.asarray(chunk.embedding, dtype=np.float32)
                c_norm = np.linalg.norm(c_arr)
                if c_norm > 0 and c_arr.shape == dense_q_vec.shape:
                    dense_cos = float(np.dot(dense_q_vec, c_arr / c_norm))

            if bm25 == 0.0 and tfidf_cos == 0.0 and dense_cos <= 0.15:
                continue

            scored.append({
                "chunk_index_global": i,
                "chunk": chunk,
                "raw_bm25": bm25 + bg_bonus,
                "tfidf_cos": tfidf_cos,
                "dense_cos": dense_cos,
                "matched_terms": sorted(set(matched_terms)),
            })

        if not scored:
            return []

        max_bm25 = max((s["raw_bm25"] for s in scored), default=1.0) or 1.0
        max_tfidf = max((s["tfidf_cos"] for s in scored), default=1.0) or 1.0

        results: list[dict[str, Any]] = []
        for s in scored:
            norm_bm25 = s["raw_bm25"] / max_bm25
            norm_tfidf = s["tfidf_cos"] / max_tfidf
            if dense_q_vec is not None and s["dense_cos"] > 0:
                combined = 0.35 * norm_bm25 + 0.15 * norm_tfidf + 0.50 * max(0.0, s["dense_cos"])
                semantic_score = s["dense_cos"]
            else:
                combined = 0.62 * norm_bm25 + 0.38 * norm_tfidf
                semantic_score = s["tfidf_cos"]

            # Confidence percentage scaled sensibly from raw lexical coverage + combined rank
            coverage = len(s["matched_terms"]) / max(1, len(set(q_tokens)))
            confidence = min(0.99, max(0.18, 0.55 * combined + 0.45 * coverage))

            c: ChunkRecord = s["chunk"]
            results.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "section": c.section,
                "page": c.page,
                "text": c.text,
                "score": round(confidence, 3),
                "bm25_score": round(norm_bm25, 3),
                "vector_score": round(semantic_score, 3),
                "matched_terms": s["matched_terms"],
                "retriever": "hybrid-dense" if (dense_q_vec is not None and s["dense_cos"] > 0) else "hybrid-bm25-tfidf",
            })

        results.sort(key=lambda r: r["score"], reverse=True)
        top = results[:k]
        for rank, item in enumerate(top, start=1):
            item["citation_id"] = rank
        return top

    # ── Grounded Generation (Streaming SSE events) ────────────────────────
    def _build_local_extractive_answer(
        self,
        query: str,
        sources: list[dict[str, Any]],
        strict_grounding: bool,
    ) -> str:
        if not sources:
            if not self.documents:
                return (
                    "Your knowledge base is empty right now. Upload a PDF, Markdown, TXT, CSV, "
                    "or JSON file using the **+** button below or the **Sources** drawer, and I'll "
                    "answer questions directly from it."
                )
            return (
                "I couldn't find any matching passages in your active documents for that question. "
                "Try rephrasing with keywords from your files, enabling more documents in the "
                "**Sources** drawer, or switching to **Gemini API** mode in Settings."
            )

        q_tokens = set(tokenize(query))
        candidate_lines: list[tuple[float, int, str]] = []
        seen_norm: set[str] = set()

        for src in sources:
            cid = src["citation_id"]
            text = src["text"]
            # Split into clean bullet/sentence units
            raw_parts: list[str] = []
            for block in text.splitlines():
                stripped = block.strip()
                if not stripped:
                    continue
                if stripped.startswith(("-", "*", "•")) or re.match(r"^\d+\.\s", stripped):
                    cleaned = re.sub(r"^(?:[-*•]\s+|\d+\.\s+)", "", stripped).strip()
                    if cleaned:
                        raw_parts.append(cleaned)
                else:
                    for s in SENTENCE_SPLIT_RE.split(stripped):
                        if s.strip():
                            raw_parts.append(s.strip())

            for part in raw_parts:
                # Skip tiny heading-only fragments or bare section title headers
                if len(part) < 22 or part.startswith("#"):
                    continue
                is_heading_like = (
                    len(part) < 65
                    and not part.endswith((".", "!", "?", ":"))
                    and ":" not in part
                    and not re.search(r"\d+%|\$\d+", part)
                )
                norm = re.sub(r"\W+", " ", part.lower()).strip()
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)

                p_tokens = set(tokenize(part))
                overlap = len(q_tokens & p_tokens)
                # Favor informative full sentences with exact keyword overlap + parent chunk rank
                line_score = overlap * 1.4 + src["score"] * 1.8 - (1.8 if is_heading_like else 0.0)
                if not is_heading_like and (overlap > 0 or len(candidate_lines) < 3):
                    candidate_lines.append((line_score, cid, part))

        candidate_lines.sort(key=lambda item: item[0], reverse=True)
        selected = candidate_lines[:6]

        if not selected:
            first = sources[0]
            return (
                f"Based on **{first['filename']}**, here is the closest matching passage [{first['citation_id']}]:\n\n"
                f"> {first['text'].strip()[:500]}"
            )

        lead_score, lead_cid, lead_text = selected[0]
        body_lines: list[str] = [f"{lead_text} [{lead_cid}]"]

        supporting = selected[1:5]
        if supporting:
            body_lines.append("")
            body_lines.append("### Supporting details")
            for _, cid, txt in supporting:
                body_lines.append(f"- {txt} [{cid}]")

        unique_docs = []
        for s in sources:
            if s["filename"] not in unique_docs:
                unique_docs.append(s["filename"])
        doc_summary = ", ".join(f"`{name}`" for name in unique_docs[:4])
        body_lines.append("")
        body_lines.append(
            f"*Retrieved in **Local Hybrid RAG** mode from {doc_summary}. "
            "Add a Gemini API key in **Settings** for full conversational synthesis.*"
        )
        return "\n".join(body_lines)

    def stream_chat(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        active_doc_ids: list[str] | None = None,
        top_k: int | None = None,
        mode: str | None = None,
        model: str | None = None,
        strict_grounding: bool | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        t0 = time.perf_counter()
        requested_mode = mode or self.settings.mode
        chosen_model = model or self.settings.model
        grounding = self.settings.strict_grounding if strict_grounding is None else strict_grounding
        effective_mode = "gemini" if (requested_mode == "gemini" and self.has_api_key()) else "local"

        sources = self.retrieve(message, top_k=top_k, active_doc_ids=active_doc_ids)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

        yield {
            "type": "sources",
            "sources": sources,
            "retrieval_ms": retrieval_ms,
            "mode": effective_mode,
            "model": chosen_model if effective_mode == "gemini" else "local-hybrid-rag",
        }

        if effective_mode == "gemini":
            yield from self._stream_gemini_response(
                message=message,
                history=history or [],
                sources=sources,
                model=chosen_model,
                strict_grounding=grounding,
                t0=t0,
                retrieval_ms=retrieval_ms,
            )
            return

        # Local extractive streaming response
        full_text = self._build_local_extractive_answer(message, sources, grounding)
        words = full_text.split(" ")
        chunk_buf: list[str] = []
        for idx, word in enumerate(words):
            chunk_buf.append(word)
            if len(chunk_buf) >= 3 or idx == len(words) - 1:
                piece = " ".join(chunk_buf)
                if idx < len(words) - 1:
                    piece += " "
                chunk_buf.clear()
                yield {"type": "token", "text": piece}
                time.sleep(0.018)

        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield {
            "type": "done",
            "mode": "local",
            "model": "local-hybrid-rag",
            "retrieval_ms": retrieval_ms,
            "total_ms": total_ms,
            "source_count": len(sources),
        }

    def _stream_gemini_response(
        self,
        message: str,
        history: list[dict[str, str]],
        sources: list[dict[str, Any]],
        model: str,
        strict_grounding: bool,
        t0: float,
        retrieval_ms: float,
    ) -> Generator[dict[str, Any], None, None]:
        from google.genai import types

        if sources:
            context_blocks = []
            for s in sources:
                loc_parts = [s["filename"]]
                if s.get("page"):
                    loc_parts.append(f"p. {s['page']}")
                if s.get("section"):
                    loc_parts.append(s["section"])
                header = f"[{s['citation_id']}] {' — '.join(loc_parts)}"
                context_blocks.append(f"{header}\n{s['text']}")
            context_text = "\n\n---\n\n".join(context_blocks)
        else:
            context_text = "No matching passages were retrieved from the active documents."

        grounding_rule = (
            "Answer strictly using the retrieved document context below. "
            "If the context does not contain the answer, clearly say you cannot find it in the active documents."
            if strict_grounding
            else "Prioritize the retrieved document context below. If a detail is missing, explicitly note that it is not in the uploaded documents before answering briefly from general knowledge."
        )

        system_instruction = (
            "You are Folio, a concise, accurate document assistant.\n"
            f"{grounding_rule}\n"
            "Always cite specific claims inline using bracketed source numbers like [1] or [2]. "
            "Use clean Markdown formatting (short paragraphs, bullet points, bold key terms, tables when comparing).\n"
            "Never invent citations or quote numbers that are not present in the context."
        )

        contents: list[types.Content] = []
        for turn in history[-8:]:
            role = "user" if turn.get("role") == "user" else "model"
            text = (turn.get("content") or "").strip()
            if text:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        user_prompt = (
            f"Retrieved Context:\n{context_text}\n\n"
            f"User Question:\n{message}"
        )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        try:
            client = self._make_genai_client()
            stream = client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self.settings.temperature,
                ),
            )
            for chunk in stream:
                if getattr(chunk, "text", None):
                    yield {"type": "token", "text": chunk.text}

            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            yield {
                "type": "done",
                "mode": "gemini",
                "model": model,
                "retrieval_ms": retrieval_ms,
                "total_ms": total_ms,
                "source_count": len(sources),
            }
        except Exception:
            yield {
                "type": "error",
                "message": f"Unable to generate a response from {model} right now. Please try again or switch models.",
            }

    def test_api_key(self, api_key: str | None = None, model: str | None = None) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        key = (api_key or self.get_api_key()).strip()
        if not key:
            return {"ok": False, "message": "No API key provided."}
        chosen_model = model or self.settings.model
        try:
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=20000),
            )
            resp = client.models.generate_content(
                model=chosen_model,
                contents="Reply with OK.",
            )
            return {
                "ok": True,
                "model": chosen_model,
                "message": f"Connected to {chosen_model} ({(resp.text or 'OK').strip()[:24]}).",
            }
        except Exception:
            return {
                "ok": False,
                "message": "Could not connect with the provided API key and model. Check the key and model availability.",
            }
