#!/usr/bin/env python3
"""
Godot Engine Documentation → ChromaDB Vector Embeddings Pipeline
================================================================
1. Clones/pulls the latest godot-docs repo from GitHub
2. Parses all .rst files, extracts sections & metadata
3. Chunks each section into 128-token pieces with 32-token overlap
4. Embeds every chunk with sentence-transformers
5. Persists everything (embeddings + metadata) into ChromaDB under ./embeddings/
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import chromadb
import tiktoken
from chromadb.api.types import Metadata
from git import GitCommandError, Repo
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GODOT_DOCS_REPO = "https://github.com/godotengine/godot-docs.git"
DOCS_CLONE_DIR = Path("./godot-docs")
EMBEDDINGS_DIR = Path("./embeddings")
CHROMA_COLLECTION = "godot_docs"

# Chunk size & overlap — chosen via grid-search sweep (see chunk_sweep_results.csv).
# Sweep range: 128–512 tokens × 0–128 overlap on 69 test queries (200 docs).
# Winning config: 128 / 32 → hit@5=0.681, MRR=0.612.
# Note: all-MiniLM-L6-v2 has a 256-token context window — chunks >256 get truncated.
CHUNK_SIZE_TOKENS = 128  # optimal from sweep
CHUNK_OVERLAP = 32  # optimal from sweep

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, fast, good quality
TOKENIZER_MODEL = "cl100k_base"  # works well for code + English

RST_EXTENSIONS = {".rst"}

# Directories inside the repo we should skip (templates, CI, etc.)
SKIP_DIRS = {
    ".git",
    "_templates",
    "_static",
    "_build",
    "venv",
    "__pycache__",
}

# Regexes for RST structure ------------------------------------------------
RST_SECTION_RE = re.compile(r"^(={3,}|-{3,}|~{3,}|\^{3,}|'{3,}|\"{3,})\s*$")
RST_TITLE_RE = re.compile(r"^[=~\-^'\"]{3,}\s*$")
RST_COMMENT_RE = re.compile(r"^\s*\.\.\s.*")
RST_DIRECTIVE_RE = re.compile(
    r"^\s*\.\.\s+(code-block|image|figure|note|warning|tip"
    r"|important|seealso|container|admonition|raw|toctree|include"
    r"|csv-table|list-table|contents|replace|math|only"
    r"|versionadded|versionchanged|deprecated|class|method|function"
    r"|attribute|rubric|index|tabs|tab)\b"
)
RST_LINK_LINE_RE = re.compile(r"^\s*\.\.\s+_")
# Remove inline roles (:ref:`, :kbd:`, etc.) and substitutions (|...|)
INLINE_ROLE_RE = re.compile(r":[a-zA-Z_]+:`[^`]*`")
INLINE_SUBST_RE = re.compile(r"\|[^|]+\|")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("godot_embeddings")


# ===================================================================
# 1. Clone or update the Godot docs repo
# ===================================================================
def ensure_docs_cloned(repo_url: str, target: Path) -> None:
    if (target / ".git").exists():
        log.info("Repo exists – pulling latest changes …")
        repo = Repo(target)
        try:
            repo.remotes.origin.pull()
        except GitCommandError as exc:
            log.warning("Pull failed (%s). Continuing with existing files.", exc)
    else:
        log.info("Cloning %s … (this may take a minute)", repo_url)
        Repo.clone_from(repo_url, target, depth=1, single_branch=True, branch="master")
    log.info("Docs ready at %s", target.resolve())


# ===================================================================
# 2. RST parsing helpers
# ===================================================================
def _clean_rst_line(line: str) -> str:
    """Remove RST markup noise from a single line."""
    line = INLINE_ROLE_RE.sub("", line)
    line = INLINE_SUBST_RE.sub("", line)
    # leading bullet chars
    line = re.sub(r"^[\*\-\+]\s+", "", line)
    line = re.sub(r"^\d+\.\s+", "", line)
    return line.strip()


def _resolve_section_char(char: str) -> int:
    """Return a precedence level for RST section adornment chars (lower = higher level)."""
    order = {"=": 1, "-": 2, "~": 3, "^": 4, "'": 5, '"': 6}
    return order.get(char, 99)


def parse_rst(path: Path) -> list[dict]:
    """
    Parse an .rst file into a list of sections.

    Each returned dict:
        {
            "title": str,       # section heading (empty string for preamble)
            "level": int,       # nesting depth (0 = top-level heading)
            "text": str,        # Cleaned body text
            "source_file": str, # relative path within the repo
            "section_path": str,# breadcrumb like "Parent > Child > This"
        }
    """
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    lines = raw.splitlines()
    sections: list[dict] = []
    breadcrumbs: list[str] = []  # stack: [top-level-title, second-level, …]
    level_stack: list[int] = []  # stack of adornment precedence values
    current_title = ""
    current_body: list[str] = []

    def _flush_section():
        nonlocal current_title, current_body
        body_text = "\n".join(current_body).strip()
        body_text = re.sub(r"\n{3,}", "\n\n", body_text)
        if body_text or current_title:
            sections.append(
                {
                    "title": current_title,
                    "level": len(breadcrumbs),
                    "text": body_text,
                    "source_file": str(path.relative_to(DOCS_CLONE_DIR)),
                    "section_path": " > ".join(breadcrumbs) if breadcrumbs else "(top)",
                }
            )
        current_body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]

        # Detect section transitions: a line followed by an adornment line of equal/longer length
        if i + 1 < len(lines):
            next_line = lines[i + 1]
            match_next = RST_SECTION_RE.match(next_line)
            if match_next and len(next_line.strip()) >= len(line.strip()) and line.strip():
                # this is a heading line
                _flush_section()

                heading_text = _clean_rst_line(line)
                adorn_char = next_line.strip()[0]
                level_prec = _resolve_section_char(adorn_char)

                # Pop breadcrumbs until the stack is at a lower (more important) level
                while level_stack and level_stack[-1] >= level_prec:
                    level_stack.pop()
                    if breadcrumbs:
                        breadcrumbs.pop()
                breadcrumbs.append(heading_text)
                level_stack.append(level_prec)
                current_title = heading_text
                i += 2
                continue

        # Skip RST comments and empty directive lines
        if not line.strip() or RST_COMMENT_RE.match(line) or RST_LINK_LINE_RE.match(line):
            i += 1
            continue

        # Skip directive start lines (keep their body content though)
        if RST_DIRECTIVE_RE.match(line):
            i += 1
            continue

        cleaned = _clean_rst_line(line)
        if cleaned:
            current_body.append(cleaned)
        i += 1

    _flush_section()
    return sections


# ===================================================================
# 3. Chunking
# ===================================================================
# Global counter to guarantee unique chunk IDs
_chunk_counter: int = 0


def chunk_section(section: dict, tokenizer, chunk_size: int, overlap: int) -> Iterator[dict]:
    """
    Yield one chunk dict per `chunk_size`-token window from `section["text"]`, each carrying
    the original section metadata plus a `chunk_id` and `chunk_index`.
    """
    global _chunk_counter
    text = section["text"]
    if not text.strip():
        return

    tokens = tokenizer.encode(text)
    total = len(tokens)

    start = 0
    idx = 0
    while start < total:
        end = min(start + chunk_size, total)
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)

        # stable + unique id: global counter prefixed to content hash
        text_hash = hashlib.sha256(chunk_text.encode()).hexdigest()[:32]
        uid = f"{_chunk_counter:06d}_{text_hash}"
        _chunk_counter += 1

        yield {
            "chunk_id": uid,
            "chunk_index": idx,
            "token_count": len(chunk_tokens),
            **{k: v for k, v in section.items() if k != "text"},
            "text": chunk_text,
        }

        idx += 1
        start += chunk_size - overlap
        if end == total:
            break


# ===================================================================
# 4. Walk & parse all .rst files
# ===================================================================
def collect_all_sections(docs_root: Path) -> list[dict]:
    """Walk the cloned repo and return a flat list of all parsed sections."""
    all_sections: list[dict] = []
    rst_files = sorted(docs_root.rglob("*.rst"))
    log.info("Found %d .rst files", len(rst_files))

    for rst_path in rst_files:
        # Skip files inside skipped directories
        if any(p.name in SKIP_DIRS for p in rst_path.relative_to(docs_root).parents):
            continue
        all_sections.extend(parse_rst(rst_path))

    log.info("Extracted %d sections total", len(all_sections))
    return all_sections


# ===================================================================
# 5. Main pipeline
# ===================================================================
def main() -> None:
    # ---- Clone ----
    ensure_docs_cloned(GODOT_DOCS_REPO, DOCS_CLONE_DIR)

    # ---- Tokenizer ----
    log.info("Loading tokenizer (%s) …", TOKENIZER_MODEL)
    tokenizer = tiktoken.get_encoding(TOKENIZER_MODEL)

    # ---- Parse RST ----
    all_sections = collect_all_sections(DOCS_CLONE_DIR)

    # ---- Chunk ----
    all_chunks: list[dict] = []
    for sec in all_sections:
        all_chunks.extend(chunk_section(sec, tokenizer, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP))
    log.info("Produced %d chunks", len(all_chunks))

    # ---- Embedding model ----
    log.info("Loading embedding model (%s) …", EMBEDDING_MODEL)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    # ---- Embed all texts ----
    texts = [c["text"] for c in all_chunks]
    log.info("Encoding %d chunks (this may take a few minutes) …", len(texts))
    embeddings = embed_model.encode(
        texts,
        show_progress_bar=True,
        batch_size=128,
        normalize_embeddings=True,
    )

    # ---- ChromaDB ----
    log.info("Storing into ChromaDB at %s …", EMBEDDINGS_DIR.resolve())
    # Wipe existing to keep things idempotent
    if EMBEDDINGS_DIR.exists():
        try:
            shutil.rmtree(EMBEDDINGS_DIR)
        except OSError as exc:
            log.warning("Could not remove %s (%s) — continuing.", EMBEDDINGS_DIR, exc)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(EMBEDDINGS_DIR.resolve()))
    # delete existing collection if present
    with contextlib.suppress(Exception):
        client.delete_collection(CHROMA_COLLECTION)
    collection = client.create_collection(
        name=CHROMA_COLLECTION,
        metadata={"description": "Godot Engine documentation embeddings"},
    )

    # Batch upsert (ChromaDB has API limits; 5000 per batch is safe)
    BATCH = 5000
    for i in range(0, len(all_chunks), BATCH):
        batch = all_chunks[i : i + BATCH]
        emb_batch = embeddings[i : i + BATCH].tolist()
        ids = [c["chunk_id"] for c in batch]
        metadatas: list[Metadata] = [
            {
                "title": c["title"],
                "level": c["level"],
                "source_file": c["source_file"],
                "section_path": c["section_path"],
                "chunk_index": c["chunk_index"],
                "token_count": c["token_count"],
            }
            for c in batch
        ]
        documents = [c["text"] for c in batch]
        collection.add(
            ids=ids,
            embeddings=emb_batch,
            metadatas=metadatas,
            documents=documents,
        )
        log.info("  Upserted batch %d / %d", min(i + BATCH, len(all_chunks)), len(all_chunks))

    log.info("Done! %d chunks stored in ChromaDB at %s", len(all_chunks), EMBEDDINGS_DIR.resolve())

    # ---- Quick sanity check ----
    count = collection.count()
    log.info("Collection count: %d documents", count)

    # Sample query
    sample = collection.query(query_texts=["How do I create a 2D sprite in Godot?"], n_results=3)
    log.info("Sample query results:")
    sample_ids = (sample.get("ids") or [[]])[0]
    sample_metas = (sample.get("metadatas") or [[]])[0]
    sample_dists = (sample.get("distances") or [[]])[0]
    for doc_id, meta, dist in zip(sample_ids, sample_metas, sample_dists, strict=True):
        meta = meta or {}
        log.info(
            "  id=%s  file=%s  section=%s  dist=%.4f",
            doc_id,
            meta.get("source_file", "?"),
            meta.get("title", "?"),
            dist,
        )


if __name__ == "__main__":
    main()
