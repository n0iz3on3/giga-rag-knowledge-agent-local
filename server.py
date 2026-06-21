#!/usr/bin/env python3
"""RAG Knowledge Base — local version with ChromaDB + GigaChat."""

import os
import json
import uuid
import shutil
import re
import glob
from pathlib import Path
from datetime import datetime, timezone
from flask import Flask, request, jsonify, send_file
import chromadb

app = Flask(__name__, static_folder=None)

# Paths
BASE_DIR = Path("/root/rag-data-local")
UPLOAD_DIR = BASE_DIR / "uploads"
SOURCES_DIR = BASE_DIR / "sources"
META_FILE = BASE_DIR / "documents.json"
CHROMA_DIR = BASE_DIR / "chroma"

SUPPORTED_EXT = {"docx", "xlsx", "pdf", "txt", "md", "csv", "json"}
CHUNK_SIZE = 800   # chars per chunk (GigaChat embedding has input token limit)
CHUNK_OVERLAP = 100

# ChromaDB client
_chroma_client = None
_collection = None


def get_chroma():
    global _chroma_client, _collection
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def load_meta():
    if META_FILE.exists():
        return json.loads(META_FILE.read_text())
    return {}


def save_meta(meta):
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


# ── Document conversion ──

def convert_docx(input_path, output_path):
    import sys
    sys.path.insert(0, "/root/rag-brain")
    from convert import convert_docx as _convert
    _convert(Path(input_path), output_path, Path(input_path).stem)


def convert_xlsx(input_path, output_path):
    from markitdown import MarkItDown
    md = MarkItDown()
    result = md.convert(str(input_path))
    output_path.write_text(result.text_content, encoding="utf-8")


def convert_pdf(input_path, output_path):
    from markitdown import MarkItDown
    md = MarkItDown()
    result = md.convert(str(input_path))
    output_path.write_text(result.text_content, encoding="utf-8")


def convert_file(input_path, output_path):
    ext = Path(input_path).suffix.lower().lstrip(".")
    if ext == "docx":
        convert_docx(input_path, output_path)
    elif ext == "xlsx":
        convert_xlsx(input_path, output_path)
    elif ext == "pdf":
        convert_pdf(input_path, output_path)
    else:
        shutil.copy2(str(input_path), str(output_path))


# ── Chunking ──

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks by paragraphs, then by size."""
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 > size and current:
            chunks.append(current.strip())
            # Keep overlap from end of current chunk
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(current.strip())

    # If any chunk is still too long, split by chars
    final = []
    for chunk in chunks:
        if len(chunk) > size * 1.5:
            for i in range(0, len(chunk), size - overlap):
                final.append(chunk[i:i + size])
        else:
            final.append(chunk)

    return [c for c in final if len(c) > 50]


# ── Embedding & indexing ──

def index_document(doc_id, md_text):
    """Chunk text, get embeddings from GigaChat, store in ChromaDB."""
    from llm import embed
    import time

    collection = get_chroma()
    chunks = chunk_text(md_text)

    if not chunks:
        return 0

    # Remove old chunks for this doc first
    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    # Embed one by one with retry (GigaChat has strict rate limits)
    all_embeddings = []
    all_chunks = []
    for i, chunk in enumerate(chunks):
        for attempt in range(3):
            try:
                emb = embed([chunk])
                all_embeddings.append(emb[0])
                all_chunks.append(chunk)
                break
            except Exception as e:
                print(f"[EMBED] Retry {attempt+1}/3 for chunk {i}: {e}")
                time.sleep(2 * (attempt + 1))
        else:
            print(f"[EMBED] Skipping chunk {i} after 3 failures")

    if not all_chunks:
        return 0

    # Store in ChromaDB
    ids = [f"{doc_id}_{j}" for j in range(len(all_chunks))]
    metadatas = [{"doc_id": doc_id, "chunk_index": j} for j in range(len(all_chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=all_embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def delete_from_index(doc_id):
    """Remove all chunks for a document from ChromaDB."""
    collection = get_chroma()
    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass


def search_index(query, n_per_doc=5, n_top=5):
    """Search ChromaDB: get top chunks per document + globally."""
    from llm import embed

    collection = get_chroma()
    meta = load_meta()
    query_embedding = embed([query])[0]

    all_chunks = []

    # 1) Get top chunks from EACH document separately
    for doc_id in meta:
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_per_doc,
                where={"doc_id": doc_id},
                include=["documents", "metadatas", "distances"],
            )
            if results and results["documents"]:
                for doc, m, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                    all_chunks.append({"text": doc, "doc_id": doc_id, "distance": dist})
        except Exception:
            pass

    # 2) Also get global top results (may overlap, that's fine)
    try:
        total_chunks = collection.count()
        n_global = min(n_top, total_chunks)
        if n_global > 0:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_global,
                include=["documents", "metadatas", "distances"],
            )
            if results and results["documents"]:
                for doc, m, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                    all_chunks.append({"text": doc, "doc_id": m["doc_id"], "distance": dist})
    except Exception:
        pass

    # Deduplicate by text content
    seen = set()
    unique = []
    for c in all_chunks:
        key = c["text"][:200]
        if key not in seen:
            seen.add(key)
            unique.append(c)

    # Sort by relevance
    unique.sort(key=lambda x: x["distance"])
    return unique


# ── Routes ──

@app.route("/")
def index():
    return send_file(Path(__file__).parent / "static" / "index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_file(Path(__file__).parent / "static" / filename)


@app.route("/api/documents", methods=["GET"])
def list_documents():
    meta = load_meta()
    docs = []
    for doc_id, info in meta.items():
        docs.append({
            "id": doc_id,
            "name": info["name"],
            "size": info.get("size", 0),
            "uploaded_at": info.get("uploaded_at", ""),
            "chunks": info.get("chunks", 0),
        })
    return jsonify(docs)


@app.route("/api/documents", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "Нет файла"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Пустое имя файла"}), 400

    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_EXT:
        return jsonify({"error": f"Неподдерживаемый формат: {ext}"}), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    doc_id = str(uuid.uuid4())[:8]
    safe_name = f"{doc_id}_{f.filename.replace(' ', '_')}"
    original_path = UPLOAD_DIR / safe_name
    f.save(str(original_path))

    # Convert to markdown
    md_path = SOURCES_DIR / f"{safe_name.rsplit('.', 1)[0]}.md"

    try:
        convert_file(original_path, md_path)
    except Exception as e:
        return jsonify({"error": f"Ошибка конвертации: {str(e)[:300]}"}), 500

    if not md_path.exists() or md_path.stat().st_size == 0:
        return jsonify({"error": "Конвертация вернула пустой файл"}), 500

    md_text = md_path.read_text(encoding="utf-8")

    # Index
    try:
        chunks = index_document(doc_id, md_text)
    except Exception as e:
        print(f"[INDEX] Error: {e}")
        chunks = 0

    meta = load_meta()
    meta[doc_id] = {
        "name": f.filename,
        "original_path": str(original_path),
        "md_path": str(md_path),
        "size": original_path.stat().st_size,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "chunks": chunks,
    }
    save_meta(meta)

    return jsonify({"id": doc_id, "name": f.filename, "chunks": chunks}), 201


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    meta = load_meta()
    if doc_id not in meta:
        return jsonify({"error": "Документ не найден"}), 404

    info = meta[doc_id]

    for p in [info.get("original_path"), info.get("md_path")]:
        if p and Path(p).exists():
            Path(p).unlink()

    delete_from_index(doc_id)
    del meta[doc_id]
    save_meta(meta)

    return jsonify({"deleted": doc_id})


@app.route("/api/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Пустой запрос"}), 400

    # Search ChromaDB — top chunks from every document
    chunks = search_index(query, n_per_doc=5, n_top=5)

    meta = load_meta()

    if not chunks:
        return jsonify({
            "query": query,
            "answer": "В базе знаний нет релевантной информации по этому вопросу.",
            "sources": "",
        })

    # Build context
    context_parts = []
    for c in chunks:
        doc_name = meta.get(c["doc_id"], {}).get("name", c["doc_id"])
        context_parts.append(f"[{doc_name} (score: {1 - c['distance']:.3f})]\n{c['text']}")

    context = "\n---\n".join(context_parts)
    doc_list = "\n".join(f"- {info['name']}" for info in meta.values())

    prompt = (
        f"Вопрос: {query}\n\n"
        f"Документы в базе знаний:\n{doc_list}\n\n"
        f"Найденные фрагменты:\n{context}\n\n"
        f"Ответь на вопрос четко, информативно, без общих фраз, без повторов. "
        f"Основывайся ТОЛЬКО на этих фрагментах. Приводи конкретные факты и примеры из документов. "
        f"Если в списке документов есть документы, фрагменты которых не попали в результаты — всё равно упомяни их наличие.\n"
        f"Не упоминай оценки релевантности или номера фрагментов.\n"
        f"Если фрагменты не содержат ответа — напиши: в базе знаний нет релевантной информации по этому вопросу.\n\n"
        f"Формат: markdown — **жирный** для ключевых понятий, "
        f"списки с `-` для перечислений, `код` для проводок и номеров."
    )

    try:
        from llm import chat
        answer = chat(prompt)
    except Exception as e:
        answer = f"Ошибка генерации ответа: {str(e)}"

    return jsonify({"query": query, "answer": answer, "sources": context})


if __name__ == "__main__":
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Init ChromaDB
    get_chroma()

    print("🧠 RAG Knowledge Base (GigaChat + ChromaDB): http://0.0.0.0:8788")
    app.run(host="0.0.0.0", port=8788, debug=False)
