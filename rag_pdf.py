#!/usr/bin/env python3
"""PDF RAG CLI backed by PostgreSQL/pgvector and OpenAI.

Requires PostgreSQL with the pgvector extension and a DATABASE_URL setting.
"""

import argparse
import hashlib
import json
import os
import ssl
import sys
import urllib.error
import urllib.request

import certifi
from dotenv import load_dotenv
from pypdf import PdfReader

import database

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


def extract_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((page_number, text))
    return pages


def make_chunks(pages, chunk_size=1000, overlap=150):
    chunks = []
    for page_number, text in pages:
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            content = text[start:end].strip()
            if content:
                chunks.append({"page": page_number, "text": content})
            if end == len(text):
                break
            start = end - overlap
    return chunks


def openai_post(path, payload):
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before using OpenAI.")
    request = urllib.request.Request(
        f"https://api.openai.com{path}",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        details = exc.read().decode(errors="replace")
        raise RuntimeError(f"OpenAI API returned HTTP {exc.code}: {details}") from exc


def create_embeddings(texts):
    embeddings = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        result = openai_post(
            "/v1/embeddings",
            {"model": EMBEDDING_MODEL, "input": batch},
        )
        data = sorted(result.get("data", []), key=lambda item: item["index"])
        if len(data) != len(batch):
            raise RuntimeError("OpenAI returned an unexpected number of embeddings.")
        embeddings.extend(item["embedding"] for item in data)
    return embeddings


def answer_with_openai(question, passages, model):
    context = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in passages)
    result = openai_post(
        "/v1/responses",
        {
            "model": model,
            "instructions": (
                "Answer using only the provided PDF excerpts. "
                "If they do not contain the answer, say you could not find it. "
                "Cite supporting page numbers, for example [Page 2]."
            ),
            "input": f"PDF excerpts:\n{context}\n\nQuestion: {question}",
        },
    )
    texts = [
        part["text"]
        for item in result.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ]
    return "\n".join(texts).strip()


def get_document_id(pdf_path):
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_pdf(connection, pdf_path):
    document_id = get_document_id(pdf_path)
    existing_count = database.count_document_chunks(connection, document_id)
    if existing_count:
        return document_id, 0, existing_count, False

    pages = extract_pages(pdf_path)
    if not pages:
        raise RuntimeError(
            "No extractable text found. This may be a scanned PDF; run OCR first."
        )
    chunks = make_chunks(pages)
    embeddings = create_embeddings([chunk["text"] for chunk in chunks])
    indexed, stored_count = database.store_document_chunks(
        connection, document_id, os.path.basename(pdf_path), chunks, embeddings
    )
    if not indexed:
        return document_id, 0, stored_count, False
    return document_id, len(pages), stored_count, True


def retrieve(question, connection, document_id, top_k=4):
    query_embedding = create_embeddings([question])[0]
    return database.search_document_chunks(
        connection, document_id, query_embedding, top_k
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", help="Path to a text-based PDF")
    parser.add_argument("--model", default="gpt-6.2-astra", help="OpenAI model")
    parser.add_argument("--top-k", type=int, default=4, help="Number of passages to retrieve")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    load_dotenv()
    try:
        with database.connect() as connection:
            database.ensure_schema(
                connection, os.environ.get("POSTGRES_SCHEMA", "public")
            )
            document_id, page_count, chunk_count, indexed = index_pdf(
                connection, args.pdf
            )
            if indexed:
                print(
                    f"Stored {chunk_count} chunks from {page_count} pages in PostgreSQL."
                )
            else:
                print(f"Loaded {chunk_count} stored chunks from PostgreSQL.")
            print("Ask a question (or type 'quit').")

            while True:
                try:
                    question = input("\nQuestion> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if question.lower() in {"quit", "exit"}:
                    break
                if not question:
                    continue
                try:
                    passages = retrieve(
                        question, connection, document_id, args.top_k
                    )
                    if not passages:
                        print("I couldn't find a relevant passage in the PDF.")
                        continue
                    print("\n" + answer_with_openai(question, passages, args.model))
                except (
                    RuntimeError,
                    urllib.error.URLError,
                    database.DatabaseError,
                ) as exc:
                    print(f"Error: {exc}", file=sys.stderr)
    except (RuntimeError, urllib.error.URLError, database.DatabaseError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()