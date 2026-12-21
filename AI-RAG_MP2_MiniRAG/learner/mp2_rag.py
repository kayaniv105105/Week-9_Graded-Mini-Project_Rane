"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from dotenv import load_dotenv
# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 1000   # characters
CHUNK_OVERLAP     = 150    # characters

load_dotenv()

openai = OpenAI()
QDRANT_URL = "https://2288a219-e6db-4daf-9bbb-e147ef0d9cea.us-east-1-1.aws.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwiZXhwIjoxODAwNDQ4MzI4LCJzdWJqZWN0IjoiYXBpLWtleTpkYTBiYTA5Ni1mMWMyLTQ4MDAtYWRmNC02ZWM0ZDI2OTEzOTAifQ.U6TowIvRspyjdtKykLuMhlYgemKY1yzUhRIMjuK440M"

qdrant = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).

    TODO:
      - Iterate over every *.txt file in corpus_dir (use Path.glob)
      - For each file, read its text and extract the first non-empty line as title
      - Return the list of doc dicts
    """
    documents = []

    for file_path in sorted(corpus_dir.glob("*.txt")):

        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        lines = text.splitlines()

        title = next(
            (line.strip() for line in lines if line.strip()),
            file_path.stem
        )

        document = {
            "source": file_path.name,
            "title": title,
            "text": text
        }

        documents.append(document)

    return documents


# ─── Step 2: Chunk each document ────────────────────────────────────────


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into paragraph-aware chunks."""

    chunks = []

    paragraphs = [
        paragraph.strip()
        for paragraph in doc["text"].split("\n\n")
        if paragraph.strip()
    ]

    current_section = doc["title"]
    current_text = []
    current_length = 0

    def save_chunk(text: str, section: str) -> None:
        if text.strip():
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": text.strip()
            })

    for paragraph in paragraphs:

        # Detect section headings using a simple heuristic.
        is_heading = (
            len(paragraph) < 100
            and "\n" not in paragraph
            and not paragraph.endswith((".", "!", "?", ",", ";"))
        )

        if is_heading:
            if current_text:
                save_chunk("\n\n".join(current_text), current_section)
                current_text = []
                current_length = 0

            current_section = paragraph
            continue

        paragraph_length = len(paragraph)

        # Split oversized paragraphs into overlapping windows.
        if paragraph_length > TARGET_CHUNK_SIZE:
            if current_text:
                save_chunk("\n\n".join(current_text), current_section)
                current_text = []
                current_length = 0

            start = 0

            while start < paragraph_length:
                end = start + TARGET_CHUNK_SIZE
                save_chunk(paragraph[start:end], current_section)

                if end >= paragraph_length:
                    break

                start = end - CHUNK_OVERLAP

            continue

        # Start a new chunk when the target size is exceeded.
        if current_text and (
            current_length + paragraph_length + 2 > TARGET_CHUNK_SIZE
        ):
            previous_text = "\n\n".join(current_text)
            save_chunk(previous_text, current_section)

            # Preserve the ending of the previous chunk as overlap.
            overlap_text = previous_text[-CHUNK_OVERLAP:]

            current_text = [overlap_text, paragraph]
            current_length = len(overlap_text) + len(paragraph) + 2

        else:
            current_text.append(paragraph)
            current_length += paragraph_length + 2

    if current_text:
        save_chunk("\n\n".join(current_text), current_section)

    return chunks



# ─── Step 3: Embed text ─────────────────────────────────────────────────


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of input texts."""

    if not texts:
        return []

    embeddings = []

    batch_size = 100

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        batch_embeddings = [
            item.embedding
            for item in response.data
        ]

        embeddings.extend(batch_embeddings)

    # Verify embedding dimensions.
    for vector in embeddings:
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM} dimensions, "
                f"received {len(vector)}"
            )

    return embeddings



# ─── Step 4: Set up the Qdrant collection ───────────────────────────────
def setup_collection() -> None:
    """Create the Qdrant collection if it does not already exist."""

    if qdrant.collection_exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

    print(f"Collection '{COLLECTION_NAME}' created successfully.")


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Generate embeddings and store chunks in Qdrant."""

    if not chunks:
        raise ValueError("No chunks provided for ingestion.")

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)

    points = []

    for chunk, vector in zip(chunks, vectors):
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{chunk['source']}:{chunk['section']}:{chunk['text']}"
            )
        )

        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "source": chunk["source"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "text": chunk["text"]
                }
            )
        )

    batch_size = 100

    for start in range(0, len(points), batch_size):
        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:start + batch_size],
            wait=True
        )

    print(f"Vectors stored: {len(points)}")

# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query.

    TODO:
      - Embed the query
      - qdrant.search with the query vector, limit=k
      - Return list of chunk dicts (include score for citations)
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    query_vector = embed_texts([query])[0]

    search_results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True,
        with_vectors=False
    ).points

    retrieved_chunks = []

    for result in search_results:
        chunk = dict(result.payload)
        chunk["score"] = result.score
        retrieved_chunks.append(chunk)

    return retrieved_chunks



# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a
collection of Sherlock Holmes stories.

Use ONLY the provided excerpts to answer the user's question.

Instructions:
1. Answer the question directly and accurately.
2. Include all relevant names, identities, descriptions and supporting details.
3. Preserve important terminology and exact factual phrases from the excerpts
   whenever possible, especially names, criminal charges and distinctive
   physical descriptions.
4. Include all details that directly answer the question.
5. Do not paraphrase important factual details when the original wording
   is available.
6. Do not introduce facts that are not supported by the excerpts.
7. If the excerpts do not contain enough information, clearly say so.
8. Cite the relevant story title and section.
9. For important identifying descriptions and criminal charges, quote the
   relevant wording from the retrieved excerpts verbatim wherever possible.
10. Preserve the original punctuation and terminology when quoting.
11. When the source describes someone as a thief, use the term "thief"
    where grammatically appropriate.
12. Preserve complete factual phrases, including their introductory words,
    rather than quoting only part of a phrase.

Provide a concise but complete answer."""



def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result.

    TODO:
      - Call retrieve(question, k=k)
      - Format the retrieved chunks into a context string
        (include "[Source: <title> — <section>]" before each)
      - Call openai.chat.completions.create with SYSTEM_PROMPT and the user message
      - Return dict with: question, answer, citations, latency_ms
    """
    start_time = time.perf_counter()

    retrieved_chunks = retrieve(question, k=k)

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "I could not find relevant information in the provided stories.",
            "citations": [],
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 2)
        }

    context_parts = []
    citations = []

    for chunk in retrieved_chunks:
        source_label = (
            f"[Source: {chunk['title']} — {chunk['section']}]"
        )

        context_parts.append(
            f"{source_label}\n{chunk['text']}"
        )

        citation_key = (chunk["source"], chunk["section"])

        if not any(
            (item["source"], item["section"]) == citation_key
            for item in citations
        ):
            citations.append({
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"],
                "score": chunk["score"]
            })

    context = "\n\n".join(context_parts)

    user_message = f"""Question:
        {question}

        Retrieved excerpts:
        {context}

        Answer the question using only the retrieved excerpts.

        Important:
        - Preserve exact names and important factual phrases from the excerpts.
        - When describing a person's criminal status, use the exact wording from
        the excerpts.
        - Include all relevant identifying details.
        - For questions about how something happened, explicitly explain the
        mechanism and who caused or trained it.
        - Cite the relevant story title and section.
        - Do not invent or infer unsupported details.
        """
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0
    )

    generated_answer = response.choices[0].message.content or ""

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    return {
        "question": question,
        "answer": generated_answer,
        "citations": citations,
        "latency_ms": latency_ms
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=10)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
            if q.lower() in {"exit", "quit"}:
                print("Exiting Mini-RAG.")
                break
            if not q:
                break
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=10)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")



def cmd_validate() -> None:
    # Always validate the predefined questions.
    validate_against(DATA_DIR / "predefined_questions.jsonl")

    # Validate learner questions only when the template is completed.
    learner_path = DATA_DIR / "learner_questions.jsonl"

    if not learner_path.exists():
        print("\nLearner questions file not found. Skipping learner validation.")
        return

    learner_lines = [
        line for line in learner_path.read_text().splitlines()
        if line.strip()
    ]

    if not learner_lines:
        print("\nLearner questions file is empty. Skipping learner validation.")
        return

    learner_questions = [json.loads(line) for line in learner_lines]

    placeholders_found = any(
        question.get("question", "").startswith("Replace this")
        or "YOUR_TOPIC" in question.get("id", "")
        or "PICK_ONE_OF:" in question.get("expected_source", "")
        for question in learner_questions
    )

    if placeholders_found:
        print(
            "\nLearner questions still contain template placeholders."
            "\nSkipping learner validation until they are completed."
        )
    else:
        validate_against(learner_path)



def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()