# Week 9 Graded Mini Project — Standalone Mini-RAG

A standalone Retrieval-Augmented Generation (RAG) application built over five Sherlock Holmes story summaries. The project demonstrates document loading, structure-aware chunking, embedding generation, vector storage, semantic retrieval and LLM-based answer generation.

## Technology Stack

- Python 3.10+
- OpenAI `text-embedding-3-small` for embeddings
- OpenAI `gpt-4o-mini` for answer generation
- Qdrant for vector storage and similarity search
- python-dotenv for environment configuration

## Project Structure

```text
AI-RAG_MP2_MiniRAG/
└── learner/
    ├── corpus/
    │   ├── 01_red_headed_league.txt
    │   ├── 02_speckled_band.txt
    │   ├── 03_blue_carbuncle.txt
    │   ├── 04_engineers_thumb.txt
    │   └── 05_scandal_in_bohemia.txt
    ├── data/
    │   ├── predefined_questions.jsonl
    │   └── learner_questions.jsonl
    ├── mp2_rag.py
    ├── mp2_reflection.md
    ├── requirements.txt
    ├── .env.example
    └── MP2_FAQ.md
```

## Setup

Navigate to the learner directory:

```bash
cd AI-RAG_MP2_MiniRAG/learner
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment configuration:

```bash
cp .env.example .env
```

Configure the following variables in `.env`:

```env
OPENAI_API_KEY=your_openai_api_key
QDRANT_URL=your_qdrant_cluster_url
QDRANT_API_KEY=your_qdrant_api_key
```

Never commit `.env` or expose API credentials.

## Running the Application

Ingest the corpus into Qdrant:

```bash
python mp2_rag.py ingest
```

Run validation:

```bash
python mp2_rag.py validate
```

Start interactive question answering:

```bash
python mp2_rag.py ask
```

## Implementation

The application implements seven core functions:

1. `load_corpus()` — loads the five source documents and extracts metadata.
2. `chunk_document()` — splits documents into manageable, overlapping chunks while preserving section information.
3. `embed_texts()` — generates vector embeddings using OpenAI.
4. `setup_collection()` — creates the Qdrant vector collection.
5. `ingest_chunks()` — stores embedded chunks and metadata in Qdrant.
6. `retrieve()` — retrieves relevant document chunks using semantic similarity.
7. `answer()` — generates answers using retrieved context and includes source citations.

## Chunking Configuration

| Parameter | Value |
|---|---:|
| Target chunk size | 1,000 characters |
| Chunk overlap | 150 characters |
| Embedding model | text-embedding-3-small |
| Embedding dimensions | 1,536 |
| Vector distance | Cosine |
| Retrieval top-k | 10 |

## Validation

The validation dataset contains:

- Two predefined questions supplied with the project.
- Three learner-created questions covering different Sherlock Holmes stories.

The validation checks expected source matching and expected factual phrases in generated answers.

Observed results can vary slightly between runs because LLM-generated wording is not deterministic.

See `learner/mp2_validation.txt` for the recorded validation output, when included.

## Reflection

Project observations, challenges, improvements and learnings are documented in `learner/mp2_reflection.md`.

## Future Improvements

- Hybrid retrieval combining keyword and semantic search.
- Reranking retrieved chunks.
- Improved factual evaluation beyond exact substring matching.
- Metadata filtering to reduce irrelevant retrieval results.