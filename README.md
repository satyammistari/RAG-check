# rag-check

> See exactly what your RAG pipeline retrieves — and why it fails.

`rag-check` is a terminal tool that ingests documents, stores them in a
local vector database, and shows you relevance scores for every chunk
your RAG pipeline retrieves. No cloud. No setup. Just clarity.

## The Problem

Your AI chatbot gives a wrong answer. You don't know why. The LLM looks
fine — but the retrieval step silently fetched the wrong chunks. Without
a tool like `rag-check`, you're debugging blind. With it, you see every
retrieved chunk scored 0.0 to 1.0 in your terminal instantly.

## Demo
```bash
# Step 1 — Ingest a document
$ rag-check ingest docs/policy.pdf

  Extracting text...  ████████████ done
  Chunking...         ████████████ 47 chunks
  Embedding...        ████████████ 47/47
  Storing...          ████████████ done

  ✓ Ingested 47 chunks from policy.pdf → collection: default

# Step 2 — Query it
$ rag-check query "what is the refund policy" --top-k 5

  Query: "what is the refund policy"
  Collection: default | Model: all-MiniLM-L6-v2 | Top-K: 5

  #1  ████ 0.89  "Customers may request a full refund within
                  30 days of purchase. To initiate a refund..."
                  [policy.pdf | chunk 12]

  #2  ███░ 0.71  "Our return policy covers all products
                  purchased directly from our website..."
                  [policy.pdf | chunk 8]

  #3  ██░░ 0.54  "For subscriptions, cancellation takes effect
                  at the end of the current billing period..."
                  [policy.pdf | chunk 19]

  #4  █░░░ 0.31  "Shipping times vary by region. Standard
                  delivery takes 3-5 business days..."
                  [policy.pdf | chunk 23]
                  ⚠ Below threshold (0.50) — likely irrelevant

  #5  █░░░ 0.28  "Contact support at help@example.com..."
                  [policy.pdf | chunk 31]
                  ⚠ Below threshold (0.50) — likely irrelevant

# Step 3 — Batch evaluate
$ rag-check eval --queries queries.txt --threshold 0.70

  Query                              Score    Status
  ─────────────────────────────────────────────────
  what is the refund policy          0.89     ✓ PASS
  how do I cancel my subscription    0.76     ✓ PASS
  what payment methods accepted      0.68     ⚠ WARN
  is there a free trial              0.41     ✗ FAIL

  Average Score: 0.69 | Pass Rate: 2/4 | Result: FAIL
```

## Installation
```bash
# From source
git clone https://github.com/satyammistari/RAG-check
cd rag-check
pip install -e .

# Verify
rag-check --help
```

## Commands

### ingest — Load a document
```bash
rag-check ingest document.pdf
rag-check ingest notes.txt --chunk-size 256 --overlap 30
rag-check ingest ./docs/ --recursive
rag-check ingest document.pdf --collection my-project
```

### query — Search and score
```bash
rag-check query "refund policy"
rag-check query "refund policy" --top-k 10
rag-check query "refund policy" --threshold 0.6
rag-check query "refund policy" --format json
```

### eval — Batch quality check
```bash
rag-check eval --queries queries.txt
rag-check eval --queries queries.txt --threshold 0.70 --ci
```

### list — See what's stored
```bash
rag-check list
rag-check list --collection my-project
```

### clear — Wipe a collection
```bash
rag-check clear
rag-check clear --collection my-project --yes
```

## Understanding the Score Bar

The score bar shows cosine similarity between your query and each chunk.
```
████  0.8–1.0  green   → Very relevant, retrieval working well
███░  0.6–0.8  yellow  → Relevant, acceptable
██░░  0.4–0.6  orange  → Weak match, borderline
█░░░  0.0–0.4  red     → Irrelevant, retrieval is broken here
```

Cosine similarity measures the angle between two embedding vectors.
A score of 1.0 means identical meaning. A score of 0.0 means completely
unrelated. You want your top results above 0.7 for reliable RAG answers.

## Why Python over Go/Rust?

The entire embedding ecosystem lives in Python. `sentence-transformers`
gives you a production-grade embedding model in 3 lines of code.
`chromadb` runs a full vector database locally with zero config.
Neither has a mature equivalent in Go or Rust yet.

This is a deliberate engineering choice — not laziness. I use Go for
`env-sync` (file I/O + CLI) and Rust for `log-anonymizer` (parallel
text processing). Python is correct here because the ML tooling
ecosystem demands it.

## Architecture

Six files, one job each:

- `config.py`   — settings and defaults, reads from environment
- `embedder.py` — wraps sentence-transformers, loads model once
- `ingester.py` — loads documents, splits into overlapping chunks
- `store.py`    — reads and writes to ChromaDB vector database
- `scorer.py`   — cosine similarity math, ranks results 0.0–1.0
- `reporter.py` — formats and prints everything using Rich
- `main.py`     — connects all six via Typer CLI commands

## Engineering Trade-offs

**1. Local ChromaDB over cloud vector DB**
Zero setup, zero cost, works offline. The right choice for a
debugging tool that engineers run locally. Pinecone or Qdrant cloud
would add friction to the exact moment you need fast answers.

**2. Character-based chunking over token-based**
No tokenizer dependency means faster startup and simpler code.
Character count is a close-enough proxy for token count at typical
chunk sizes (256–512 chars ≈ 64–128 tokens).

**3. Cosine similarity from scratch using numpy**
I implemented `dot(A,B) / (norm(A) * norm(B))` manually instead of
using sklearn. It's 6 lines of code, I understand exactly what it
does, and I can explain it in any interview.

## Contributing
```bash
pip install -e ".[dev]"
pytest tests/ -v
```
