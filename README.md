# RAG System with Evaluation Harness

A RAG (Retrieval-Augmented Generation) Q&A API with hybrid retrieval, a web UI and several LLM providers. I evaluate its retrieval on a public benchmark (BEIR SciFact) with confidence intervals, check answer quality on a 50-claim sample, and run a retrieval regression check in CI. Every number below comes from a committed result file in `eval/results/`.

![CI](https://github.com/axon011/rag-eval-system/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![Docker](https://img.shields.io/badge/docker-ready-blue)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Web UI (Port 8000)                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   Query    │  │   Upload    │  │  Settings   │            │
│  │   Tab      │  │   Tab       │  │    Tab      │            │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘            │
└─────────┼────────────────┼────────────────┼───────────────────┘
          │                │                │
          ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI (Port 8000)                         │
│  ┌─────────────┐              ┌─────────────┐                  │
│  │ /ingest     │              │ /query      │                  │
│  │ (PDF/MD)    │              │ (Q&A)       │                  │
│  └──────┬──────┘              └──────┬──────┘                  │
└─────────┼─────────────────────────────┼─────────────────────────┘
          │                             │
          ▼                             ▼
┌──────────────────┐         ┌──────────────────────────────┐
│  Loaders         │         │  RAG Pipeline              │
│  (PDF/MD/TXT)   │         │  ┌────────────────────────┐  │
└──────────────────┘         │  │ 1. Query Rewrite      │  │
                              │  │ 2. Hybrid Retrieval   │  │
                              │  │    - Dense (Qdrant)  │  │
                              │  │    - Sparse (BM25)   │  │
                              │  │ 3. Reciprocal Rank   │  │
                              │  │    Fusion (RRF)     │  │
                              │  │ 4. Generate Answer  │  │
                              │  │    (Ollama/OpenAI/  │  │
                              │  │    Anthropic)      │  │
                              │  └────────────────────────┘  │
                              └──────────────────────────────┘
          │                             │
          ▼                             ▼
┌──────────────────┐         ┌──────────────────────────────┐
│  Qdrant          │         │  LLM Providers              │
│  (Vector Store)  │         │  - Ollama (local)          │
│                  │         │  - OpenAI (GPT-4o, etc.)   │
└──────────────────┘         │  - Anthropic (Claude)       │
                              └──────────────────────────────┘
```

## Features

- **Hybrid Retrieval**: dense vector search (Qdrant) and BM25 keyword matching, fused with Reciprocal Rank Fusion (RRF, k = 60 by default, `RRF_K`). The retriever is a per-process singleton, so the BM25 index persists across requests.
- **Retrieval benchmark**: BM25, dense and hybrid scored on BEIR SciFact (5,183 abstracts, 300 queries) with recall@5, recall@10, MRR@10 and nDCG@10, each with a 95% bootstrap interval. See [Evaluation](#evaluation).
- **Regression check in CI**: a committed baseline, and CI fails when any retrieval metric drops by more than 0.01.
- **Multi-Provider LLM**: Ollama (local), OpenAI, Anthropic, OpenRouter, and the Claude CLI.
- **Web UI**: query, upload and settings tabs. Document text, answers and errors are rendered as text, not HTML.
- **No-Docker Mode**: in-memory or on-disk Qdrant plus sentence-transformers embeddings, no servers needed.
- **PDF/Markdown/TXT Ingestion**: text extraction, chunking (512 chars, 64 overlap) and indexing.
- **Optional query rewriting**: an LLM rewrites the question before retrieval. It is off by default because it made retrieval worse in my benchmark (see the ablation).
- **Caching**: an LRU cache for query embeddings, and an exact-match response cache keyed on the question plus every setting that changes the answer (model, provider, retrieval mode, top k, rewrite, RRF constant, embedding model), with a TTL. It is not a semantic cache: a reworded question misses.
- **One pipeline per process**: the embedding model and LLM client load once; per-request settings are passed to each query.

## Quick Start

### Option A: Run Without Docker (Recommended for Development)

No Docker, no Ollama, no external servers needed. Uses in-memory Qdrant + sentence-transformers for embeddings + any OpenAI-compatible API for generation.

```bash
git clone https://github.com/axon011/rag-eval-system.git
cd rag-eval-system
pip install -r requirements.txt
# create a .env file with the settings below (there is no .env.local in the repo)
python -m uvicorn app.main:app --port 8000
```

**`.env` for this mode:**
```env
QDRANT_MODE=memory
EMBED_PROVIDER=sentence-transformers
EMBED_MODEL=all-MiniLM-L6-v2
EMBED_DIM=384
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
LLM_API_KEY=your-key-here
```

### Option B: Run With Docker (Production)

Full containerized setup with persistent Qdrant, Ollama, and MLflow.

**Prerequisites:** Docker & docker-compose, 8GB+ RAM

```bash
git clone https://github.com/axon011/rag-eval-system.git
cd rag-eval-system
docker-compose up -d
```

3. Wait for the containers to start, then pull the Ollama models once. Compose does not pull them for you:
```bash
docker exec rag-ollama ollama pull llama3.2
docker exec rag-ollama ollama pull nomic-embed-text
```

4. Verify services:
```bash
# Web UI
open http://localhost:8000

# Ollama
curl http://localhost:11434/api/tags

# Qdrant Dashboard
open http://localhost:6333/dashboard

# MLflow
open http://localhost:5000

# FastAPI
curl http://localhost:8000/health
```

### Usage

#### Web UI (Recommended)

Open http://localhost:8000 in your browser:

1. **Query Tab**: Ask questions about your uploaded documents
2. **Upload Tab**: Drag & drop PDF, Markdown, or TXT files
3. **Settings Tab**: Configure LLM provider, model, and retrieval options

#### API Examples

##### 1. Ingest a PDF

```bash
curl -X POST "http://localhost:8000/ingest/" \
  -F "file=@your-document.pdf"
```

Response:
```json
{
  "status": "success",
  "chunks_indexed": 42,
  "embed_model": "nomic-embed-text"
}
```

##### 2. Query the system

```bash
curl -X POST "http://localhost:8000/query/" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?"}'
```

Response:
```json
{
  "answer": "The document discusses...",
  "sources": [
    {
      "text": "First few lines of source...",
      "score": 0.92,
      "methods": ["dense", "sparse"]
    }
  ],
  "retrieved_chunks": 5,
  "retrieval_mode": "hybrid",
  "rewritten_query": "main topic discussed in document",
  "latency_ms": 1250.5
}
```

##### 3. Query with custom settings (OpenAI)

```bash
curl -X POST "http://localhost:8000/query/" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic?",
    "provider": "openai",
    "api_key": "sk-...",
    "model": "gpt-4o",
    "retrieval_mode": "hybrid",
    "max_chunks": 5
  }'
```

## Web UI Features

### Query Tab
- Real-time chat interface
- Copy answer to clipboard
- Retry failed requests
- Message history with stats
- Keyboard shortcuts:
  - `Ctrl+Enter` - Send message
  - `Ctrl+Shift+C` - Clear chat
  - `Ctrl+L` - Go to Upload tab
  - `Escape` - Cancel request

### Upload Tab
- Drag & drop support
- Multiple file formats (PDF, MD, TXT)
- Progress indicator
- Chunk count display

### Settings Tab
- **LLM Provider**: Ollama (local), OpenAI, or Anthropic
- **API Key**: For external providers (stored in localStorage)
- **Model**: Configurable per request
- **Retrieval Mode**: Hybrid, Dense (semantic), or Sparse (BM25)
- **Max Chunks**: Number of documents to retrieve (1-20)

## Demo

### Web UI

```
┌─────────────────────────────────────────────────────────────┐
│  RAG Q&A System                                              │
│  Production Retrieval-Augmented Generation with Evaluation    │
├─────────────────────────────────────────────────────────────┤
│  [Query]  [Upload]  [Settings]     ● FastAPI ● Ollama ...   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐│
│  │ 🤖 What are the key benefits of RAG systems?          ││
│  └─────────────────────────────────────────────────────────┘│
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐│
│  │ RAG systems provide several key benefits:              ││
│  │                                                         ││
│  │ • Improved accuracy by grounding responses in          ││
│  │   source documents                                     ││
│  │ • Reduced hallucinations through context retrieval      ││
│  │ • Ability to cite sources for verification              ││
│  │                                                         ││
│  │ Sources:                                                ││
│  │ [Source 1] 92.5% │ [Source 2] 87.3% │ [Source 3] 81% ││
│  │ Latency: 1.2s | Mode: hybrid                           ││
│  └─────────────────────────────────────────────────────────┘│
│                                                              │
│  ┌────────────────────────────────────────┐  [Send]        │
│  │ Ask a question...                      │                 │
│  └────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
```

### Example API Usage

```bash
# Upload a document
curl -X POST "http://localhost:8000/ingest/" \
  -F "file=@document.pdf"

# Response:
# {"status":"success","chunks_indexed":42,"embed_model":"nomic-embed-text"}

# Ask a question
curl -X POST "http://localhost:8000/query/" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?"}'

# Response:
# {
#   "answer": "The main findings indicate that...",
#   "sources": [{"text": "...", "score": 0.92}],
#   "retrieved_chunks": 5,
#   "latency_ms": 1250.5,
#   "retrieval_mode": "hybrid"
# }
```

## Technical Deep Dive

### Hybrid Retrieval Architecture

The retriever uses a singleton pattern to persist the BM25 index across requests. On startup, it rebuilds the index from chunks stored in Qdrant, so a restart loses nothing.

```
Query → Embed (sentence-transformers or Ollama)
  ├── Dense: Qdrant cosine similarity → top-k by semantic match
  ├── Sparse: BM25 keyword scoring (lowercase tokenized) → top-k by term frequency
  └── RRF Fusion: score = Σ 1/(60+rank) across both lists → merged top-k
```

**Why hybrid beats dense-only:** Dense search catches paraphrases ("car" → "automobile"), while BM25 catches exact keywords ("error 4201" → "4201"). RRF combines both without needing calibrated scores.

### Evaluation Pipeline

See [Evaluation](#evaluation) below, and [docs/LEARNING.md](docs/LEARNING.md) for how the benchmark is built and how to read it.

### Key Engineering Decisions

| Decision | Why |
|----------|-----|
| Singleton Retriever | BM25 index lives in memory and must persist across HTTP requests |
| In-memory Qdrant mode | Development without Docker; `QDRANT_MODE=memory` env var |
| sentence-transformers | Local embeddings (384-dim, all-MiniLM-L6-v2), no Ollama needed |
| Dynamic vector dimensions | Collection created with actual embedding size, not hardcoded 768 |
| Lowercase BM25 tokenization | Case-insensitive keyword matching |
| qdrant-client v1.17+ compat | Uses `query_points()` with fallback to `search()` for older versions |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI or health info |
| `/health` | GET | Health check |
| `/ingest/` | POST | Upload PDF/MD/TXT file |
| `/ingest/pdf` | POST | Upload PDF only |
| `/ingest/markdown` | POST | Upload Markdown only |
| `/ingest/cache/stats` | GET | Get cache statistics |
| `/ingest/cache/clear` | POST | Clear all caches |
| `/query/` | POST | Ask a question |
| `/query/config` | GET | Get pipeline configuration |
| `/query/cache/stats` | GET | Get query cache stats |

## Configuration

Environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | http://ollama:11434 | Ollama API endpoint |
| `LLM_MODEL` | llama3.2 | Default LLM model |
| `EMBED_MODEL` | nomic-embed-text | Embedding model |
| `QDRANT_HOST` | qdrant | Qdrant server host |
| `QDRANT_PORT` | 6333 | Qdrant server port |
| `QDRANT_COLLECTION` | documents | Collection name |
| `CHUNK_SIZE` | 512 | Text chunk size |
| `CHUNK_OVERLAP` | 64 | Chunk overlap |
| `TOP_K` | 5 | Default chunks to retrieve |
| `RRF_K` | 60 | RRF smoothing constant for hybrid retrieval |
| `RETRIEVAL_MODE` | hybrid | dense, sparse, or hybrid |
| `QUERY_CACHE_ENABLED` | true | Enable query caching |
| `MLFLOW_TRACKING_URI` | http://mlflow:5000 | MLflow server |
| `QDRANT_MODE` | server | `memory` for no-Docker mode |
| `EMBED_PROVIDER` | ollama | `sentence-transformers` for local embeddings |
| `EMBED_DIM` | 768 | Embedding dimension (384 for MiniLM, 768 for nomic) |
| `LLM_PROVIDER` | ollama | `openai`, `anthropic`, `openrouter` |
| `LLM_API_KEY` | - | API key for external LLM providers |

## Evaluation

I measure retrieval on a public benchmark, not on documents I wrote around my own questions. The full explanation, including why my earlier 0.94 hit@5 meant almost nothing, is in [docs/LEARNING.md](docs/LEARNING.md).

### Retrieval on BEIR SciFact

[BEIR SciFact](https://github.com/beir-cellar/beir), test split: 5,183 scientific abstracts, 300 claims as queries, 339 relevance labels. The benchmark runs the app's own `Retriever`, so it uses the same BM25 tokenizer, Qdrant search and RRF code as the API. Each abstract is indexed whole. Numbers are means over the 300 queries, with a 95% bootstrap interval from 1,000 resamples at seed 0. Source: [`eval/results/scifact_retrieval.md`](eval/results/scifact_retrieval.md).

| method | recall@5 | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.727 [0.677, 0.773] | 0.776 [0.727, 0.820] | 0.618 [0.569, 0.666] | 0.652 [0.604, 0.697] |
| dense (all-MiniLM-L6-v2) | 0.738 [0.691, 0.784] | 0.783 [0.737, 0.828] | 0.605 [0.556, 0.648] | 0.645 [0.598, 0.688] |
| hybrid (RRF, k = 60) | 0.757 [0.711, 0.802] | 0.836 [0.796, 0.875] | 0.648 [0.601, 0.691] | 0.690 [0.647, 0.729] |

Hybrid beats BM25 by +0.038 nDCG@10 [+0.015, +0.061] and dense by +0.045 [+0.025, +0.069], measured as paired differences on the same queries. BM25 and dense are tied, at -0.007 [-0.047, +0.029].

**Check against the published baseline.** The BEIR paper reports BM25 nDCG@10 = 0.665 on SciFact, and Pyserini's flat BM25 gets 0.679. Mine is 0.652, which is 0.013 and 0.027 lower; both published values are inside my interval. I expected a small gap, because mine is a simpler BM25. It is `rank_bm25` with default parameters and a tokenizer that neither stems nor drops stopwords.

### Ablation

| change | nDCG@10 | difference vs hybrid k = 60 |
|---|---|---|
| RRF k = 10 | 0.693 [0.650, 0.732] | +0.003 [-0.000, +0.007] |
| RRF k = 100 | 0.690 [0.647, 0.729] | -0.000 [-0.000, +0.000] |
| hybrid + query rewrite (llama3.2:3b) | 0.627 [0.579, 0.672] | -0.063 [-0.099, -0.032] |

The RRF constant makes no difference worth tuning here. Query rewrite makes retrieval worse for every method. BM25 falls from 0.652 to 0.524 and dense from 0.645 to 0.580. All 300 rewrites start with a preamble like "Here is a rewritten version of the question", the median rewrite is 97 words against 12 for the original claim, and some flip the claim's meaning. So I turned rewrite off by default in the API, which is also the setting the main table measures.

### Answer quality on 50 claims

50 SciFact claims (seed 0) with a gold SUPPORT or CONTRADICT label. The pipeline runs with the API defaults (hybrid, top 5, no rewrite) and the answer must start with SUPPORTED, CONTRADICTED or NOT ENOUGH INFORMATION. Generator: `llama3.2:3b` on Ollama. Judge: Claude Sonnet via the Claude CLI, through the app's `claude` provider, one call per answer. Source: [`eval/results/scifact_answers.md`](eval/results/scifact_answers.md).

| metric | value (95% bootstrap interval, n) |
|---|---|
| verdict accuracy, no judge | 0.760 [0.640, 0.860], n = 50 |
| verdict accuracy, gold abstract in top 5 | 0.750 [0.604, 0.854], n = 48 |
| faithfulness, judged | 0.850 [0.780, 0.913], n = 50 |
| answer relevance 1 to 5, judged | 3.86 [3.50, 4.20], n = 50 |
| answer relevance 4 or 5, judged | 0.62 [0.48, 0.76], n = 50 |

The generator answered 23 SUPPORTED, 22 CONTRADICTED and 5 NOT ENOUGH INFORMATION; the gold labels are 32 SUPPORT and 18 CONTRADICT. The gold abstract was in the top 5 for 48 of the 50 claims. All 12 wrong verdicts are among those 48, so the errors come from the 3B model misreading evidence it had, not from retrieval misses.

Verdict accuracy needs no judge. It compares the answer's verdict with SciFact's label. Faithfulness is the share of the answer's statements the judge finds supported by the five retrieved abstracts. Relevance is the judge's 1 to 5 rating. Every judge prompt and raw reply is in `eval/results/scifact_answers.json`, and `python -m eval.answer_quality rescore` recomputes the numbers without calling a model. Rerunning the judge itself needs a Claude subscription and the Claude CLI.

This sample can't show small effects. With 50 answers the intervals are wide, so only large differences are visible. There is one judge and no human check of its labels, so I don't know how often it is wrong or which way it leans. And a faithful answer is not always a correct one, which is why I also report verdict accuracy.

### Regression check in CI

`python -m eval.regression` reruns BM25 and hybrid on all 300 queries, in about 10 to 25 s and compares them with [`eval/baseline_scifact.json`](eval/baseline_scifact.json). CI fails if any metric drops more than 0.01. CI does not load the embedding model. The dense half of hybrid comes from the committed rankings in `eval/results/scifact_dense_top20.json`. So CI catches changes to BM25, tokenization, RRF and the fusion logic, but not to the embedding model or Qdrant search.

### Reproduce

```bash
pip install -r requirements.txt
python -m eval.download_scifact             # pinned sha256, data not committed
python -m eval.run_benchmark --rewrite      # retrieval table and ablation (rewrites are cached in eval/results)
python -m eval.regression                   # the CI gate
python -m eval.answer_quality generate      # needs Ollama with llama3.2:3b
python -m eval.answer_quality judge         # needs the Claude CLI and a subscription
python -m eval.answer_quality rescore       # recompute answer scores from the saved file
```

Or `make eval` for the first three. Each result file records the command, git commit, dataset checksum, model names, seed and date. I ran them on a Windows laptop with a 4 GB GPU; the retrieval benchmark used CPU only.

SciFact (Wadden et al., 2020) is licensed CC BY-NC 2.0. The dataset is not in this repo, but `eval/results/scifact_answers.json` quotes the abstracts each answer was given, because the judge prompts include them.

## Limitations

- **Retrieval is measured on whole abstracts, not on the API's chunks.** The API splits uploads into 512-character chunks; the benchmark indexes each abstract as one document, the way BEIR scores retrieval. Chunking may cost recall that these numbers don't show.
- **One dataset.** SciFact is scientific claims against abstracts. Results on other domains, longer documents or real user questions can differ.
- **The answer sample is small and has one judge.** See above. The faithfulness and relevance numbers are from one judge on 50 answers.
- **The query-rewrite result is for one small model and the current prompt.** A stronger model or a prompt that returns only the query might help; that is untested.
- **No latency numbers.** I removed the old 4.2 s median. It was measured on the old corpus, and the run did not record the hardware. I have not measured latency since.
- **CI uses cached dense rankings.** A change to the embedding model or the Qdrant search path needs a manual `python -m eval.run_benchmark`.
- **Retrieval state lives in one process.** The BM25 index is an in-memory singleton, rebuilt over the whole corpus on every upload. Two workers would hold two different indexes, and upload time grows with the corpus.
- **Uploading a file twice indexes it twice.** Each chunk gets a random UUID, and there is no endpoint to delete a document.
- **No auth, one shared collection.** Anyone who can reach the API can upload, query and see every document. Nothing is permission-aware.
- **The API key in the UI is kept in localStorage.** Document text and answers are now rendered as text, which closes the injection path I know of, but any script running on the page could still read the key.

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_ingest.py -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html
```

## Project Structure

```
rag-eval-system/
├── app/
│   ├── main.py              # FastAPI entrypoint
│   ├── routes/
│   │   ├── ingest.py       # PDF upload & indexing
│   │   └── query.py        # Q&A endpoint
│   ├── core/
│   │   ├── embedder.py    # Ollama embeddings
│   │   ├── retriever.py   # Hybrid retrieval
│   │   ├── generator.py   # LLM generation (multi-provider)
│   │   ├── pipeline.py    # Full RAG chain
│   │   └── loaders.py     # Document loaders
│   ├── models/
│   │   └── schemas.py     # Pydantic models
│   ├── cache/
│   │   ├── query_cache.py  # exact-match response cache
│   │   └── embedding_cache.py # Embedding cache
│   └── workers/           # Async workers
├── ui/
│   └── index.html        # Web UI
├── eval/
│   ├── download_scifact.py # pinned dataset download
│   ├── bench.py          # runs the app's Retriever over BEIR
│   ├── metrics.py        # recall, MRR, nDCG, bootstrap
│   ├── run_benchmark.py  # main table and ablation
│   ├── answer_quality.py # 50-claim answer check
│   ├── regression.py     # CI regression gate
│   ├── baseline_scifact.json
│   └── results/          # committed result files
├── mlflow_tracking/
│   └── log_experiment.py  # MLflow logging
├── docs/
│   ├── LEARNING.md       # how the evaluation works
│   └── EXERCISES.md      # things to try next
├── tests/
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| Ollama | Local LLM + embeddings (llama3.2, nomic-embed-text) |
| OpenAI | External LLM provider (GPT-4o, etc.) |
| Anthropic | External LLM provider (Claude) |
| Qdrant | Vector database |
| LangChain | RAG orchestration |
| FastAPI | REST API |
| BEIR SciFact | Retrieval benchmark (recall, MRR, nDCG with bootstrap intervals) |
| MLflow | Experiment tracking service in docker-compose (the SciFact eval writes JSON result files, not MLflow runs) |
| Docker | Containerization |

## Cloud Deployment

### Option 1: DigitalOcean Droplet (Recommended)

1. **Create a Droplet**:
   - Go to https://digitalocean.com
   - Create a new Droplet (4GB+ RAM, Ubuntu 22.04)
   - Add your SSH key

2. **SSH into the server**:
   ```bash
   ssh root@your-droplet-ip
   ```

3. **Install Docker**:
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker $USER
   ```

4. **Clone and start**:
   ```bash
   git clone https://github.com/axon011/rag-eval-system.git
   cd rag-eval-system
   docker-compose up -d
   ```

5. **Configure Firewall** (optional):
   ```bash
   ufw allow 8000/tcp
   ufw allow 22/tcp
   ufw enable
   ```

6. **Access the app**:
   - Web UI: `http://your-droplet-ip:8000`
   - Qdrant: `http://your-droplet-ip:6333`
   - MLflow: `http://your-droplet-ip:5000`

**Cost**: ~$24/month for 4GB RAM

---

### Option 2: AWS EC2

1. **Launch Instance**:
   - Go to EC2 Console
   - Launch t3.large or larger (8GB RAM recommended)
   - Use Ubuntu 22.04 AMI

2. **Install Docker**:
   ```bash
   sudo apt update
   sudo apt install -y docker.io
   sudo systemctl start docker
   sudo usermod -aG docker ubuntu
   ```

3. **Configure Security Group**:
   - Open ports: 8000, 6333, 5000, 11434

4. **Deploy**:
   ```bash
   git clone https://github.com/axon011/rag-eval-system.git
   cd rag-eval-system
   docker-compose up -d
   ```

5. **Access**: `http://your-ec2-public-ip:8000`

**Cost**: ~$83/month (on-demand), ~$30/month (spot)

---

### Option 3: Google Cloud Platform

1. **Create VM**:
   - Go to GCP Console
   - Create VM with e2-standard-4 (4 vCPU, 16GB)
   - Allow HTTP/HTTPS traffic

2. **Install Docker**:
   ```bash
   sudo apt update && sudo apt install -y docker.io
   sudo systemctl start docker
   ```

3. **Deploy**:
   ```bash
   git clone https://github.com/axon011/rag-eval-system.git
   cd rag-eval-system
   docker-compose up -d
   ```

4. **Configure Firewall**:
   - Add firewall rules for ports 8000, 6333, 5000, 11434

**Cost**: ~$67/month

---

### Option 4: Using External LLM (No GPU Required)

For cheaper cloud deployment, use OpenAI instead of local Ollama:

1. **Edit `.env`**:
   ```bash
   # Use OpenAI instead of Ollama
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-your-key-here
   OPENAI_MODEL=gpt-4o
   ```

2. **Remove Ollama** from docker-compose.yml (optional)

3. **Deploy to Render/Railway** (cheaper than VM):
   - Connect GitHub repo
   - Set environment variables
   - Deploy

---

### Quick Demo: ngrok (Local to Public URL)

To share your local instance temporarily:

1. **Install ngrok**:
   ```bash
   # Windows
   winget install ngrok

   # Linux/Mac
   brew install ngrok
   ```

2. **Tunnel port 8000**:
   ```bash
   ngrok http 8000
   ```

3. **Share the URL**: Anyone can access your local RAG system via the ngrok URL

---

### Production Considerations

1. **Use OpenAI/Anthropic** instead of Ollama for cloud (no GPU needed)
2. **Add authentication** to FastAPI endpoints
3. **Use Qdrant Cloud** (https://qdrant.tech) for managed vector DB
4. **Set up domain** with Nginx + SSL (Let's Encrypt)
5. **Configure backups** for Qdrant data

## License

MIT License
