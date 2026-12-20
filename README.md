![RAG Chatbot](assets/banner.png)

# RAG Chatbot

A chatbot that answers questions using **only your own documents**. It combines semantic search over a vector database with a large language model (LLM), so answers are grounded in your PDFs and cite their sources.

The repository includes a sample set of Spanish medicine leaflets and a furniture assembly manual to try it out.

## Why a self-hosted RAG instead of ChatGPT or Claude?

A general-purpose chatbot answers from what it learned during training — it doesn't know your specific documents, and it can hallucinate when it doesn't actually have the answer. This project solves that in three ways:

1. **Verifiable answers, not invented ones.** The LLM is instructed to answer *only* from what was retrieved from your PDFs, never from its general knowledge. Every answer cites the exact source document and page, so you can check where each claim comes from — something a general-purpose chat can't give you.

2. **Your data stays under your control.** The full set of documents lives only in your own local ChromaDB — never uploaded to, trained on, or stored by a third party. At answer time, only the handful of fragments relevant to that specific question are sent to the LLM (Groq) to generate the wording — not your whole knowledge base. That's a very different exposure than pasting whole manuals into a generic chat or handing your documents over to a vendor's platform.

3. **Much cheaper to run.** Instead of sending the model your whole knowledge base or a huge context window on every call (expensive in tokens with models like GPT-4 or Claude), the system retrieves only the 3-10 chunks that are actually relevant to the question and passes just those to the LLM. That cuts token usage per query dramatically compared to relying on a large general-purpose model with a massive context.

In short: this is the foundation for a business-specific AI assistant — accurate, auditable, with your data under your control, and cheap to scale — instead of depending on a general chatbot that doesn't know your information and costs more per query.

## How it works

The system has two phases:

**1. Document ingestion**
1. Text is extracted from each PDF (text-based PDFs; scanned documents are not supported yet).
2. The text is split into overlapping chunks.
3. Each chunk is turned into an embedding (a vector that represents its meaning).
4. Embeddings are stored in **ChromaDB** together with metadata such as document and page.

**2. Question answering**
1. The user's question is turned into an embedding.
2. A semantic search retrieves the top-K most similar chunks.
3. A prompt is built with the question and the retrieved context.
4. The LLM (via **Groq**) generates an answer that cites its sources. If nothing relevant is found, it says so.

```
PDF ──▶ Text extraction + chunking ──▶ Embeddings ──▶ ChromaDB
                                                         │
Question ──▶ Question embedding ──▶ Top-K similar chunks ◀┘
                                         │
                                         ▼
                          Prompt (context + question) ──▶ LLM (Groq) ──▶ Answer + sources
```

## Tech stack

| Component | Technology |
|-----------|------------|
| API | FastAPI + Uvicorn |
| Vector database | ChromaDB (local, persistent) |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| LLM | Groq (default model `openai/gpt-oss-20b`) |
| PDF processing | PyMuPDF |
| User interface | Custom HTML/CSS/JS (`web/`) |

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/documents` | Uploads one or more PDFs and indexes them in Chroma (chunking included) |
| `GET` | `/documents` | Lists indexed documents and how many chunks each has |
| `DELETE` | `/documents/{source}` | Removes a document (and all its chunks) from the collection |
| `POST` | `/build` | (CLI-compatible) Indexes from an already generated `chunks.jsonl` |
| `POST` | `/search` | Returns the top-K most similar chunks for a query |
| `POST` | `/answer` | Retrieves context and generates the final answer with the LLM, citing sources |
| `GET` | `/models` | Lists the chat/text models currently active on your Groq account |
| `POST` | `/config/api-key` | Updates the Groq API key in memory (local testing only — not persisted) |
| `GET` | `/health` | Health check |

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Groq API key

Create a `.env` file:

```
GROQ_API_KEY=your_api_key
```

### 3. Start the API and the interface

```bash
# Terminal 1 — API
cd app
uvicorn app_chroma:app --reload       # API at http://127.0.0.1:8000

# Terminal 2 — web interface
cd web
python -m http.server 5500            # Chat interface at http://127.0.0.1:5500
```

If the collection is empty on startup, the sample PDFs in `app/docs/` are indexed automatically (`SEED_ON_EMPTY=true`).

### 4. Index your own documents

The easiest way is the **Configuración** screen in the web interface (upload PDFs, see indexed documents, delete them) or calling the API directly:

```bash
curl -X POST http://127.0.0.1:8000/documents -F "files=@mydoc.pdf"
```

Alternatively, the original two-step CLI flow is still available (from the `app/` folder) and is compatible with `POST /build`:

```bash
# Split a PDF into chunks
python PdfProcessor.py ./docs/ejemplo.pdf --size 1200 --overlap 200 --out ./out/chunks.jsonl

# Generate embeddings and store them in Chroma
python embeddings_chroma.py build --chunks ./out/chunks.jsonl --outdir ./chroma_store --collection rag_chunks --model paraphrase-multilingual-MiniLM-L12-v2
```

### 5. Or run it with Docker

```bash
docker build -t rag-chatbot .
docker run -p 8000:8000 --env-file .env rag-chatbot
```

The Dockerfile only ships the API (`app_chroma.py` with Uvicorn); run the web interface separately (step 3) pointed at the container's URL.

## Project structure

```
assets/                     # README images (banner, etc.)
Dockerfile                  # Container image for the API
web/                        # Web interface (HTML/CSS/JS, talks to the API over fetch)
├── index.html
├── css/styles.css
└── js/app.js
app/
├── PdfProcessor.py         # Text extraction and chunking
├── embeddings_chroma.py    # Embeddings + ChromaDB index
├── app_chroma.py           # FastAPI (documents, models, config, build, search, answer)
├── streamlit_app.py        # Earlier Streamlit interface (kept for reference)
├── services/               # LLM (Groq) and RAG helpers
└── docs/                   # Sample PDFs (used to auto-seed an empty collection)
```

## Author

**Fadoua Hathouti Lahrech** · [fadouahathouti.es](https://fadouahathouti.es) · [GitHub](https://github.com/FaduaHT)
