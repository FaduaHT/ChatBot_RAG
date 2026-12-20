"""
FastAPI para RAG usando **Chroma** como almacén vectorial local (sin login)

Endpoints:
- POST   /documents       → Sube uno o varios PDF, los indexa en Chroma (chunking incluido)
- GET    /documents        → Lista los documentos indexados (nº de chunks por fuente)
- DELETE /documents/{source} → Elimina un documento de la colección
- POST   /build            → (compat. CLI) indexa desde un chunks.jsonl ya generado
- POST   /search           → Consulta top-k en la colección de Chroma
- POST   /answer            → Recupera contexto y llama a Groq para generar respuesta con fuentes

Requisitos:
    pip install -r requirements.txt

Ejecutar:
    uvicorn app_chroma:app --reload --port 8000

Variables de entorno relevantes (ver .env.example):
    GROQ_API_KEY, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, SEED_ON_EMPTY, SEED_DIR
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Cargar variables de entorno desde .env (GROQ_API_KEY, etc.)
load_dotenv()

# Servicios propios (LLM y utilidades RAG)
from services.llm_groq import chat_complete
from services.rag_utils import format_context, build_messages
from services.groq_config import list_models as groq_list_models, set_api_key as groq_set_api_key

# Wrapper local para construir índice (ingesta)
from embeddings_chroma import ChromaIndex, load_chunks_jsonl
from PdfProcessor import chunk_pdf

# -------------------------------------------------------------------
# Configuración por defecto (una colección por despliegue)
# -------------------------------------------------------------------

DEFAULT_OUTDIR = os.getenv("CHROMA_DIR", "./chroma_store")
DEFAULT_COLLECTION = os.getenv("COLLECTION_NAME", "rag_chunks")
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

app = FastAPI(title="RAG API (Chroma)", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def seed_if_empty() -> None:
    """Si la colección está vacía (p.ej. tras un redeploy en disco efímero),
    la rellena con los PDF de ejemplo en SEED_DIR para que la demo nunca
    arranque vacía."""
    if os.getenv("SEED_ON_EMPTY", "true").lower() != "true":
        return
    try:
        idx = ChromaIndex(
            outdir=DEFAULT_OUTDIR, collection=DEFAULT_COLLECTION, model_name=DEFAULT_MODEL
        )
        if idx.count() > 0:
            return
        seed_dir = os.getenv("SEED_DIR", os.path.join(os.path.dirname(__file__), "docs"))
        if not os.path.isdir(seed_dir):
            return
        for fname in sorted(os.listdir(seed_dir)):
            if fname.lower().endswith(".pdf"):
                chunks = chunk_pdf(os.path.join(seed_dir, fname), source_name=fname)
                if chunks:
                    idx.build_from_chunks(chunks)
    except Exception as e:
        print(f"[seed] No se pudo sembrar el índice inicial: {e}")

# -------------------------------------------------------------------
# Utilidades Chroma (cliente y recuperación unificada)
# -------------------------------------------------------------------


def _get_chroma_collection(outdir: str, collection_name: str):
    """
    Devuelve la colección de Chroma, siendo compatible con chromadb >=0.5 (PersistentClient)
    y anteriores (Client + Settings). No crea duplicados si ya existe.
    """
    try:
        # chromadb >= 0.5
        from chromadb import PersistentClient

        client = PersistentClient(path=outdir)
        col = client.get_or_create_collection(name=collection_name)
        return col
    except Exception:
        # fallback a versiones anteriores
        from chromadb import Client
        from chromadb.config import Settings

        client = Client(Settings(persist_directory=outdir))
        col = client.get_or_create_collection(name=collection_name)
        return col


def retrieve_context_full(outdir: str, collection_name: str, query: str, top_k: int):
    """
    Recupera de Chroma: documentos, metadatas, distances e ids (si los expone la versión).
    Compatible con versiones que NO permiten 'ids' en include.
    """
    col = _get_chroma_collection(outdir=outdir, collection_name=collection_name)

    # NO pedir 'ids' en include (algunas versiones lo rechazan)
    res = col.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],  # <- sin 'ids'
    )

    docs = (res.get("documents") or [[]])[0]
    raw_metas = (res.get("metadatas") or [[]])[0]
    metas = [(m or {}) for m in raw_metas]  # <--- clave
    dists = (res.get("distances") or [[]])[0]
    ids = (
        (res.get("ids") or [[]])[0]
        if res.get("ids")
        else [f"doc_{i+1}" for i in range(len(docs))]
    )
    return docs, metas, dists, ids


# -------------------------------------------------------------------
# Schemas
# -------------------------------------------------------------------


class BuildRequest(BaseModel):
    chunks_path: str = Field(..., description="Ruta a chunks.jsonl")
    outdir: str = Field(DEFAULT_OUTDIR, description="Carpeta de almacenamiento de Chroma")
    collection: str = Field(DEFAULT_COLLECTION, description="Nombre de la colección")
    model: str = Field(DEFAULT_MODEL, description="Modelo SBERT")
    metric: str = Field("cosine", description="Métrica (cosine|l2|ip)")


class BuildResponse(BaseModel):
    outdir: str
    collection: str
    model: str
    metric: str
    count: int


class SearchRequest(BaseModel):
    outdir: str = Field(DEFAULT_OUTDIR, description="Carpeta de almacenamiento de Chroma")
    collection: str = Field(DEFAULT_COLLECTION, description="Nombre de la colección")
    query: str = Field(..., description="Consulta de usuario")
    topk: int = Field(5, ge=1, le=100)  # mantener compatibilidad con tu /search
    model: str = Field(DEFAULT_MODEL, description="Modelo SBERT (debe coincidir)")
    metric: str = Field(
        "cosine", description="Métrica (debe coincidir con la colección)"
    )


class Hit(BaseModel):
    score: float
    id: str
    text: str


class SearchResponse(BaseModel):
    results: List[Hit]


class AnswerRequest(BaseModel):
    # Recuperación (mismos campos que /search para unificar)
    outdir: str = Field(DEFAULT_OUTDIR, description="Carpeta de almacenamiento de Chroma")
    collection: str = Field(DEFAULT_COLLECTION, description="Nombre de la colección")
    query: str = Field(..., description="Pregunta del usuario")
    top_k: int = Field(5, ge=1, le=50)

    # LLM (Groq)
    model: str = Field(DEFAULT_LLM_MODEL, description="Modelo LLM Groq")
    temperature: float = Field(0.2, ge=0.0, le=1.0)
    max_tokens: int = Field(512, ge=64, le=4096)

    # Historial de conversación (solo para dar contexto al LLM, no a la recuperación)
    history: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Turnos previos [{'role': 'user'|'assistant', 'content': str}]",
    )


class SourceItem(BaseModel):
    idx: int
    source: Optional[str] = None
    page: Optional[str] = None
    score: float
    snippet: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    used_model: str
    sources: List[SourceItem]


# -------------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------------


@app.post("/build", response_model=BuildResponse)
def build_index(req: BuildRequest):
    if not os.path.exists(req.chunks_path):
        raise HTTPException(status_code=400, detail="chunks_path no existe")
    chunks = load_chunks_jsonl(req.chunks_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="chunks.jsonl vacío o inválido")

    idx = ChromaIndex(
        outdir=req.outdir,
        collection=req.collection,
        metric=req.metric,
        model_name=req.model,
    )
    idx.build_from_chunks(chunks)

    return BuildResponse(
        outdir=os.path.abspath(req.outdir),
        collection=req.collection,
        model=req.model,
        metric=req.metric,
        count=len(chunks),
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """
    Devuelve hits "en crudo" (score/id/text) para depuración o UI avanzada.
    Internamente usa la misma recuperación que /answer.
    """
    try:
        docs, metas, dists, ids = retrieve_context_full(
            outdir=req.outdir,
            collection_name=req.collection,
            query=req.query,
            top_k=req.topk,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"No se pudo abrir/consultar la colección: {e}"
        )

    # Construimos hits a partir de la recuperación nativa:
    hits = [
        Hit(score=float(s), id=str(i), text=(t or ""))
        for (s, i, t) in zip(dists, ids, docs)
    ]
    return SearchResponse(results=hits)


@app.post("/answer", response_model=AnswerResponse, tags=["RAG Answer"])
def get_answer(body: AnswerRequest):
    """
    Un solo paso para el cliente: recupera contexto y genera respuesta con Groq.
    """
    q = (body.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="La query no puede estar vacía.")

    # 1) Recuperación desde Chroma (compartida con /search)
    try:
        docs, metas, dists, _ids = retrieve_context_full(
            outdir=body.outdir,
            collection_name=body.collection,
            query=q,
            top_k=body.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error consultando Chroma: {e}")

    if not docs:
        return AnswerResponse(
            question=q,
            answer="No he encontrado información relevante en tus documentos para responder a esta pregunta.",
            used_model=body.model,
            sources=[],
        )

    # 2) Preparar contexto legible + mensajes para el LLM
    context_str = format_context(docs, metas, dists)
    messages = build_messages(q, context_str, history=body.history)

    # 3) Llamada a Groq (usa tu helper services.llm_groq.chat_complete)
    try:
        answer = chat_complete(
            messages=messages,
            model=body.model,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error llamando a Groq: {e}")

    # 4) Fuentes compactas
    sources: List[SourceItem] = []
    for i, (txt, meta, score) in enumerate(zip(docs, metas, dists), start=1):
        safe_meta = meta or {}
        sources.append(
            SourceItem(
                idx=i,
                source=(
                    safe_meta.get("source")
                    or safe_meta.get("filename")
                    or safe_meta.get("doc_id")
                ),
                page=str(safe_meta.get("page") or safe_meta.get("page_num") or ""),
                score=float(score) if score is not None else 0.0,
                snippet=(txt or "")[:350],
            )
        )

    return AnswerResponse(
        question=q,
        answer=answer,
        used_model=body.model,
        sources=sources,
    )


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int


class DeleteResponse(BaseModel):
    source: str
    deleted_chunks: int


@app.post("/documents", response_model=BuildResponse, tags=["Documentos"])
async def upload_documents(
    files: List[UploadFile] = File(..., description="Uno o varios PDF"),
    outdir: str = DEFAULT_OUTDIR,
    collection: str = DEFAULT_COLLECTION,
    chunk_size: int = 1200,
    overlap: int = 200,
):
    """Sube PDF(s), los parte en chunks (con página de origen) y los indexa en Chroma."""
    idx = ChromaIndex(
        outdir=outdir, collection=collection, metric="cosine", model_name=DEFAULT_MODEL
    )
    total = 0
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400, detail=f"'{f.filename}' no es un PDF"
            )
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(await f.read())
            tmp_path = tmp.name
        try:
            chunks = chunk_pdf(
                tmp_path,
                chunk_size=chunk_size,
                overlap=overlap,
                source_name=f.filename,
            )
            if chunks:
                idx.build_from_chunks(chunks)
                total += len(chunks)
        finally:
            os.remove(tmp_path)

    return BuildResponse(
        outdir=os.path.abspath(outdir),
        collection=collection,
        model=DEFAULT_MODEL,
        metric="cosine",
        count=total,
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["Documentos"])
def list_documents(outdir: str = DEFAULT_OUTDIR, collection: str = DEFAULT_COLLECTION):
    """Lista los documentos indexados y cuántos chunks tiene cada uno."""
    idx = ChromaIndex(
        outdir=outdir, collection=collection, metric="cosine", model_name=DEFAULT_MODEL
    )
    docs = idx.list_documents()
    return DocumentsResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_chunks=sum(d["chunks"] for d in docs),
    )


@app.delete("/documents/{source}", response_model=DeleteResponse, tags=["Documentos"])
def delete_document(
    source: str, outdir: str = DEFAULT_OUTDIR, collection: str = DEFAULT_COLLECTION
):
    """Elimina de la colección todos los chunks de un documento por su nombre de origen."""
    idx = ChromaIndex(
        outdir=outdir, collection=collection, metric="cosine", model_name=DEFAULT_MODEL
    )
    deleted = idx.delete_document(source)
    if deleted == 0:
        raise HTTPException(
            status_code=404, detail=f"No se encontró el documento '{source}'"
        )
    return DeleteResponse(source=source, deleted_chunks=deleted)


class ModelInfo(BaseModel):
    id: str
    context_window: Optional[int] = None


class ModelsResponse(BaseModel):
    models: List[ModelInfo]


@app.get("/models", response_model=ModelsResponse, tags=["Config"])
def get_models():
    """Lista los modelos de chat/texto actualmente activos en la cuenta de Groq."""
    try:
        models = groq_list_models()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"No se pudo consultar Groq: {e}")
    return ModelsResponse(models=[ModelInfo(**m) for m in models])


class ApiKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=10, description="Nueva GROQ_API_KEY")


class ApiKeyResponse(BaseModel):
    status: str


@app.post("/config/api-key", response_model=ApiKeyResponse, tags=["Config"])
def set_groq_api_key(body: ApiKeyRequest):
    """Actualiza la GROQ_API_KEY usada por el proceso actual.

    Solo en memoria: no se escribe en .env y se pierde al reiniciar la API.
    Pensado para pruebas locales, no para un despliegue público.
    """
    groq_set_api_key(body.api_key)
    return ApiKeyResponse(status="ok")


@app.get("/health")
def health():
    return {"status": "ok"}
