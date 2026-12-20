import requests
import streamlit as st

st.set_page_config(page_title="RAG ChatBot", page_icon="🤖", layout="wide")

# ----------------------------------------------------------------------------
# Estilos
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --accent: #6C5CE7; }
    .block-container { padding-top: 2rem; max-width: 1100px; }
    .app-header {
        display: flex; align-items: center; gap: .75rem; margin-bottom: .25rem;
    }
    .app-header h1 { font-size: 1.9rem; margin: 0; }
    .app-subtitle { color: var(--text-color, #888); margin-bottom: 1.5rem; }
    .source-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 10px;
        padding: .75rem 1rem;
        margin-bottom: .5rem;
        background: rgba(128,128,128,0.06);
    }
    .source-card .meta { font-size: .8rem; opacity: .75; margin-bottom: .25rem; }
    .doc-row {
        display: flex; align-items: center; justify-content: space-between;
        border: 1px solid rgba(128,128,128,0.25); border-radius: 10px;
        padding: .6rem 1rem; margin-bottom: .5rem;
    }
    .empty-state {
        text-align: center; padding: 2.5rem 1rem; opacity: .75;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-header"><h1>🤖 RAG ChatBot</h1></div>'
    '<div class="app-subtitle">Pregunta sobre tus propios documentos PDF — '
    'respuestas con citas a la fuente y la página exacta.</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Estado de sesión
# ----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, sources?}]

FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

if "available_models" not in st.session_state:
    st.session_state.available_models = FALLBACK_MODELS


def api_url(path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


def fetch_models() -> list[str]:
    """Pregunta a la API qué modelos de Groq están activos ahora mismo."""
    try:
        resp = requests.get(api_url("/models"), timeout=15)
        if resp.status_code == 200:
            ids = [m["id"] for m in resp.json().get("models", [])]
            if ids:
                return ids
    except Exception:
        pass
    return FALLBACK_MODELS


# ----------------------------------------------------------------------------
# Sidebar — configuración
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuración")
    base_url = st.text_input("URL de la API", value="http://127.0.0.1:8000")

    with st.expander("Parámetros del modelo", expanded=False):
        col_models, col_refresh = st.columns([4, 1])
        with col_refresh:
            if st.button("🔄", help="Actualizar lista de modelos desde Groq"):
                st.session_state.available_models = fetch_models()
        with col_models:
            model = st.selectbox(
                "Modelo Groq",
                options=st.session_state.available_models,
                index=0,
                help="Modelo de lenguaje usado para generar la respuesta. "
                "Pulsa 🔄 para traer la lista real desde tu cuenta de Groq.",
            )
        temperature = st.slider("temperature", 0.0, 1.0, 0.2, step=0.05)
        max_tokens = st.number_input(
            "max_tokens", min_value=64, max_value=4096, value=700, step=50
        )
        top_k = st.slider("top_k (fragmentos recuperados)", 1, 20, 5, step=1)

    with st.expander("🔑 Clave de Groq", expanded=False):
        st.caption(
            "Solo para pruebas locales: cambia la clave en memoria del servidor "
            "en marcha. No se guarda en `.env` y se pierde al reiniciar la API."
        )
        new_api_key = st.text_input("GROQ_API_KEY", type="password")
        if st.button("Actualizar clave", disabled=not new_api_key):
            try:
                r = requests.post(
                    api_url("/config/api-key"), json={"api_key": new_api_key}, timeout=15
                )
                if r.status_code == 200:
                    st.success("Clave actualizada en el servidor.")
                    st.session_state.available_models = fetch_models()
                else:
                    st.error(f"Error {r.status_code}: {r.text}")
            except Exception as e:
                st.error(f"No se pudo contactar con la API: {e}")

    with st.expander("Avanzado (colección Chroma)", expanded=False):
        outdir = st.text_input("outdir", value="./chroma_store")
        collection = st.text_input("collection", value="rag_chunks")

    st.markdown("---")
    if st.button("🗑️ Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📚 {len(sources)} fuente(s) citada(s)"):
        for s in sources:
            src = s.get("source") or "desconocido"
            page = s.get("page") or ""
            score = s.get("score")
            snippet = s.get("snippet") or ""
            st.markdown(
                f'<div class="source-card">'
                f'<div class="meta">[{s.get("idx")}] {src}'
                f'{" · p. " + str(page) if page else ""}'
                f'{" · score " + f"{score:.3f}" if isinstance(score, (int, float)) else ""}'
                f"</div>{snippet}</div>",
                unsafe_allow_html=True,
            )


# ----------------------------------------------------------------------------
# Pestañas
# ----------------------------------------------------------------------------
tab_chat, tab_docs = st.tabs(["💬 Chat", "📄 Documentos"])

# ---- Tab Chat --------------------------------------------------------------
with tab_chat:
    # Se llama ya aquí para saber si llega una pregunta nueva en este mismo rerun
    # (Streamlit fija este widget abajo del todo independientemente de dónde se declare).
    question = st.chat_input("Escribe tu pregunta...")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            sources = msg.get("sources")
            if sources:
                render_sources(sources)

    if not st.session_state.messages and not question:
        st.markdown(
            '<div class="empty-state">Escribe una pregunta abajo para empezar.<br>'
            'Si no has subido ningún PDF todavía, hazlo en la pestaña '
            '<b>📄 Documentos</b>.</div>',
            unsafe_allow_html=True,
        )

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1][-8:]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Buscando en los documentos y generando respuesta..."):
                try:
                    resp = requests.post(
                        api_url("/answer"),
                        json={
                            "outdir": outdir,
                            "collection": collection,
                            "query": question,
                            "top_k": int(top_k),
                            "model": model,
                            "temperature": float(temperature),
                            "max_tokens": int(max_tokens),
                            "history": history,
                        },
                        timeout=180,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data.get("answer", "(sin contenido)")
                        sources = data.get("sources") or []
                        st.write(answer)
                        if sources:
                            render_sources(sources)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    else:
                        err = resp.json().get("detail", resp.text) if resp.headers.get(
                            "Content-Type", ""
                        ).startswith("application/json") else resp.text
                        st.error(f"Error {resp.status_code}: {err}")
                        st.session_state.messages.append(
                            {"role": "assistant", "content": f"⚠️ Error: {err}"}
                        )
                except Exception as e:
                    st.error(f"No se pudo contactar con la API: {e}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"⚠️ No se pudo contactar con la API: {e}"}
                    )

# ---- Tab Documentos ---------------------------------------------------------
with tab_docs:
    st.subheader("Subir documentos")
    uploaded = st.file_uploader(
        "Arrastra uno o varios PDF", type="pdf", accept_multiple_files=True
    )
    if st.button("📥 Indexar documentos", type="primary", disabled=not uploaded):
        files_payload = [
            ("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded
        ]
        with st.spinner("Extrayendo texto, generando embeddings e indexando..."):
            try:
                resp = requests.post(
                    api_url("/documents"),
                    params={"outdir": outdir, "collection": collection},
                    files=files_payload,
                    timeout=300,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"Indexados {data.get('count', 0)} fragmentos nuevos.")
                else:
                    st.error(f"Error {resp.status_code}: {resp.text}")
            except Exception as e:
                st.error(f"No se pudo contactar con la API: {e}")

    st.markdown("---")
    st.subheader("Documentos indexados")
    if st.button("🔄 Actualizar lista"):
        st.rerun()

    try:
        resp = requests.get(
            api_url("/documents"),
            params={"outdir": outdir, "collection": collection},
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            docs = data.get("documents") or []
            if not docs:
                st.markdown(
                    '<div class="empty-state">Todavía no hay documentos indexados. '
                    "Sube un PDF arriba para empezar.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(f"{len(docs)} documento(s) · {data.get('total_chunks', 0)} fragmentos en total")
                for d in docs:
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown(
                            f'<div class="doc-row"><span>📄 <b>{d["source"]}</b> '
                            f'— {d["chunks"]} fragmento(s)</span></div>',
                            unsafe_allow_html=True,
                        )
                    with col2:
                        if st.button("Eliminar", key=f"del_{d['source']}"):
                            del_resp = requests.delete(
                                api_url(f"/documents/{d['source']}"),
                                params={"outdir": outdir, "collection": collection},
                                timeout=30,
                            )
                            if del_resp.status_code == 200:
                                st.rerun()
                            else:
                                st.error(f"No se pudo eliminar: {del_resp.text}")
        else:
            st.error(f"Error {resp.status_code} al listar documentos.")
    except Exception as e:
        st.error(f"No se pudo contactar con la API: {e}")
