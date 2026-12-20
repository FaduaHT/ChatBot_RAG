(function () {
  "use strict";

  // ---------------------------------------------------------------
  // State
  // ---------------------------------------------------------------
  var state = {
    apiBase: localStorage.getItem("rag_api_base") || "http://127.0.0.1:8000",
    messages: [], // {role, content, sources?, error?}
    lastTrace: [], // sources from the last /answer call
  };

  function apiUrl(path) {
    return state.apiBase.replace(/\/+$/, "") + path;
  }

  function escapeHtml(str) {
    var div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  // ---------------------------------------------------------------
  // API calls
  // ---------------------------------------------------------------
  function checkHealth() {
    return fetch(apiUrl("/health"), { method: "GET" }).then(function (r) {
      return r.ok;
    });
  }

  function fetchModels() {
    return fetch(apiUrl("/models"))
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        return (data.models || []).map(function (m) { return m.id; });
      });
  }

  function fetchDocuments() {
    return fetch(apiUrl("/documents")).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  function askQuestion(query, history, opts) {
    return fetch(apiUrl("/answer"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: query,
        history: history,
        model: opts.model,
        temperature: opts.temperature,
        max_tokens: 700,
        top_k: opts.topK,
      }),
    }).then(function (r) {
      return r.json().then(function (data) {
        if (!r.ok) throw new Error(data.detail || "HTTP " + r.status);
        return data;
      });
    });
  }

  function uploadDocuments(files) {
    var fd = new FormData();
    Array.prototype.forEach.call(files, function (f) { fd.append("files", f); });
    return fetch(apiUrl("/documents"), { method: "POST", body: fd }).then(function (r) {
      return r.json().then(function (data) {
        if (!r.ok) throw new Error(data.detail || "HTTP " + r.status);
        return data;
      });
    });
  }

  function deleteDocument(source) {
    return fetch(apiUrl("/documents/" + encodeURIComponent(source)), { method: "DELETE" }).then(function (r) {
      return r.json().then(function (data) {
        if (!r.ok) throw new Error(data.detail || "HTTP " + r.status);
        return data;
      });
    });
  }

  function updateApiKey(key) {
    return fetch(apiUrl("/config/api-key"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: key }),
    }).then(function (r) {
      return r.json().then(function (data) {
        if (!r.ok) throw new Error(data.detail || "HTTP " + r.status);
        return data;
      });
    });
  }

  // ---------------------------------------------------------------
  // Nav / screens
  // ---------------------------------------------------------------
  var navButtons = document.querySelectorAll(".nav-links [data-screen]");
  var screens = document.querySelectorAll(".screen");

  function showScreen(name) {
    screens.forEach(function (s) { s.hidden = s.dataset.screen !== name; });
    navButtons.forEach(function (b) { b.setAttribute("aria-current", String(b.dataset.screen === name)); });
  }
  navButtons.forEach(function (b) {
    b.addEventListener("click", function () { showScreen(b.dataset.screen); });
  });
  document.querySelectorAll("[data-goto]").forEach(function (b) {
    b.addEventListener("click", function () { showScreen(b.dataset.goto); });
  });

  function refreshNavStatus() {
    var dot = document.getElementById("nav-status-dot");
    var text = document.getElementById("nav-status-text");
    checkHealth().then(function (ok) {
      dot.className = "dot " + (ok ? "ok" : "error");
      text.textContent = ok ? "API conectada" : "API sin respuesta";
    }).catch(function () {
      dot.className = "dot error";
      text.textContent = "API sin respuesta";
    });
  }

  // ---------------------------------------------------------------
  // Chat (screen: Preguntas)
  // ---------------------------------------------------------------
  var chatLog = document.getElementById("chat-log");
  var chatEmpty = document.getElementById("chat-empty");
  var askForm = document.getElementById("ask-form");
  var askInput = document.getElementById("ask-input");
  var askSubmit = document.getElementById("ask-submit");
  var sourcesPanel = document.getElementById("sources-panel");

  function renderSourcesPanel(sources) {
    if (!sources || !sources.length) {
      sourcesPanel.innerHTML = '<p class="muted-note">Aquí aparecerán las fuentes citadas en la última respuesta.</p>';
      return;
    }
    sourcesPanel.innerHTML = sources.map(function (s) {
      return (
        '<div class="read-note">' +
        '<span class="n">' + s.idx + '</span>' +
        '<span class="src">' + escapeHtml(s.source || "desconocido") + '</span>' +
        '<span class="meta">' +
        (s.page ? "página " + escapeHtml(s.page) + " · " : "") +
        "similitud " + (typeof s.score === "number" ? s.score.toFixed(2) : s.score) +
        "</span></div>"
      );
    }).join("");
  }

  function renderChat() {
    if (!state.messages.length) {
      chatLog.innerHTML = "";
      chatLog.appendChild(chatEmpty);
      return;
    }
    chatLog.innerHTML = state.messages.map(function (m) {
      if (m.role === "user") {
        return '<div class="chat-turn"><p class="read-query">“' + escapeHtml(m.content) + '”</p></div>';
      }
      var cls = "read-answer" + (m.loading ? " loading" : "") + (m.error ? " error" : "");
      var cites = "";
      if (m.sources && m.sources.length) {
        cites = m.sources.map(function (s) { return "<sup>" + s.idx + "</sup>"; }).join("");
      }
      return '<div class="chat-turn"><p class="' + cls + '">' + escapeHtml(m.content) + cites + "</p></div>";
    }).join("");
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderTrace() {
    var wrap = document.getElementById("trace-wrap");
    var term = document.getElementById("term-fuentes");
    if (!state.lastTrace.length) {
      wrap.innerHTML = '<p class="muted-note">Haz una pregunta en la pestaña Preguntas para ver aquí los fragmentos recuperados.</p>';
      term.textContent = "// sin preguntas todavía";
      return;
    }
    wrap.innerHTML =
      '<table class="trace-table"><thead><tr><th>#</th><th>fuente</th><th>pág.</th><th>score</th></tr></thead><tbody>' +
      state.lastTrace.map(function (s) {
        var pct = Math.max(0, Math.min(100, Math.round((s.score || 0) * 100)));
        return (
          "<tr><td class='num'>" + s.idx + "</td>" +
          "<td>" + escapeHtml(s.source || "desconocido") + "</td>" +
          "<td class='num'>" + escapeHtml(s.page || "-") + "</td>" +
          "<td><div class='trace-score'><div class='bar'><span style='width:" + pct + "%'></span></div>" +
          "<span class='val'>" + (typeof s.score === "number" ? s.score.toFixed(2) : s.score) + "</span></div></td></tr>"
        );
      }).join("") +
      "</tbody></table>";
    term.textContent = JSON.stringify(state.lastTrace, null, 2);
  }

  askForm.addEventListener("submit", function (e) {
    e.preventDefault();
    var question = askInput.value.trim();
    if (!question) return;

    var history = state.messages
      .filter(function (m) { return !m.loading && !m.error; })
      .slice(-8)
      .map(function (m) { return { role: m.role, content: m.content }; });

    state.messages.push({ role: "user", content: question });
    var pending = { role: "assistant", content: "Buscando en los documentos y generando respuesta…", loading: true };
    state.messages.push(pending);
    renderChat();
    askInput.value = "";
    askInput.disabled = true;
    askSubmit.disabled = true;

    var opts = {
      model: document.getElementById("cfg-model").value,
      temperature: parseFloat(document.getElementById("cfg-temp").value) || 0.2,
      topK: parseInt(document.getElementById("cfg-topk").value, 10) || 5,
    };

    askQuestion(question, history, opts)
      .then(function (data) {
        pending.loading = false;
        pending.content = data.answer || "(sin contenido)";
        pending.sources = data.sources || [];
        state.lastTrace = data.sources || [];
        renderSourcesPanel(state.lastTrace);
        renderTrace();
      })
      .catch(function (err) {
        pending.loading = false;
        pending.error = true;
        pending.content = "No se pudo obtener respuesta: " + err.message;
      })
      .finally(function () {
        askInput.disabled = false;
        askSubmit.disabled = false;
        askInput.focus();
        renderChat();
      });
  });

  // ---------------------------------------------------------------
  // Configuración: Edición (modelos)
  // ---------------------------------------------------------------
  var FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"];
  var modelSelect = document.getElementById("cfg-model");
  var modelsNote = document.getElementById("models-note");

  function populateModels(ids) {
    modelSelect.innerHTML = ids.map(function (id) { return "<option>" + escapeHtml(id) + "</option>"; }).join("");
  }

  function loadModels() {
    modelsNote.textContent = "Consultando modelos disponibles en tu cuenta de Groq…";
    modelsNote.className = "cfg-note";
    fetchModels()
      .then(function (ids) {
        if (!ids.length) throw new Error("Sin modelos activos");
        populateModels(ids);
        modelsNote.textContent = "Lista actualizada desde Groq.";
        modelsNote.className = "cfg-note ok";
      })
      .catch(function () {
        populateModels(FALLBACK_MODELS);
        modelsNote.textContent = "No se pudo consultar Groq — usando lista por defecto. Revisa la clave en Configuración.";
        modelsNote.className = "cfg-note error";
      });
  }

  // ---------------------------------------------------------------
  // Configuración: Conexión
  // ---------------------------------------------------------------
  var apiUrlInput = document.getElementById("cfg-api-url");
  apiUrlInput.value = state.apiBase;
  document.getElementById("cfg-api-test").addEventListener("click", function () {
    state.apiBase = apiUrlInput.value.trim() || state.apiBase;
    localStorage.setItem("rag_api_base", state.apiBase);
    refreshNavStatus();
    loadModels();
    loadDocuments();
  });

  // ---------------------------------------------------------------
  // Configuración: Clave de Groq
  // ---------------------------------------------------------------
  var keyInput = document.getElementById("cfg-key");
  var keyNote = document.getElementById("key-note");
  document.getElementById("cfg-key-save").addEventListener("click", function (e) {
    var btn = e.currentTarget;
    var key = keyInput.value.trim();
    if (!key) return;
    btn.disabled = true;
    keyNote.textContent = "Actualizando…";
    keyNote.className = "cfg-note";
    updateApiKey(key)
      .then(function () {
        keyNote.textContent = "Clave actualizada en el servidor.";
        keyNote.className = "cfg-note ok";
        keyInput.value = "";
        loadModels();
      })
      .catch(function (err) {
        keyNote.textContent = "Error: " + err.message;
        keyNote.className = "cfg-note error";
      })
      .finally(function () { btn.disabled = false; });
  });

  // ---------------------------------------------------------------
  // Configuración: Documentos
  // ---------------------------------------------------------------
  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("file-input");
  var uploadNote = document.getElementById("upload-note");
  var docList = document.getElementById("doc-list");
  var termDocsBody = document.getElementById("term-docs-body");

  function renderDocs(documents) {
    if (!documents.length) {
      docList.innerHTML = '<li class="muted-note">Todavía no hay documentos indexados.</li>';
      termDocsBody.innerHTML = "";
      return;
    }
    docList.innerHTML = documents.map(function (d) {
      return (
        "<li><span>" + escapeHtml(d.source) + "</span>" +
        "<span class='count'>" + d.chunks + " fragmento(s)</span>" +
        "<button type='button' class='del' data-source='" + escapeHtml(d.source) + "'>Eliminar</button></li>"
      );
    }).join("");
    termDocsBody.innerHTML = documents.map(function (d) {
      return "<tr><td>" + escapeHtml(d.source) + "</td><td>" + d.chunks + "</td></tr>";
    }).join("");

    docList.querySelectorAll(".del").forEach(function (btn) {
      btn.addEventListener("click", function () {
        btn.disabled = true;
        deleteDocument(btn.dataset.source)
          .then(loadDocuments)
          .catch(function (err) {
            uploadNote.textContent = "No se pudo eliminar: " + err.message;
            uploadNote.className = "cfg-note error";
            btn.disabled = false;
          });
      });
    });
  }

  function loadDocuments() {
    fetchDocuments()
      .then(function (data) {
        renderDocs(data.documents || []);
        document.getElementById("nav-status-text").textContent =
          (data.documents || []).length + " documento(s) indexado(s)";
      })
      .catch(function () {
        docList.innerHTML = '<li class="muted-note">No se pudo cargar la lista de documentos.</li>';
      });
  }

  function handleFiles(files) {
    if (!files || !files.length) return;
    uploadNote.textContent = "Extrayendo texto, generando embeddings e indexando…";
    uploadNote.className = "cfg-note";
    uploadDocuments(files)
      .then(function (data) {
        uploadNote.textContent = "Indexados " + (data.count || 0) + " fragmentos nuevos.";
        uploadNote.className = "cfg-note ok";
        loadDocuments();
      })
      .catch(function (err) {
        uploadNote.textContent = "Error: " + err.message;
        uploadNote.className = "cfg-note error";
      });
  }

  fileInput.addEventListener("change", function () { handleFiles(fileInput.files); });
  ["dragenter", "dragover"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.add("drag"); });
  });
  ["dragleave", "drop"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.remove("drag"); });
  });
  dropzone.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) handleFiles(e.dataTransfer.files);
  });

  // ---------------------------------------------------------------
  // Info popovers (Edición)
  // ---------------------------------------------------------------
  var infoButtons = document.querySelectorAll(".info-btn");
  function closeAllInfo(except) {
    infoButtons.forEach(function (b) {
      if (b === except) return;
      b.setAttribute("aria-expanded", "false");
      var pop = document.querySelector('.info-pop[data-pop="' + b.dataset.info + '"]');
      if (pop) pop.hidden = true;
    });
  }
  infoButtons.forEach(function (btn) {
    btn.addEventListener("click", function (e) {
      e.stopPropagation();
      var pop = document.querySelector('.info-pop[data-pop="' + btn.dataset.info + '"]');
      var opening = pop.hidden;
      closeAllInfo(btn);
      pop.hidden = !opening;
      btn.setAttribute("aria-expanded", String(opening));
    });
  });
  document.addEventListener("click", function () { closeAllInfo(null); });

  // ---------------------------------------------------------------
  // Floating terminal drawer
  // ---------------------------------------------------------------
  var fab = document.getElementById("term-fab");
  var drawer = document.getElementById("term-drawer");
  var closeBtn = document.getElementById("term-close");

  function setDrawerOpen(open) {
    drawer.hidden = !open;
    fab.setAttribute("aria-expanded", String(open));
    if (open) renderEnvTab();
  }
  fab.addEventListener("click", function () { setDrawerOpen(drawer.hidden); });
  closeBtn.addEventListener("click", function () { setDrawerOpen(false); });

  var termTabs = document.querySelectorAll(".term-tab");
  var termPanes = document.querySelectorAll(".term-pane");
  termTabs.forEach(function (tab) {
    tab.addEventListener("click", function () {
      termTabs.forEach(function (t) { t.setAttribute("aria-selected", String(t === tab)); });
      termPanes.forEach(function (p) { p.hidden = p.dataset.pane !== tab.dataset.tab; });
    });
  });

  function renderEnvTab() {
    var env = document.getElementById("term-env");
    var rows = [
      ["API_BASE", state.apiBase],
      ["GROQ_MODEL", modelSelect.value],
      ["TEMPERATURE", document.getElementById("cfg-temp").value],
      ["TOP_K", document.getElementById("cfg-topk").value],
    ];
    env.innerHTML = rows.map(function (r) {
      return '<div class="row"><span class="k">' + r[0] + '</span><span class="v">' + escapeHtml(r[1]) + "</span></div>";
    }).join("");
  }

  // ---------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------
  refreshNavStatus();
  loadModels();
  loadDocuments();
  renderChat();
  renderTrace();
})();
