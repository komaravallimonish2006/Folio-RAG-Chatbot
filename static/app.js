(() => {
  "use strict";

  const STORAGE_KEYS = {
    chats: "gemini_rag_chats_v1",
    activeChat: "gemini_rag_active_chat_v1",
    theme: "gemini_rag_theme_v1",
  };

  const state = {
    chats: [],
    activeChatId: null,
    documents: [],
    totalChunks: 0,
    settings: {
      mode: "local",
      effective_mode: "local",
      model: "gemini-3.5-flash-lite",
      top_k: 5,
      chunk_size: 650,
      chunk_overlap: 100,
      strict_grounding: true,
      use_gemini_embeddings: false,
      has_api_key: false,
      api_key_source: "none",
      available_models: [
        {
          id: "gemini-3.5-flash-lite",
          label: "Gemini 3.5 Flash Lite",
          badge: "Fast",
          description: "Ultra-fast, reliable streaming answers grounded in your documents.",
        },
        {
          id: "gemini-3-flash-preview",
          label: "Gemini 3 Flash",
          badge: "Balanced",
          description: "Stronger synthesis and reasoning across multiple documents.",
        },
      ],
    },
    streaming: false,
    abortController: null,
    inspectorChunks: [],
    inspectorTitle: "",
    inspectorQuery: "",
    highlightedCitation: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const el = {
    appShell: $("appShell"),
    scrim: $("scrim"),
    sidebar: $("sidebar"),
    sidebarCloseBtn: $("sidebarCloseBtn"),
    sidebarOpenBtn: $("sidebarOpenBtn"),
    newChatBtn: $("newChatBtn"),
    chatSearchInput: $("chatSearchInput"),
    chatList: $("chatList"),
    sidebarKbBtn: $("sidebarKbBtn"),
    sidebarKbSub: $("sidebarKbSub"),
    sidebarSettingsBtn: $("sidebarSettingsBtn"),
    sidebarEngineBadge: $("sidebarEngineBadge"),
    modelPickerBtn: $("modelPickerBtn"),
    activeModelLabel: $("activeModelLabel"),
    modelMenu: $("modelMenu"),
    sourcesDrawerBtn: $("sourcesDrawerBtn"),
    activeDocsBadge: $("activeDocsBadge"),
    themeToggleBtn: $("themeToggleBtn"),
    chatScroll: $("chatScroll"),
    welcomeView: $("welcomeView"),
    promptGrid: $("promptGrid"),
    messagesContainer: $("messagesContainer"),
    composerChips: $("composerChips"),
    composerDocsChip: $("composerDocsChip"),
    composerDocsText: $("composerDocsText"),
    composerModeChip: $("composerModeChip"),
    composerModeDot: $("composerModeDot"),
    composerModeText: $("composerModeText"),
    hiddenFileInput: $("hiddenFileInput"),
    attachFileBtn: $("attachFileBtn"),
    promptInput: $("promptInput"),
    sendBtn: $("sendBtn"),
    dropOverlay: $("dropOverlay"),
    sourcesDrawer: $("sourcesDrawer"),
    closeDrawerBtn: $("closeDrawerBtn"),
    tabDocsBtn: $("tabDocsBtn"),
    tabInspectorBtn: $("tabInspectorBtn"),
    panelDocs: $("panelDocs"),
    panelInspector: $("panelInspector"),
    drawerUploadBtn: $("drawerUploadBtn"),
    docSummaryLabel: $("docSummaryLabel"),
    restoreSamplesBtn: $("restoreSamplesBtn"),
    docList: $("docList"),
    inspectorMeta: $("inspectorMeta"),
    chunkList: $("chunkList"),
    settingsModal: $("settingsModal"),
    closeSettingsBtn: $("closeSettingsBtn"),
    cancelSettingsBtn: $("cancelSettingsBtn"),
    saveSettingsBtn: $("saveSettingsBtn"),
    modeSegment: $("modeSegment"),
    modeHint: $("modeHint"),
    apiKeyInput: $("apiKeyInput"),
    keyStatusPill: $("keyStatusPill"),
    testKeyBtn: $("testKeyBtn"),
    testKeyResult: $("testKeyResult"),
    modelSelect: $("modelSelect"),
    topKRange: $("topKRange"),
    topKVal: $("topKVal"),
    chunkSizeRange: $("chunkSizeRange"),
    chunkSizeVal: $("chunkSizeVal"),
    chunkOverlapRange: $("chunkOverlapRange"),
    chunkOverlapVal: $("chunkOverlapVal"),
    strictGroundingToggle: $("strictGroundingToggle"),
    geminiEmbeddingsToggle: $("geminiEmbeddingsToggle"),
    toastStack: $("toastStack"),
  };

  // Spark avatar SVG markup (references shared gradient defined in index.html)
  const SPARK_SVG = `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <path fill="url(#sparkGrad)" d="M14 2C14.65 8.8 19.2 13.35 26 14C19.2 14.65 14.65 19.2 14 26C13.35 19.2 8.8 14.65 2 14C8.8 13.35 13.35 8.8 14 2Z"/>
    </svg>
  `;

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function uid() {
    return Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  }

  function toast(message, isError = false) {
    const node = document.createElement("div");
    node.className = `toast${isError ? " err" : ""}`;
    node.textContent = message;
    el.toastStack.appendChild(node);
    setTimeout(() => node.remove(), isError ? 4600 : 3000);
  }

  // ── Safe Markdown Renderer with clickable [N] citations ───────────────
  function renderInline(escapedText, msgIndex) {
    let out = escapedText;
    // Inline code
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Italic
    out = out.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    // Clickable citations [1], [2], and combined [1, 2]
    out = out.replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g, (_, list) => {
      return list
        .split(",")
        .map((n) => n.trim())
        .filter(Boolean)
        .map(
          (num) =>
            `<button type="button" class="cite-pill" data-msg-index="${msgIndex}" data-cite="${num}" title="Inspect source [${num}]">${num}</button>`
        )
        .join("");
    });
    return out;
  }

  function renderMarkdown(raw, msgIndex) {
    if (!raw) return "";
    const codeBlocks = [];
    const withPlaceholders = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = escapeHtml(lang || "code");
      const safeCode = escapeHtml(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<div class="code-block-wrap"><div class="code-block-head"><span>${safeLang}</span><button type="button" class="copy-code-btn" data-copy-code="${idx}">Copy</button></div><pre><code>${safeCode}</code></pre></div>`
      );
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    const lines = withPlaceholders.split(/\r?\n/);
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      if (/^\u0000CODEBLOCK_\d+\u0000$/.test(line.trim())) {
        const idx = Number(line.trim().match(/\d+/)[0]);
        html.push(codeBlocks[idx]);
        i++;
        continue;
      }

      if (!line.trim()) {
        i++;
        continue;
      }

      // Headings
      const heading = line.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const lvl = Math.min(4, Math.max(2, heading[1].length));
        html.push(`<h${lvl}>${renderInline(escapeHtml(heading[2]), msgIndex)}</h${lvl}>`);
        i++;
        continue;
      }

      // Markdown table
      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]+\s*$/.test(lines[i + 1])) {
        const parseRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        const ths = headers.map((h) => `<th>${renderInline(escapeHtml(h), msgIndex)}</th>`).join("");
        const trs = rows
          .map((r) => `<tr>${r.map((c) => `<td>${renderInline(escapeHtml(c), msgIndex)}</td>`).join("")}</tr>`)
          .join("");
        html.push(`<div class="table-scroll"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`);
        continue;
      }

      // Blockquote
      if (/^\s*>\s?/.test(line)) {
        const bq = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          bq.push(renderInline(escapeHtml(lines[i].replace(/^\s*>\s?/, "")), msgIndex));
          i++;
        }
        html.push(`<blockquote>${bq.join("<br>")}</blockquote>`);
        continue;
      }

      // Unordered list
      if (/^\s*[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(escapeHtml(lines[i].replace(/^\s*[-*•]\s+/, "")), msgIndex)}</li>`);
          i++;
        }
        html.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(escapeHtml(lines[i].replace(/^\s*\d+\.\s+/, "")), msgIndex)}</li>`);
          i++;
        }
        html.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      // Paragraph
      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*[-*•]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*>\s?/.test(lines[i]) &&
        !/^\u0000CODEBLOCK_\d+\u0000$/.test(lines[i].trim())
      ) {
        para.push(renderInline(escapeHtml(lines[i]), msgIndex));
        i++;
      }
      html.push(`<p>${para.join("<br>")}</p>`);
    }

    return html.join("");
  }

  // ── Theme ─────────────────────────────────────────────────────────────
  function initTheme() {
    const saved = localStorage.getItem(STORAGE_KEYS.theme);
    const preferred =
      saved || (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
    document.documentElement.setAttribute("data-theme", preferred);
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(STORAGE_KEYS.theme, next);
  }

  // ── Local Chat Storage ────────────────────────────────────────────────
  function loadChats() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEYS.chats) || "[]");
      state.chats = Array.isArray(raw) ? raw : [];
    } catch {
      state.chats = [];
    }
    const savedActive = localStorage.getItem(STORAGE_KEYS.activeChat);
    if (savedActive && state.chats.some((c) => c.id === savedActive)) {
      state.activeChatId = savedActive;
    } else {
      state.activeChatId = null;
    }
  }

  function saveChats() {
    localStorage.setItem(STORAGE_KEYS.chats, JSON.stringify(state.chats.slice(0, 40)));
    if (state.activeChatId) {
      localStorage.setItem(STORAGE_KEYS.activeChat, state.activeChatId);
    } else {
      localStorage.removeItem(STORAGE_KEYS.activeChat);
    }
  }

  function getActiveChat() {
    return state.chats.find((c) => c.id === state.activeChatId) || null;
  }

  function createNewChat() {
    if (state.streaming) stopStreaming();
    state.activeChatId = null;
    saveChats();
    renderChatList();
    renderMessages();
    el.promptInput.focus();
    if (window.innerWidth <= 820) setSidebarCollapsed(true);
  }

  function deleteChat(chatId, e) {
    e.stopPropagation();
    state.chats = state.chats.filter((c) => c.id !== chatId);
    if (state.activeChatId === chatId) {
      state.activeChatId = state.chats[0]?.id || null;
    }
    saveChats();
    renderChatList();
    renderMessages();
  }

  function renderChatList() {
    const q = el.chatSearchInput.value.trim().toLowerCase();
    const filtered = state.chats.filter((c) => !q || c.title.toLowerCase().includes(q));
    if (!filtered.length) {
      el.chatList.innerHTML = `<div class="chat-empty-note">${
        state.chats.length ? "No matching chats." : "Your conversations appear here."
      }</div>`;
      return;
    }
    el.chatList.innerHTML = filtered
      .map(
        (c) => `
      <div class="chat-item${c.id === state.activeChatId ? " active" : ""}" role="listitem" data-chat-id="${c.id}" tabindex="0">
        <svg class="chat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        <span class="chat-item-title">${escapeHtml(c.title)}</span>
        <button type="button" class="chat-item-del" data-del-chat="${c.id}" title="Delete chat" aria-label="Delete chat">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>
        </button>
      </div>`
      )
      .join("");
  }

  // ── Rendering Messages ────────────────────────────────────────────────
  function renderMessages() {
    const chat = getActiveChat();
    if (!chat || !chat.messages.length) {
      el.welcomeView.hidden = false;
      el.messagesContainer.hidden = true;
      el.messagesContainer.innerHTML = "";
      return;
    }
    el.welcomeView.hidden = true;
    el.messagesContainer.hidden = false;

    el.messagesContainer.innerHTML = chat.messages
      .map((m, idx) => {
        if (m.role === "user") {
          return `
          <div class="msg-row msg-user">
            <div class="user-bubble">${escapeHtml(m.content)}</div>
          </div>`;
        }

        const isStreamingThis = state.streaming && idx === chat.messages.length - 1;
        const bodyHtml = m.error
          ? `<div class="msg-error-box">${escapeHtml(m.error)}</div>`
          : m.content
          ? `<div class="markdown-body">${renderMarkdown(m.content, idx)}</div>`
          : `<div class="typing-dots" aria-label="Thinking"><span></span><span></span><span></span></div>`;

        const sourcesHtml =
          m.sources && m.sources.length
            ? `<div class="sources-strip">
                <span class="sources-strip-label">Sources:</span>
                ${m.sources
                  .map(
                    (s) => `
                  <button type="button" class="source-chip" data-msg-index="${idx}" data-cite="${s.citation_id}" title="${escapeHtml(s.filename)} — ${escapeHtml(s.section || "")}">
                    <span class="source-chip-num">[${s.citation_id}]</span>
                    <span class="source-chip-name">${escapeHtml(s.filename)}</span>
                    <span class="source-chip-score">${Math.round((s.score || 0) * 100)}%</span>
                  </button>`
                  )
                  .join("")}
              </div>`
            : "";

        const metaText = m.meta
          ? `${m.meta.mode === "gemini" ? m.meta.model : "Local Hybrid RAG"} · ${m.meta.retrieval_ms ?? 0} ms retrieval`
          : "";

        const actionsHtml =
          !isStreamingThis && (m.content || m.error)
            ? `<div class="msg-actions">
                <button type="button" class="msg-action-btn" data-action="copy" data-msg-index="${idx}" title="Copy response" aria-label="Copy response">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
                </button>
                <button type="button" class="msg-action-btn" data-action="regen" data-msg-index="${idx}" title="Regenerate response" aria-label="Regenerate response">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
                </button>
                <button type="button" class="msg-action-btn${m.feedback === "up" ? " active" : ""}" data-action="up" data-msg-index="${idx}" title="Good response" aria-label="Good response">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>
                </button>
                <button type="button" class="msg-action-btn${m.feedback === "down" ? " active" : ""}" data-action="down" data-msg-index="${idx}" title="Needs improvement" aria-label="Needs improvement">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"/></svg>
                </button>
                ${metaText ? `<span class="msg-meta-note">${escapeHtml(metaText)}</span>` : ""}
              </div>`
            : "";

        return `
        <div class="msg-row msg-assistant">
          <div class="msg-assistant-head">
            <div class="assistant-avatar${isStreamingThis ? " streaming" : ""}">${SPARK_SVG}</div>
            <div class="assistant-content">
              ${bodyHtml}
              ${sourcesHtml}
              ${actionsHtml}
            </div>
          </div>
        </div>`;
      })
      .join("");
  }

  function scrollToBottom(force = false) {
    const dist = el.chatScroll.scrollHeight - el.chatScroll.scrollTop - el.chatScroll.clientHeight;
    if (force || dist < 140) {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  }

  // ── API Calls ─────────────────────────────────────────────────────────
  async function fetchSettings() {
    const res = await fetch("/api/settings");
    if (!res.ok) throw new Error("Failed to load settings");
    state.settings = await res.json();
    updateEngineUI();
  }

  async function fetchDocuments() {
    const res = await fetch("/api/documents");
    if (!res.ok) throw new Error("Failed to load documents");
    const data = await res.json();
    state.documents = data.documents || [];
    state.totalChunks = data.total_chunks || 0;
    renderDocuments();
    updateDocCounters();
  }

  function updateEngineUI() {
    const s = state.settings;
    const isGemini = s.effective_mode === "gemini";
    const modelObj = (s.available_models || []).find((m) => m.id === s.model);
    const shortLabel = isGemini ? (modelObj ? modelObj.label : s.model) : "Local Hybrid";

    el.activeModelLabel.textContent = shortLabel;
    el.composerModeText.textContent = isGemini ? shortLabel : "Local Hybrid RAG";
    el.composerModeDot.classList.toggle("gemini", isGemini);
    el.sidebarEngineBadge.textContent = isGemini ? "Gemini API" : "Local RAG";
    el.sidebarEngineBadge.classList.toggle("gemini", isGemini);

    renderModelMenu();
  }

  function renderModelMenu() {
    const s = state.settings;
    const items = [
      {
        mode: "local",
        model: "local",
        title: "Local Hybrid RAG",
        desc: "BM25 + TF-IDF retrieval with extractive citations. No API key needed.",
        tag: "Offline",
        warn: false,
        selected: s.effective_mode === "local",
      },
      ...(s.available_models || []).map((m) => ({
        mode: "gemini",
        model: m.id,
        title: m.label,
        desc: m.description,
        tag: s.has_api_key ? m.badge : "Key needed",
        warn: !s.has_api_key,
        selected: s.effective_mode === "gemini" && s.model === m.id,
      })),
    ];

    el.modelMenu.innerHTML = items
      .map(
        (it) => `
      <button type="button" class="model-menu-item${it.selected ? " selected" : ""}" data-select-mode="${it.mode}" data-select-model="${it.model}">
        <div>
          <div class="model-menu-title">${escapeHtml(it.title)}</div>
          <div class="model-menu-desc">${escapeHtml(it.desc)}</div>
        </div>
        <span class="model-menu-tag${it.warn ? " warn" : ""}">${escapeHtml(it.tag)}</span>
      </button>`
      )
      .join("");
  }

  function updateDocCounters() {
    const active = state.documents.filter((d) => d.enabled).length;
    const total = state.documents.length;
    el.activeDocsBadge.textContent = String(active);
    el.composerDocsText.textContent = `${active} ${active === 1 ? "doc" : "docs"} active`;
    el.sidebarKbSub.textContent = `${active}/${total} docs · ${state.totalChunks} chunks`;
    el.docSummaryLabel.textContent = `${total} ${total === 1 ? "document" : "documents"} · ${state.totalChunks} chunks`;
  }

  function renderDocuments() {
    if (!state.documents.length) {
      el.docList.innerHTML = `<div class="chat-empty-note">No documents indexed yet. Upload a file or restore the sample docs.</div>`;
      return;
    }
    el.docList.innerHTML = state.documents
      .map(
        (d) => `
      <div class="doc-card${d.enabled ? "" : " disabled"}" data-doc-id="${d.doc_id}">
        <div class="doc-card-top">
          <div class="doc-ext-badge">${escapeHtml(d.extension)}</div>
          <div class="doc-info">
            <div class="doc-name" title="${escapeHtml(d.filename)}">${escapeHtml(d.filename)}</div>
            <div class="doc-stats">${d.chunk_count} chunks · ${formatBytes(d.size_bytes)}${d.page_count ? ` · ${d.page_count}p` : ""}${d.is_sample ? " · Sample" : ""}</div>
          </div>
        </div>
        <div class="doc-card-actions">
          <label class="mini-switch">
            <input type="checkbox" data-toggle-doc="${d.doc_id}" ${d.enabled ? "checked" : ""} />
            <span class="switch-ui"></span>
            <span>${d.enabled ? "Active" : "Muted"}</span>
          </label>
          <div class="doc-mini-btns">
            <button type="button" class="mini-btn" data-inspect-doc="${d.doc_id}">Chunks</button>
            <button type="button" class="mini-btn danger" data-delete-doc="${d.doc_id}">Delete</button>
          </div>
        </div>
      </div>`
      )
      .join("");
  }

  // ── Chunk / Source Inspector ──────────────────────────────────────────
  function highlightTerms(text, terms) {
    let safe = escapeHtml(text);
    if (!terms || !terms.length) return safe;
    const cleaned = terms
      .filter((t) => t && t.length >= 2)
      .sort((a, b) => b.length - a.length)
      .slice(0, 12);
    if (!cleaned.length) return safe;
    const pattern = cleaned.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const re = new RegExp(`\\b(${pattern})\\b`, "gi");
    return safe.replace(re, "<mark>$1</mark>");
  }

  function renderInspector() {
    if (!state.inspectorChunks.length) {
      el.inspectorMeta.innerHTML =
        "Ask a question or click <strong>Chunks</strong> on any document to inspect retrieved passages and relevance scores.";
      el.chunkList.innerHTML = "";
      return;
    }

    el.inspectorMeta.innerHTML = `<strong>${escapeHtml(state.inspectorTitle)}</strong>${
      state.inspectorQuery ? `<div class="inspector-query">Query: &ldquo;${escapeHtml(state.inspectorQuery)}&rdquo;</div>` : ""
    }`;

    el.chunkList.innerHTML = state.inspectorChunks
      .map((c) => {
        const isHighlighted = state.highlightedCitation && c.citation_id === state.highlightedCitation;
        const hasScores = typeof c.score === "number";
        const loc = [c.page ? `p. ${c.page}` : "", c.section || ""].filter(Boolean).join(" · ");
        return `
        <div class="chunk-card${isHighlighted ? " highlighted" : ""}" data-chunk-cite="${c.citation_id || ""}">
          <div class="chunk-card-head">
            <span class="chunk-title">${c.citation_id ? `[${c.citation_id}] ` : ""}${escapeHtml(c.filename)}</span>
            ${hasScores ? `<span class="chunk-score-pill">${Math.round(c.score * 100)}% match</span>` : `<span class="chunk-score-pill">Chunk #${c.chunk_index + 1}</span>`}
          </div>
          ${loc ? `<div class="chunk-sub">${escapeHtml(loc)}</div>` : ""}
          ${
            hasScores
              ? `<div class="score-bars">
                  <div>BM25 (${Math.round((c.bm25_score || 0) * 100)}%)<progress class="score-meter" max="100" value="${Math.min(100, Math.round((c.bm25_score || 0) * 100))}"></progress></div>
                  <div>Vector (${Math.round((c.vector_score || 0) * 100)}%)<progress class="score-meter" max="100" value="${Math.min(100, Math.round((c.vector_score || 0) * 100))}"></progress></div>
                </div>`
              : ""
          }
          <div class="chunk-text">${highlightTerms(c.text, c.matched_terms)}</div>
        </div>`;
      })
      .join("");

    if (state.highlightedCitation) {
      const target = el.chunkList.querySelector(`[data-chunk-cite="${state.highlightedCitation}"]`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function openDrawer(tab = "docs") {
    el.sourcesDrawer.hidden = false;
    switchDrawerTab(tab);
  }

  function closeDrawer() {
    el.sourcesDrawer.hidden = true;
  }

  function switchDrawerTab(tab) {
    const isDocs = tab === "docs";
    el.tabDocsBtn.classList.toggle("active", isDocs);
    el.tabDocsBtn.setAttribute("aria-selected", String(isDocs));
    el.tabInspectorBtn.classList.toggle("active", !isDocs);
    el.tabInspectorBtn.setAttribute("aria-selected", String(!isDocs));
    el.panelDocs.hidden = !isDocs;
    el.panelInspector.hidden = isDocs;
  }

  async function inspectDocumentChunks(docId) {
    const res = await fetch(`/api/documents/${docId}/chunks`);
    if (!res.ok) {
      toast("Failed to load document chunks", true);
      return;
    }
    const data = await res.json();
    state.inspectorChunks = data.chunks || [];
    state.inspectorTitle = `${data.filename} (${state.inspectorChunks.length} chunks)`;
    state.inspectorQuery = "";
    state.highlightedCitation = null;
    renderInspector();
    openDrawer("inspector");
  }

  // ── Uploads ───────────────────────────────────────────────────────────
  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));

    toast(`Indexing ${files.length} file${files.length > 1 ? "s" : ""}...`);
    try {
      const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      state.documents = data.documents || [];
      state.totalChunks = data.total_chunks || 0;
      renderDocuments();
      updateDocCounters();
      const addedChunks = (data.uploaded || []).reduce((acc, d) => acc + d.chunk_count, 0);
      toast(`Indexed ${data.uploaded.length} file${data.uploaded.length > 1 ? "s" : ""} (${addedChunks} chunks).`);
      if (data.errors && data.errors.length) {
        toast(`Skipped ${data.errors[0].filename}: ${data.errors[0].error}`, true);
      }
      openDrawer("docs");
    } catch (err) {
      toast(err.message || "Upload failed", true);
    }
  }

  // ── Streaming Chat ────────────────────────────────────────────────────
  function setStreaming(flag) {
    state.streaming = flag;
    el.sendBtn.classList.toggle("is-streaming", flag);
    if (flag) {
      el.sendBtn.disabled = false;
      el.sendBtn.title = "Stop generating";
      el.sendBtn.setAttribute("aria-label", "Stop generating");
    } else {
      el.sendBtn.disabled = !el.promptInput.value.trim();
      el.sendBtn.title = "Send message";
      el.sendBtn.setAttribute("aria-label", "Send message");
    }
  }

  function stopStreaming() {
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
    setStreaming(false);
    renderMessages();
  }

  async function sendMessage(textOverride = null, regenerateIndex = null) {
    if (state.streaming) {
      stopStreaming();
      return;
    }

    const rawText = (textOverride ?? el.promptInput.value).trim();
    if (!rawText) return;

    let chat = getActiveChat();
    if (!chat) {
      chat = {
        id: uid(),
        title: rawText.length > 48 ? rawText.slice(0, 48).trim() + "..." : rawText,
        messages: [],
        createdAt: Date.now(),
      };
      state.chats.unshift(chat);
      state.activeChatId = chat.id;
    }

    let historyForApi = [];
    if (regenerateIndex !== null) {
      // Remove the assistant reply and reuse the preceding user message
      chat.messages = chat.messages.slice(0, regenerateIndex);
      historyForApi = chat.messages.slice(0, -1).map((m) => ({ role: m.role, content: m.content }));
    } else {
      historyForApi = chat.messages.map((m) => ({ role: m.role, content: m.content }));
      chat.messages.push({ role: "user", content: rawText });
      el.promptInput.value = "";
      autoResizeTextarea();
    }

    const assistantMsg = {
      role: "assistant",
      content: "",
      sources: [],
      meta: null,
      error: null,
      feedback: null,
    };
    chat.messages.push(assistantMsg);

    saveChats();
    renderChatList();
    setStreaming(true);
    renderMessages();
    scrollToBottom(true);

    const activeDocIds = state.documents.filter((d) => d.enabled).map((d) => d.doc_id);
    const controller = new AbortController();
    state.abortController = controller;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: rawText,
          history: historyForApi,
          active_doc_ids: activeDocIds,
          mode: state.settings.mode,
          model: state.settings.model,
          top_k: state.settings.top_k,
          strict_grounding: state.settings.strict_grounding,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        throw new Error(`Server error (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const jsonText = line.slice(5).trim();
          if (!jsonText) continue;

          let evt;
          try {
            evt = JSON.parse(jsonText);
          } catch {
            continue;
          }

          if (evt.type === "sources") {
            assistantMsg.sources = evt.sources || [];
            assistantMsg.meta = {
              mode: evt.mode,
              model: evt.model,
              retrieval_ms: evt.retrieval_ms,
            };
            state.inspectorChunks = assistantMsg.sources;
            state.inspectorTitle = `Retrieved sources (${assistantMsg.sources.length})`;
            state.inspectorQuery = rawText;
            state.highlightedCitation = null;
            if (!el.sourcesDrawer.hidden && !el.panelInspector.hidden) {
              renderInspector();
            }
            renderMessages();
            scrollToBottom();
          } else if (evt.type === "token") {
            assistantMsg.content += evt.text || "";
            renderMessages();
            scrollToBottom();
          } else if (evt.type === "done") {
            assistantMsg.meta = {
              mode: evt.mode,
              model: evt.model,
              retrieval_ms: evt.retrieval_ms,
              total_ms: evt.total_ms,
            };
          } else if (evt.type === "error") {
            assistantMsg.error = evt.message || "Generation failed.";
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        assistantMsg.error = err.message || "Connection error while streaming response.";
      }
    } finally {
      state.abortController = null;
      setStreaming(false);
      saveChats();
      renderMessages();
      scrollToBottom();
    }
  }

  // ── Settings Modal ────────────────────────────────────────────────────
  function openSettings() {
    const s = state.settings;
    el.modeSegment.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === s.mode);
    });
    updateModeHint(s.mode);
    const keyEditable = s.allow_key_override !== false;
    el.apiKeyInput.disabled = !keyEditable;
    el.testKeyBtn.disabled = !keyEditable;
    el.apiKeyInput.placeholder = keyEditable
      ? "Paste GEMINI_API_KEY (kept in memory only)"
      : "Managed via server environment variable";
    el.chunkSizeRange.disabled = !keyEditable;
    el.chunkOverlapRange.disabled = !keyEditable;
    el.apiKeyInput.value = "";
    el.testKeyResult.hidden = true;
    el.keyStatusPill.textContent = s.has_api_key
      ? s.api_key_source === "env"
        ? "Loaded from .env"
        : "Set for session"
      : "Not set";
    el.keyStatusPill.classList.toggle("ok", s.has_api_key);
    el.modelSelect.value = s.model;
    el.topKRange.value = String(s.top_k);
    el.topKVal.textContent = String(s.top_k);
    el.chunkSizeRange.value = String(s.chunk_size);
    el.chunkSizeVal.textContent = String(s.chunk_size);
    el.chunkOverlapRange.value = String(s.chunk_overlap);
    el.chunkOverlapVal.textContent = String(s.chunk_overlap);
    el.strictGroundingToggle.checked = Boolean(s.strict_grounding);
    el.geminiEmbeddingsToggle.checked = Boolean(s.use_gemini_embeddings);
    el.settingsModal.hidden = false;
  }

  function closeSettings() {
    el.settingsModal.hidden = true;
  }

  function updateModeHint(mode) {
    el.modeHint.textContent =
      mode === "gemini"
        ? "Streams grounded conversational answers using the official google-genai SDK."
        : "Runs 100% locally using BM25 + TF-IDF cosine retrieval with extractive citations.";
  }

  async function saveSettings() {
    const activeModeBtn = el.modeSegment.querySelector(".seg-btn.active");
    const payload = {
      mode: activeModeBtn ? activeModeBtn.dataset.mode : "local",
      model: el.modelSelect.value,
      top_k: Number(el.topKRange.value),
      chunk_size: Number(el.chunkSizeRange.value),
      chunk_overlap: Number(el.chunkOverlapRange.value),
      strict_grounding: el.strictGroundingToggle.checked,
      use_gemini_embeddings: el.geminiEmbeddingsToggle.checked,
    };
    const keyVal = el.apiKeyInput.value.trim();
    if (keyVal) payload.api_key = keyVal;

    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("Failed to save settings");
      const data = await res.json();
      state.settings = data.settings;
      updateEngineUI();
      if (data.reindexed) {
        await fetchDocuments();
        toast("Settings saved & documents re-chunked.");
      } else {
        toast("Settings saved.");
      }
      if (payload.mode === "gemini" && !state.settings.has_api_key) {
        toast("No Gemini API key set — staying on Local Hybrid RAG until you add one.", true);
      }
      closeSettings();
    } catch (err) {
      toast(err.message || "Could not save settings", true);
    }
  }

  async function testKey() {
    const keyVal = el.apiKeyInput.value.trim();
    el.testKeyResult.hidden = false;
    el.testKeyResult.className = "test-result";
    el.testKeyResult.textContent = "Testing connection...";
    try {
      const res = await fetch("/api/settings/test-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: keyVal || null, model: el.modelSelect.value }),
      });
      const data = await res.json();
      el.testKeyResult.className = `test-result ${data.ok ? "ok" : "err"}`;
      el.testKeyResult.textContent = data.message || (data.ok ? "Connected." : "Connection failed.");
    } catch (err) {
      el.testKeyResult.className = "test-result err";
      el.testKeyResult.textContent = err.message || "Test failed.";
    }
  }

  // ── UI Helpers & Event Wiring ─────────────────────────────────────────
  function setSidebarCollapsed(collapsed) {
    el.appShell.classList.toggle("sidebar-collapsed", collapsed);
  }

  function autoResizeTextarea() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = Math.min(168, el.promptInput.scrollHeight) + "px";
    if (!state.streaming) {
      el.sendBtn.disabled = !el.promptInput.value.trim();
    }
  }

  function bindEvents() {
    // Sidebar
    el.sidebarCloseBtn.addEventListener("click", () => setSidebarCollapsed(true));
    el.sidebarOpenBtn.addEventListener("click", () => setSidebarCollapsed(false));
    el.scrim.addEventListener("click", () => setSidebarCollapsed(true));
    el.newChatBtn.addEventListener("click", createNewChat);
    el.chatSearchInput.addEventListener("input", renderChatList);
    el.sidebarKbBtn.addEventListener("click", () => {
      openDrawer("docs");
      if (window.innerWidth <= 820) setSidebarCollapsed(true);
    });
    el.sidebarSettingsBtn.addEventListener("click", openSettings);

    el.chatList.addEventListener("click", (e) => {
      const delBtn = e.target.closest("[data-del-chat]");
      if (delBtn) return deleteChat(delBtn.dataset.delChat, e);
      const item = e.target.closest("[data-chat-id]");
      if (!item) return;
      state.activeChatId = item.dataset.chatId;
      saveChats();
      renderChatList();
      renderMessages();
      scrollToBottom(true);
      if (window.innerWidth <= 820) setSidebarCollapsed(true);
    });

    // Top bar
    el.themeToggleBtn.addEventListener("click", toggleTheme);
    el.sourcesDrawerBtn.addEventListener("click", () => {
      if (el.sourcesDrawer.hidden) openDrawer("docs");
      else closeDrawer();
    });
    el.modelPickerBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = el.modelMenu.hidden;
      el.modelMenu.hidden = !willOpen;
      el.modelPickerBtn.setAttribute("aria-expanded", String(willOpen));
    });
    el.modelMenu.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-select-mode]");
      if (!btn) return;
      el.modelMenu.hidden = true;
      el.modelPickerBtn.setAttribute("aria-expanded", "false");
      const mode = btn.dataset.selectMode;
      const model = btn.dataset.selectModel;
      if (mode === "gemini" && !state.settings.has_api_key) {
        openSettings();
        el.modeSegment.querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.mode === "gemini");
        });
        updateModeHint("gemini");
        el.apiKeyInput.focus();
        return;
      }
      const payload = { mode };
      if (mode === "gemini") payload.model = model;
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = await res.json();
        state.settings = data.settings;
        updateEngineUI();
        toast(`Switched to ${mode === "gemini" ? model : "Local Hybrid RAG"}.`);
      }
    });

    // Close dropdown on outside click
    document.addEventListener("click", (e) => {
      if (!el.modelMenu.hidden && !e.target.closest(".model-dropdown-wrap")) {
        el.modelMenu.hidden = true;
        el.modelPickerBtn.setAttribute("aria-expanded", "false");
      }
    });

    // Prompt cards
    el.promptGrid.addEventListener("click", (e) => {
      const card = e.target.closest(".prompt-card");
      if (!card) return;
      sendMessage(card.dataset.prompt);
    });

    // Composer
    el.promptInput.addEventListener("input", autoResizeTextarea);
    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    el.sendBtn.addEventListener("click", () => sendMessage());
    el.composerDocsChip.addEventListener("click", () => openDrawer("docs"));
    el.composerModeChip.addEventListener("click", openSettings);
    el.attachFileBtn.addEventListener("click", () => el.hiddenFileInput.click());
    el.drawerUploadBtn.addEventListener("click", () => el.hiddenFileInput.click());
    el.hiddenFileInput.addEventListener("change", (e) => {
      uploadFiles(e.target.files);
      e.target.value = "";
    });

    // Message thread actions (citations, copy, regen, feedback, copy code)
    el.messagesContainer.addEventListener("click", async (e) => {
      const citeBtn = e.target.closest("[data-cite]");
      if (citeBtn) {
        const chat = getActiveChat();
        const msgIdx = Number(citeBtn.dataset.msgIndex);
        const citeNum = Number(citeBtn.dataset.cite);
        const msg = chat?.messages[msgIdx];
        if (msg && msg.sources && msg.sources.length) {
          state.inspectorChunks = msg.sources;
          state.inspectorTitle = `Retrieved sources (${msg.sources.length})`;
          const prevUser = chat.messages[msgIdx - 1];
          state.inspectorQuery = prevUser ? prevUser.content : "";
          state.highlightedCitation = citeNum;
          renderInspector();
          openDrawer("inspector");
        }
        return;
      }

      const copyCodeBtn = e.target.closest("[data-copy-code]");
      if (copyCodeBtn) {
        const codeEl = copyCodeBtn.closest(".code-block-wrap")?.querySelector("code");
        if (codeEl) {
          await navigator.clipboard.writeText(codeEl.textContent || "");
          copyCodeBtn.textContent = "Copied";
          setTimeout(() => (copyCodeBtn.textContent = "Copy"), 1500);
        }
        return;
      }

      const actionBtn = e.target.closest("[data-action]");
      if (!actionBtn) return;
      const chat = getActiveChat();
      const idx = Number(actionBtn.dataset.msgIndex);
      const msg = chat?.messages[idx];
      if (!msg) return;

      const act = actionBtn.dataset.action;
      if (act === "copy") {
        await navigator.clipboard.writeText(msg.content || "");
        toast("Copied to clipboard.");
      } else if (act === "regen") {
        const prevUser = chat.messages[idx - 1];
        if (prevUser && prevUser.role === "user") {
          sendMessage(prevUser.content, idx);
        }
      } else if (act === "up" || act === "down") {
        msg.feedback = msg.feedback === act ? null : act;
        saveChats();
        renderMessages();
      }
    });

    // Sources Drawer
    el.closeDrawerBtn.addEventListener("click", closeDrawer);
    el.tabDocsBtn.addEventListener("click", () => switchDrawerTab("docs"));
    el.tabInspectorBtn.addEventListener("click", () => switchDrawerTab("inspector"));
    el.restoreSamplesBtn.addEventListener("click", async () => {
      const res = await fetch("/api/documents/reset-samples", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        state.documents = data.documents || [];
        state.totalChunks = data.total_chunks || 0;
        renderDocuments();
        updateDocCounters();
        toast(data.added?.length ? `Restored ${data.added.length} sample docs.` : "All sample docs are already loaded.");
      }
    });

    el.docList.addEventListener("change", async (e) => {
      const toggle = e.target.closest("[data-toggle-doc]");
      if (!toggle) return;
      const docId = toggle.dataset.toggleDoc;
      const enabled = toggle.checked;
      const res = await fetch(`/api/documents/${docId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      });
      if (res.ok) {
        const doc = state.documents.find((d) => d.doc_id === docId);
        if (doc) doc.enabled = enabled;
        renderDocuments();
        updateDocCounters();
      }
    });

    el.docList.addEventListener("click", async (e) => {
      const inspectBtn = e.target.closest("[data-inspect-doc]");
      if (inspectBtn) return inspectDocumentChunks(inspectBtn.dataset.inspectDoc);

      const delBtn = e.target.closest("[data-delete-doc]");
      if (delBtn) {
        const docId = delBtn.dataset.deleteDoc;
        const res = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
        if (res.ok) {
          const data = await res.json();
          state.documents = state.documents.filter((d) => d.doc_id !== docId);
          state.totalChunks = data.total_chunks || 0;
          renderDocuments();
          updateDocCounters();
          toast("Document deleted.");
        }
      }
    });

    // Settings Modal
    el.closeSettingsBtn.addEventListener("click", closeSettings);
    el.cancelSettingsBtn.addEventListener("click", closeSettings);
    el.saveSettingsBtn.addEventListener("click", saveSettings);
    el.testKeyBtn.addEventListener("click", testKey);
    el.settingsModal.addEventListener("click", (e) => {
      if (e.target === el.settingsModal) closeSettings();
    });
    el.modeSegment.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      el.modeSegment.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateModeHint(btn.dataset.mode);
    });
    el.topKRange.addEventListener("input", () => (el.topKVal.textContent = el.topKRange.value));
    el.chunkSizeRange.addEventListener("input", () => (el.chunkSizeVal.textContent = el.chunkSizeRange.value));
    el.chunkOverlapRange.addEventListener("input", () => (el.chunkOverlapVal.textContent = el.chunkOverlapRange.value));

    // Global drag & drop upload
    let dragCounter = 0;
    window.addEventListener("dragenter", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        dragCounter++;
        el.dropOverlay.hidden = false;
      }
    });
    window.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
    });
    window.addEventListener("dragleave", () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) el.dropOverlay.hidden = true;
    });
    window.addEventListener("drop", (e) => {
      if (e.dataTransfer?.files?.length) {
        e.preventDefault();
        dragCounter = 0;
        el.dropOverlay.hidden = true;
        uploadFiles(e.dataTransfer.files);
      }
    });

    // Escape closes modals/drawers
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!el.settingsModal.hidden) closeSettings();
        else if (!el.modelMenu.hidden) el.modelMenu.hidden = true;
        else if (!el.sourcesDrawer.hidden) closeDrawer();
      }
    });
  }

  async function init() {
    initTheme();
    if (window.innerWidth <= 820) setSidebarCollapsed(true);
    loadChats();
    renderChatList();
    renderMessages();
    bindEvents();
    try {
      await Promise.all([fetchSettings(), fetchDocuments()]);
    } catch (err) {
      toast("Could not reach backend server.", true);
    }
  }

  init();
})();
