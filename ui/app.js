(() => {
  "use strict";

  const SUBCATEGORY_MAP = {
    "School": ["All", "Instant Download", "Small", "Math", "Coding"],
    "Undergraduate": ["All", "Bachelor", "Coding", "General", "Reasoning"],
    "Post Graduate": ["All", "Master", "Research", "Medicine", "Law", "Finance"],
    "Work": ["All", "Coding", "Writing", "Analysis", "Business"],
    "Enterprise": ["All", "MoE", "Reasoning", "Long Context", "Coding"],
    "Industry": ["All", "20B+", "30B+", "50B+", "Flagship", "MoE"],
  };

  const state = {
    catalog: [],
    liveResults: [],
    installed: [],
    history: [],
    downloads: {},
    onlineProviders: [],
    activeSidebarTab: "history",
    activeTier: "ALL",
    activeSubcat: "All",
    activeProvider: "local",
    attachments: [],
    lastPreflightFile: "",
    lastPreflightPlan: null,
    lastAlertTarget: null,
    ws: null,
    sessionStart: Date.now(),
    recognition: null,
    recording: false,
    serverRunning: false,
    apiProxyRunning: false,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 3200) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), ms);
  }

  function hasApi() {
    return Boolean(window.pywebview && window.pywebview.api);
  }

  async function api(method, ...args) {
    if (!hasApi()) throw new Error("Desktop bridge not active (preview mode).");
    return window.pywebview.api[method](...args);
  }

  function setText(id, val) {
    const el = $(id);
    if (el && el.textContent !== val) el.textContent = val;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function openModal(id) {
    const el = $(id);
    if (el) el.classList.add("open");
  }

  function closeModal(id) {
    const el = $(id);
    if (el) el.classList.remove("open");
  }

  // ------------------------------------------------------------------
  // Slide Bar (Left Collapsible Gemini-style Rail / Drawer)
  // ------------------------------------------------------------------
  function toggleSidebar(forceOpen) {
    const sb = $("geminiSidebar");
    if (!sb) return;
    if (typeof forceOpen === "boolean") {
      sb.classList.toggle("expanded", forceOpen);
    } else {
      sb.classList.toggle("expanded");
    }
    if (sb.classList.contains("expanded")) renderSidebarList();
  }

  function showSidebarTab(tab) {
    state.activeSidebarTab = tab;
    $("navLibrary").classList.toggle("active", tab === "library");
    $("navHistory").classList.toggle("active", tab === "history");
    $("navNewChat").classList.remove("active");
    if (!$("geminiSidebar").classList.contains("expanded")) {
      toggleSidebar(true);
    } else {
      renderSidebarList();
    }
  }

  function computeTotalDownloadStats() {
    const tasks = Object.values(state.downloads || {});
    let active = 0;
    let paused = 0;
    let dlBytes = 0;
    let totalBytes = 0;
    tasks.forEach((t) => {
      if (t.status === "downloading" || t.status === "queued") active += 1;
      if (t.status === "paused") paused += 1;
      dlBytes += Number(t.downloaded_bytes || 0);
      totalBytes += Number(t.total_bytes || 0);
    });
    const pct = totalBytes > 0 ? Math.min(100, Math.round((dlBytes / totalBytes) * 100)) : 0;
    return { count: tasks.length, active, paused, dlBytes, totalBytes, pct };
  }

  function renderSidebarList() {
    const list = $("sbDynamicList");
    const totalWrap = $("sbLibraryTotalWrap");
    if (!list) return;
    const q = ($("sbSearchInput")?.value || "").trim().toLowerCase();

    if (state.activeSidebarTab === "library") {
      setText("sbSectionLabel", "Library");
      setText("sbListHeaderTitle", `Offline Models (${state.installed.length})`);
      const stats = computeTotalDownloadStats();
      if (totalWrap) {
        if (stats.active || stats.paused) {
          const pillCls = stats.active ? "downloading" : "paused";
          const label = stats.active ? `${stats.active} Downloading` : `${stats.paused} Paused`;
          totalWrap.innerHTML = `
            <div class="lib-total-card">
              <div class="lib-total-header"><span>Download Queue</span><span class="lib-status-pill ${pillCls}">${label}</span></div>
              <div class="lib-total-bar-wrap"><div class="lib-total-bar-fill" style="width:${stats.pct}%"></div></div>
              <div class="lib-total-meta"><span>${stats.pct}% total</span><span>${(stats.dlBytes / 1e9).toFixed(2)} / ${(stats.totalBytes / 1e9).toFixed(2)} GB</span></div>
            </div>`;
        } else {
          totalWrap.innerHTML = "";
        }
      }
      const items = state.installed.filter((m) => !q || (m.title || m.name).toLowerCase().includes(q));
      if (!items.length) {
        list.innerHTML = `<div class="sb-list-empty">No downloaded GGUF models yet. Click <b>All Models</b> to browse Hugging Face.</div>`;
        return;
      }
      list.innerHTML = "";
      items.forEach((m) => {
        const el = document.createElement("div");
        el.className = "sb-list-item" + (m.active ? " active" : "");
        el.innerHTML = `<div class="sb-list-row">
          <span style="overflow:hidden;text-overflow:ellipsis;">${escapeHtml(m.title || m.name)}</span>
          ${m.active ? '<span class="sb-mini-badge">Live</span>' : m.exceeds_pro_recommended ? '<span class="sb-mini-badge warn">&gt;50B</span>' : ""}
        </div>`;
        el.title = `${m.quant || ""} • ${m.size_gb} GB — click to load`;
        el.onclick = () => {
          $("modelSelect").value = m.name;
          $("providerSelect").value = "local";
          syncProviderUI();
          runLoadModel(m.name);
        };
        list.appendChild(el);
      });
    } else {
      setText("sbSectionLabel", "History");
      setText("sbListHeaderTitle", `All Chats (${state.history.length})`);
      if (totalWrap) totalWrap.innerHTML = "";
      const items = state.history.filter(
        (h) => !q || (h.title || "").toLowerCase().includes(q) || (h.user || "").toLowerCase().includes(q)
      );
      if (!items.length) {
        list.innerHTML = `<div class="sb-list-empty">No saved chats yet. Start chatting offline or add an online API key!</div>`;
        return;
      }
      list.innerHTML = "";
      items.slice(0, 40).forEach((h) => {
        const isOnline = String(h.model_name || "").includes(":");
        const el = document.createElement("div");
        el.className = "sb-list-item";
        el.innerHTML = `<div class="sb-list-row">
          <span style="overflow:hidden;text-overflow:ellipsis;">${escapeHtml(h.title || "Chat")}</span>
          <span class="sb-mini-badge ${isOnline ? "online" : ""}">${isOnline ? "API" : "Local"}</span>
        </div>`;
        el.onclick = () => {
          $("chatContainer").innerHTML = "";
          appendMessage("user", h.user);
          appendMessage("assistant", h.assistant, h.model_name || "Local");
        };
        list.appendChild(el);
      });
    }
  }

  // ------------------------------------------------------------------
  // Telemetry (1 Hz WebSocket)
  // ------------------------------------------------------------------
  function applyTelemetry(t) {
    if (!t) return;
    setText("teleRAM", `${(t.used_ram ?? 0).toFixed(1)}/${(t.total_ram ?? 0).toFixed(1)} GB`);
    setText("teleSafe", `${(t.safe_budget_gb ?? 0).toFixed(1)} GB`);
    setText("teleCPU", t.cpu_percent_str || "--%");
    setText("teleCPUFreq", t.cpu_freq_str && t.cpu_freq_str !== "N/A" ? `(${t.cpu_freq_str})` : "");
    setText("teleGPU", t.gpu_util_str || t.gpu_name || "--");
    setText("teleNet", `↓ ${t.download_str || "0 KB/s"}`);
    if (t.server) {
      state.serverRunning = Boolean(t.server.running);
      state.apiProxyRunning = Boolean(t.server.api_proxy_running);
      setText("apiServerLabel", state.apiProxyRunning ? `On (:${t.server.api_proxy_port})` : "Off");
      syncProviderUI();
    }
  }

  function connectTelemetryWS(wsUrl) {
    if (!wsUrl) return;
    try {
      const ws = new WebSocket(wsUrl);
      state.ws = ws;
      ws.onopen = () => $("wsDot")?.classList.add("live");
      ws.onmessage = (evt) => {
        try {
          applyTelemetry(JSON.parse(evt.data));
        } catch (_) {}
      };
      ws.onclose = () => {
        $("wsDot")?.classList.remove("live");
        setTimeout(() => connectTelemetryWS(wsUrl), 2500);
      };
      ws.onerror = () => ws.close();
    } catch (_) {
      $("wsDot")?.classList.remove("live");
    }
  }

  // ------------------------------------------------------------------
  // Dual-Mode Offline / Online (BYOK) Routing & UI
  // ------------------------------------------------------------------
  function getProviderMeta(pid) {
    return state.onlineProviders.find((p) => p.id === pid) || null;
  }

  function syncProviderUI() {
    const pid = $("providerSelect")?.value || "local";
    state.activeProvider = pid;
    const isLocal = pid === "local";
    $("localModelPill").style.display = isLocal ? "flex" : "none";
    $("btnDockLoad").style.display = isLocal ? "inline-block" : "none";
    $("btnDockPreflight").style.display = isLocal ? "inline-block" : "none";
    $("btnDockStop").style.display = isLocal && state.serverRunning ? "inline-block" : "none";
    $("btnDockConfigKey").style.display = isLocal ? "none" : "inline-block";

    const pill = $("modeStatusPill");
    if (isLocal) {
      pill.classList.remove("online");
      setText("modeStatusText", state.serverRunning ? "Offline · Model Live" : "Offline · Local");
    } else {
      pill.classList.add("online");
      const meta = getProviderMeta(pid);
      const label = meta ? meta.label.replace(/ \(.*\)/, "") : pid;
      setText("modeStatusText", meta && meta.configured ? `Online · ${label}` : `Online · ${label} (Key needed)`);
    }
  }

  function renderOnlineProviders() {
    const wrap = $("onlineProvidersList");
    if (!wrap) return;
    if (!state.onlineProviders.length) {
      wrap.innerHTML = `<div class="policy-box"><p>Desktop bridge inactive — open in Elzaine AI app to manage local BYOK API keys.</p></div>`;
      return;
    }
    wrap.innerHTML = "";
    state.onlineProviders.forEach((p) => {
      const card = document.createElement("div");
      card.className = "provider-card";
      card.innerHTML = `
        <div class="provider-card-head">
          <div>
            <strong>${escapeHtml(p.label)}</strong>
            <span style="font-size:11px;color:#9aa0a6;margin-left:6px;">env: <code>${escapeHtml(p.env_var)}</code></span>
          </div>
          <span class="cat-badge ${p.configured ? "badge-ready" : "badge-paused"}">${p.configured ? escapeHtml(p.key_masked || "Configured") : "Not set"}</span>
        </div>
        <div class="provider-grid">
          <input type="password" class="settings-input" data-field="key" placeholder="${p.configured ? "Saved locally — paste new key to replace" : escapeHtml(p.placeholder)}">
          <input type="text" class="settings-input" data-field="model" value="${escapeHtml(p.model || p.default_model)}" placeholder="Model ID">
        </div>
        ${p.id === "custom" ? `<input type="text" class="settings-input" data-field="base_url" value="${escapeHtml(p.base_url || "")}" placeholder="Base URL e.g. https://your-endpoint/v1">` : ""}
        <div class="provider-actions">
          <button class="upload-wallpaper-btn" data-act="save" style="flex:0 0 auto;">Save</button>
          <button class="reset-wallpaper-btn" data-act="test">Test Connection</button>
          <button class="reset-wallpaper-btn" data-act="use">Use Now</button>
          ${p.configured ? `<button class="mini-remove-btn" data-act="delete">Remove Key</button>` : ""}
        </div>`;

      card.querySelector('[data-act="save"]').onclick = async () => {
        const keyVal = card.querySelector('[data-field="key"]').value.trim();
        const modelVal = card.querySelector('[data-field="model"]').value.trim();
        const baseEl = card.querySelector('[data-field="base_url"]');
        const baseVal = baseEl ? baseEl.value.trim() : null;
        const res = await api("save_online_provider", p.id, keyVal, modelVal, baseVal);
        if (res.providers) state.onlineProviders = res.providers;
        renderOnlineProviders();
        syncProviderUI();
        showToast(res.message || "Saved.");
      };
      card.querySelector('[data-act="test"]').onclick = async () => {
        showToast(`Testing ${p.label}...`);
        const res = await api("test_online_provider", p.id);
        showToast(res.success ? `✓ ${p.label} connected: ${res.text}` : `✕ ${res.text}`, 5000);
      };
      card.querySelector('[data-act="use"]').onclick = async () => {
        $("providerSelect").value = p.id;
        await api("save_ui_settings", { active_ai_provider: p.id });
        syncProviderUI();
        closeModal("settingsModal");
        showToast(`Switched to Online AI: ${p.label}`);
      };
      const delBtn = card.querySelector('[data-act="delete"]');
      if (delBtn) {
        delBtn.onclick = async () => {
          const res = await api("delete_online_provider", p.id);
          if (res.providers) state.onlineProviders = res.providers;
          renderOnlineProviders();
          syncProviderUI();
          showToast(res.message);
        };
      }
      wrap.appendChild(card);
    });
  }

  // ------------------------------------------------------------------
  // Chat Messages & Attachments
  // ------------------------------------------------------------------
  function appendMessage(role, text, badge = "") {
    $("heroSection").style.display = "none";
    const c = $("chatContainer");
    c.style.display = "flex";
    const div = document.createElement("div");
    div.className = `message ${role}`;
    if (role === "assistant") {
      const meta = document.createElement("div");
      meta.className = "message-meta";
      meta.innerHTML = `<span>${escapeHtml(badge || "Elzaine AI")}</span>`;
      const copyBtn = document.createElement("button");
      copyBtn.className = "msg-copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.onclick = () => {
        navigator.clipboard?.writeText(text).catch(() => {});
        showToast("Copied response.");
      };
      meta.appendChild(copyBtn);
      div.appendChild(meta);
      const body = document.createElement("div");
      body.textContent = text;
      div.appendChild(body);
    } else {
      div.textContent = text;
    }
    c.appendChild(div);
    $("mainCanvas").scrollTop = $("mainCanvas").scrollHeight;
  }

  function renderAttachments() {
    const row = $("attachChipRow");
    if (!row) return;
    row.classList.toggle("has-items", state.attachments.length > 0);
    row.innerHTML = "";
    state.attachments.forEach((a, idx) => {
      const chip = document.createElement("span");
      chip.className = "attach-chip";
      chip.innerHTML = `<span>📎 ${escapeHtml(a.name)}</span><button title="Remove">×</button>`;
      chip.querySelector("button").onclick = () => {
        state.attachments.splice(idx, 1);
        renderAttachments();
      };
      row.appendChild(chip);
    });
  }

  async function sendMessage() {
    const input = $("userInput");
    const raw = input.value.trim();
    if (!raw && !state.attachments.length) return;
    input.value = "";
    const provider = $("providerSelect").value || "local";
    const profession = $("professionSelect").value || "general";

    let fullPrompt = raw;
    let displayMsg = raw || "(Attached file)";
    if (state.attachments.length) {
      const blocks = state.attachments.map((a) => `\n\n--- Attached File: ${a.name} ---\n${a.content}`);
      fullPrompt = `${raw}${blocks.join("")}`;
      displayMsg = `${raw}\n[Attached: ${state.attachments.map((a) => a.name).join(", ")}]`.trim();
      state.attachments = [];
      renderAttachments();
    }

    appendMessage("user", displayMsg);
    const sendBtn = $("btnSend");
    sendBtn.disabled = true;
    sendBtn.textContent = "…";
    try {
      const res = await api("generate", fullPrompt, profession, 0.7, 1024, provider);
      if (res.success) {
        const label = res.mode === "online"
          ? `${res.provider_label || res.provider} · ${res.model || ""}`
          : `Local Offline · ${res.model || "llama-server"}`;
        appendMessage("assistant", res.text, label);
        state.history = await api("get_chat_history");
        renderSidebarList();
      } else {
        appendMessage("system", res.text || "Could not generate response.");
        if (res.missing_api_key) {
          openSettingsModal("api-keys");
        }
      }
    } catch (err) {
      appendMessage("system", String(err));
    } finally {
      sendBtn.disabled = false;
      sendBtn.textContent = "↑";
    }
  }

  // ------------------------------------------------------------------
  // Models & Hugging Face 6-Tier Explorer Drawer
  // ------------------------------------------------------------------
  function renderInstalled(models) {
    state.installed = models || [];
    const sel = $("modelSelect");
    const prev = sel.value;
    sel.innerHTML = `<option value="">Select downloaded GGUF...</option>`;
    state.installed.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = `${m.title || m.name} (${m.size_gb} GB)`;
      sel.appendChild(opt);
    });
    if (prev && state.installed.some((m) => m.name === prev)) sel.value = prev;
    else if (state.installed.some((m) => m.active)) sel.value = state.installed.find((m) => m.active).name;

    const settingsList = $("settingsModelsList");
    if (settingsList) {
      if (!state.installed.length) {
        settingsList.innerHTML = `<div class="sb-list-empty">No GGUF models installed yet. Click <b>All Models</b> to download.</div>`;
      } else {
        settingsList.innerHTML = "";
        state.installed.forEach((m) => {
          const row = document.createElement("div");
          row.className = "mini-list-row";
          row.innerHTML = `
            <div style="min-width:0;">
              <strong>${escapeHtml(m.title || m.name)}</strong>
              <div style="font-size:11px;color:#9aa0a6;">${escapeHtml(m.quant || "")} • ${m.size_gb} GB${m.param_b ? ` • ${Number(m.param_b).toFixed(1)}B` : ""}${m.is_moe ? " • MoE" : ""} ${m.active ? "• Live" : ""}</div>
            </div>
            <div style="display:flex;gap:6px;flex-shrink:0;">
              <button class="reset-wallpaper-btn" data-act="load" style="padding:4px 9px;font-size:11px;">Load</button>
              <button class="reset-wallpaper-btn" data-act="preflight" style="padding:4px 9px;font-size:11px;">Check</button>
              <button class="mini-remove-btn" data-act="remove">Remove</button>
            </div>`;
          row.querySelector('[data-act="load"]').onclick = () => {
            closeModal("settingsModal");
            runLoadModel(m.name);
          };
          row.querySelector('[data-act="preflight"]').onclick = async () => {
            const pf = await api("preflight_check_model", m.name, parseInt($("setCtx").value, 10), $("setKvType").value);
            renderPreflightModal(m.name, pf);
          };
          row.querySelector('[data-act="remove"]').onclick = async () => {
            const r = await api("remove_installed_model", m.name);
            showToast(r.message || "Removed.");
            renderInstalled(await api("list_models"));
            state.catalog = await api("list_catalog_models");
            renderCatalog();
          };
          settingsList.appendChild(row);
        });
      }
    }
    if (state.activeSidebarTab === "library") renderSidebarList();
  }

  function renderSubcatBar() {
    const bar = $("hfSubcatBar");
    if (!bar) return;
    const subcats = SUBCATEGORY_MAP[state.activeTier];
    if (!subcats) {
      bar.style.display = "none";
      return;
    }
    bar.style.display = "flex";
    bar.innerHTML = "";
    subcats.forEach((sc) => {
      const chip = document.createElement("button");
      chip.className = "hf-subcat-chip" + (state.activeSubcat === sc ? " active" : "");
      chip.textContent = sc;
      chip.onclick = () => {
        state.activeSubcat = sc;
        renderSubcatBar();
        renderCatalog();
      };
      bar.appendChild(chip);
    });
  }

  function renderCatalog() {
    const list = $("allModelsCatalogList");
    if (!list) return;
    const q = ($("hfSearchInput")?.value || "").trim().toLowerCase();
    let items = state.activeTier === "LIVE_HUB"
      ? state.liveResults
      : state.activeTier === "ALL"
        ? state.catalog
        : state.catalog.filter((c) => (c.category || "") === state.activeTier);

    if (state.activeTier !== "LIVE_HUB" && state.activeSubcat && state.activeSubcat !== "All") {
      const sc = state.activeSubcat.toLowerCase();
      items = items.filter((c) => {
        const hay = `${c.subcategory || ""} ${c.tier || ""} ${c.title || ""} ${c.is_moe ? "moe" : ""} ${c.param_b >= 20 ? "20b+" : ""} ${c.param_b >= 30 ? "30b+" : ""} ${c.param_b >= 50 ? "50b+" : ""}`.toLowerCase();
        return hay.includes(sc) || (sc === "instant download" && (c.size_gb || 0) <= 2.5) || (sc === "small" && (c.size_gb || 0) <= 3.5);
      });
    }
    if (q && state.activeTier !== "LIVE_HUB") {
      items = items.filter((c) => `${c.title} ${c.name} ${c.repo_id} ${c.tier || ""} ${c.subcategory || ""}`.toLowerCase().includes(q));
    }

    if (!items.length) {
      list.innerHTML = `<div class="sb-list-empty" style="text-align:center;padding:24px;">No models match this filter. Try <b>Search HF</b> for any GGUF repo on Hugging Face.</div>`;
      return;
    }

    list.innerHTML = "";
    items.forEach((m) => {
      const dl = state.downloads[m.name];
      const badgeCls =
        m.alert_level === "unsupported" ? "badge-err"
        : m.alert_level === "disk_streaming" ? "badge-moe"
        : m.compatibility === "Compatible" ? "badge-ready"
        : m.compatibility === "Tight Fit" ? "badge-paused"
        : "badge-compat";
      const dlLabel =
        m.alert_level === "unsupported" ? "⚠ Low Disk"
        : m.alert_level === "disk_streaming" ? "Download (SSD Stream)"
        : "Download";

      const card = document.createElement("div");
      card.className = "catalog-card";
      if (m.alert_level === "unsupported") card.style.borderColor = "rgba(248, 113, 113, 0.45)";
      card.innerHTML = `
        <div class="cat-top">
          <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(m.title)}</strong>
          <span class="cat-badge ${badgeCls}">${escapeHtml(m.compatibility || "Est.")}</span>
        </div>
        <div class="cat-repo">${escapeHtml(m.repo_id || "")}</div>
        <div class="cat-meta">${escapeHtml(m.quant || "Q4_K_M")} • ${m.size_gb} GB${m.is_moe ? " • MoE" : ""}${m.exceeds_pro_recommended ? " • &gt;50B" : ""}</div>
        <div class="cat-tier">${escapeHtml(m.tier || m.subcategory || "")}</div>
        ${m.compat_msg ? `<div class="cat-meta" style="margin-top:4px;${m.alert_level === "unsupported" ? "color:#fca5a5;" : ""}">${escapeHtml(m.compat_msg)}</div>` : ""}
        ${dl ? `
          <div class="dl-stream-box">
            <div class="dl-progress-wrap"><div class="dl-progress-bar" style="width:${dl.percent || 0}%"></div></div>
            <div class="dl-progress-text">${escapeHtml(dl.message || dl.status)} ${dl.speed_str ? `(${escapeHtml(dl.speed_str)})` : ""}</div>
          </div>` : ""}
        <div class="dl-controls-row">
          ${m.downloaded
            ? `<button class="dl-ctrl-btn resume" data-act="load">Load Offline</button>`
            : dl && dl.status === "downloading"
              ? `<button class="dl-ctrl-btn pause" data-act="pause">Pause</button>`
              : dl && dl.status === "paused"
                ? `<button class="dl-ctrl-btn resume" data-act="resume">Resume</button><button class="dl-ctrl-btn restart" data-act="restart">Restart</button>`
                : `<button class="dl-ctrl-btn ${m.alert_level === "unsupported" ? "restart" : "resume"}" data-act="download">${dlLabel}</button>`}
          <button class="dl-ctrl-btn refresh" data-act="inspect">Inspect Quants</button>
        </div>`;

      card.querySelectorAll("button[data-act]").forEach((btn) => {
        btn.onclick = async (ev) => {
          ev.stopPropagation();
          const act = btn.dataset.act;
          if (act === "download") {
            const res = await api("install_catalog_model", m.name, m.title, m.size_gb, m.repo_id, "", false);
            if (res.device_alert) {
              openDeviceAlertModal(res);
              return;
            }
            if (res.warnings?.length) appendMessage("system", `⚠ ${m.title}: ${res.warnings.join(" | ")}`);
            showToast(res.message || "Download started.", res.warnings?.length ? 4800 : 3200);
          } else if (act === "pause") {
            await api("pause_model_download", m.name);
          } else if (act === "resume") {
            await api("resume_model_download", m.name);
          } else if (act === "restart") {
            await api("restart_model_download", m.name);
          } else if (act === "load") {
            toggleModelsSidebar(false);
            $("providerSelect").value = "local";
            syncProviderUI();
            runLoadModel(m.name);
          } else if (act === "inspect") {
            showToast("Querying Hugging Face ?blobs=true...");
            const info = await api("inspect_hf_repo_quants", m.repo_id, m.param_b || 0);
            if (!info.success) {
              showToast(info.message);
              return;
            }
            const rec = info.recommended || {};
            appendMessage(
              "system",
              `[?blobs=true] ${m.repo_id} — Safe Budget: ${info.safe_budget_gb} GB | Recommended: ${rec.filename || rec.quant} (${rec.size_gb || rec.estimated_size_gb} GB) — ${rec.reason || ""}`
            );
            toggleModelsSidebar(false);
          }
        };
      });
      list.appendChild(card);
    });
  }

  function toggleModelsSidebar(forceOpen) {
    const d = $("modelsCatalogSidebar");
    const b = $("modelsBackdrop");
    const open = typeof forceOpen === "boolean" ? forceOpen : !d.classList.contains("open");
    d.classList.toggle("open", open);
    b.classList.toggle("open", open);
    if (open) renderCatalog();
  }

  // ------------------------------------------------------------------
  // Pre-Flight, Device Alert & Model Loading
  // ------------------------------------------------------------------
  function renderPreflightModal(filename, pf, opts = {}) {
    state.lastPreflightFile = filename;
    state.lastPreflightPlan = pf.auto_compress_plan || null;
    const safetyBlocked = Boolean(opts.safetyBlocked);
    const recommendedAction = String(opts.recommendedAction || "");
    const procs = (pf.top_processes || [])
      .map((p) => `<tr><td>${escapeHtml(p.pid)}</td><td>${escapeHtml(p.name)}</td><td>${escapeHtml(p.ram_mb)} MB</td></tr>`)
      .join("");
    $("preflightBody").innerHTML = `
      <div>
        <b>${escapeHtml(filename || "System Budget")}</b> —
        <span class="cat-badge ${pf.fits && !safetyBlocked ? "badge-ready" : "badge-err"}">${safetyBlocked ? "Safety Blocked" : escapeHtml(pf.status)}</span>
        <p style="margin-top:6px;color:#9aa0a6;">${escapeHtml(safetyBlocked ? (opts.safetyMessage || pf.message) : pf.message)}</p>
      </div>
      ${safetyBlocked ? `<div class="message system" style="max-width:100%;"><b>Blocked for System Safety:</b> Direct override is disabled to prevent severe swap thrashing or OS crashes.${recommendedAction === "ssd_streaming" ? " Switch to read-only SSD Layer Streaming below." : ""}</div>` : ""}
      <div class="field-grid-2" style="font-size:12px;">
        <div>Weights: <b>${pf.weight_gb} GB</b><br>KV (${escapeHtml(pf.offload.kv_cache_type)}): <b>${pf.kv_cache_gb} GB</b></div>
        <div>Safe VRAM: <b>${pf.budget.safe_vram_gb} GB</b><br>Safe RAM: <b>${pf.budget.safe_ram_gb} GB</b></div>
      </div>
      <div class="code-preview">${escapeHtml(pf.offload.cli_preview)}</div>
      ${pf.device_check?.can_stream_from_ssd && !pf.fits ? `<div class="message system" style="max-width:100%;">SSD Layer Streaming: Peak RAM ~<b>${pf.device_check.peak_streaming_ram_gb} GB</b>, ~<b>${pf.device_check.estimated_sec_per_token}s/token</b> on NVMe Gen3.</div>` : ""}
      ${procs ? `<table class="proc-table"><thead><tr><th>PID</th><th>Process</th><th>RAM</th></tr></thead><tbody>${procs}</tbody></table>` : ""}`;

    $("btnAutoCompress").style.display = !safetyBlocked && !pf.fits && pf.auto_compress_plan ? "inline-block" : "none";
    const canStream = safetyBlocked ? recommendedAction === "ssd_streaming" : (!pf.fits && (!pf.device_check || pf.device_check.can_stream_from_ssd));
    $("btnStreamFromSsd").style.display = filename && canStream ? "inline-block" : "none";
    $("btnForceLoad").style.display = !safetyBlocked && filename ? "inline-block" : "none";
    openModal("preflightModal");
  }

  function openDeviceAlertModal(res) {
    const dc = res.device_check || {};
    state.lastAlertTarget = {
      model_name: res.model_name,
      title: res.title,
      size_gb: res.size_gb,
      repo_id: res.repo_id,
      filename: res.filename || "",
    };
    setText("deviceAlertHeadline", dc.headline || "Device Warning");
    const alerts = (dc.alerts || [res.message || "Exceeds device limits."])
      .map((a) => `<li>${escapeHtml(a)}</li>`).join("");
    $("deviceAlertBody").innerHTML = `<b>${escapeHtml(res.title || res.model_name)}</b><ul style="margin:8px 0 10px 18px;color:#fecaca;">${alerts}</ul>`;
    const alts = res.alternatives || [];
    $("deviceAlertAlts").innerHTML = alts.length ? `<div class="sb-section-label">Safer Alternatives</div>` : "";
    alts.forEach((alt) => {
      const row = document.createElement("div");
      row.className = "mini-list-row";
      row.innerHTML = `<span><b>${escapeHtml(alt.title)}</b> (${escapeHtml(alt.quant)} • ${alt.size_gb} GB)</span><button class="upload-wallpaper-btn" style="flex:0 0 auto;padding:4px 10px;">Download</button>`;
      row.querySelector("button").onclick = async () => {
        closeModal("deviceAlertModal");
        const r = await api("install_catalog_model", alt.name, alt.title, alt.size_gb, alt.repo_id, "", false);
        showToast(r.message || "Download started.");
      };
      $("deviceAlertAlts").appendChild(row);
    });
    $("btnForceDownload").style.display = res.safety_blocked ? "none" : "inline-block";
    openModal("deviceAlertModal");
  }

  async function runLoadModel(filename, opts = {}) {
    if (!filename) {
      showToast("Select a downloaded model first.");
      return;
    }
    const ctx = parseInt(opts.ctx_size || $("setCtx").value || "4096", 10);
    const kv = opts.kv_cache_type || $("setKvType").value || "q8_0";
    const res = await api("load_model", filename, ctx, kv, false, "", Boolean(opts.force), Boolean(opts.streaming_mode));
    if (res.safety_blocked || res.blocked_by_capacity || (res.preflight_blocked && res.preflight)) {
      showToast(res.message, 5000);
      if (res.preflight) {
        renderPreflightModal(filename, res.preflight, {
          safetyBlocked: Boolean(res.safety_blocked),
          safetyMessage: res.message,
          recommendedAction: res.recommended_action || "",
        });
      }
      return;
    }
    if (res.warnings?.length) appendMessage("system", `⚠ ${filename}: ${res.warnings.join(" | ")}`);
    showToast(res.message, res.warnings?.length ? 4800 : 3200);
    if (res.success) {
      appendMessage("system", `Loaded ${filename} | Flags: ${res.offload?.cli_preview || ""}`);
      renderInstalled(await api("list_models"));
    }
  }

  // ------------------------------------------------------------------
  // Settings Modal & Wallpaper
  // ------------------------------------------------------------------
  function switchSettingsTab(tabId) {
    document.querySelectorAll(".settings-tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".settings-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tabId}`));
    setText("settingsBreadcrumb", `settings / ${tabId}`);
    if (tabId === "api-keys") renderOnlineProviders();
    if (tabId === "your-data") refreshVaultSummary();
    if (tabId === "manage-history") renderSettingsHistory();
  }

  function openSettingsModal(tab = "visuals") {
    switchSettingsTab(tab);
    openModal("settingsModal");
  }

  function renderSettingsHistory() {
    setText("histCountBadge", String(state.history.length));
    const el = $("settingsHistoryPreview");
    if (!el) return;
    el.innerHTML = state.history.slice(0, 20).map((h) =>
      `<div class="mini-list-row"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(h.title || h.user)}</span><span style="color:#9aa0a6;font-size:10.5px;">${escapeHtml(h.model_name || h.profession)}</span></div>`
    ).join("");
  }

  async function refreshVaultSummary() {
    if (!hasApi()) return;
    const v = await api("get_vault_summary");
    const rt = v.runtime || {};
    $("vaultSummaryBox").textContent =
      `SQLite DB: ${v.db_path} (${v.db_size_kb} KB)\nModels dir: ${v.models_dir}\n` +
      `Chats: ${v.history_count} | Installed: ${v.models_count} | App RSS: ${v.app_rss_mb} MB\n` +
      `Prompt Cache: ${v.prompt_cache_mb ?? 0} MB / ${rt.prompt_cache_cap_mb ?? 512} MB cap\n` +
      `llama.cpp Runtime: server=${rt.llama_server_found ? "OK" : "MISSING"}, quantize=${rt.llama_quantize_found ? "OK" : "MISSING"}, imatrix=${rt.llama_imatrix_found ? "OK" : "MISSING"}`;
  }

  function applyWallpaperStyle() {
    const dim = parseInt($("bgDimSlider").value, 10);
    const blur = parseInt($("bgBlurSlider").value, 10);
    const alpha = parseInt($("chatboxAlphaSlider").value, 10);
    setText("bgDimVal", `${dim}%`);
    setText("bgBlurVal", `${blur}px`);
    setText("chatboxAlphaVal", `${alpha}%`);
    $("customWallpaperDimmer").style.background = `rgba(5, 6, 11, ${dim / 100})`;
    $("customWallpaperLayer").style.filter = `blur(${blur}px)`;
    $("stitchPromptBox").style.background = `radial-gradient(circle at 82% 85%, rgba(56,189,248,0.16), rgba(139,92,246,0.14) 38%, rgba(18,20,32,${alpha / 100}) 78%)`;
  }

  function setWallpaperImage(dataUrl) {
    const layer = $("customWallpaperLayer");
    const dimmer = $("customWallpaperDimmer");
    if (dataUrl) {
      layer.style.backgroundImage = `url("${dataUrl}")`;
      layer.style.opacity = "1";
      dimmer.style.display = "block";
    } else {
      layer.style.backgroundImage = "";
      layer.style.opacity = "0";
      dimmer.style.display = "none";
    }
  }

  function applyDisplayName(name) {
    const clean = (name || "ELZAINE USER").trim();
    setText("sidebarUserName", clean);
    const parts = clean.split(/\s+/).filter(Boolean);
    const initials = parts.length >= 2 ? parts[0][0] + parts[1][0] : clean.slice(0, 2);
    setText("userAvatarBadge", initials.toUpperCase() || "EL");
  }

  // ------------------------------------------------------------------
  // Voice Dictation (optional Web Speech API)
  // ------------------------------------------------------------------
  function toggleVoice() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      showToast("Voice dictation isn't supported in this WebView runtime.");
      return;
    }
    if (state.recording && state.recognition) {
      state.recognition.stop();
      return;
    }
    const rec = new SR();
    rec.lang = $("voiceLanguageSelect")?.value || "en-IN";
    rec.interimResults = false;
    rec.onstart = () => { state.recording = true; $("voiceBtn").classList.add("recording"); };
    rec.onend = () => { state.recording = false; $("voiceBtn").classList.remove("recording"); };
    rec.onresult = (ev) => {
      const text = ev.results?.[0]?.[0]?.transcript || "";
      if (text) $("userInput").value = ($("userInput").value + " " + text).trim();
    };
    state.recognition = rec;
    rec.start();
  }

  // ------------------------------------------------------------------
  // Bootstrap & Event Bindings
  // ------------------------------------------------------------------
  async function bootstrap() {
    // Session clock
    setInterval(() => {
      const sec = Math.floor((Date.now() - state.sessionStart) / 1000);
      setText("liveSessionTimer", `${String(Math.floor(sec / 60)).padStart(2, "0")}m ${String(sec % 60).padStart(2, "0")}s`);
    }, 1000);

    if (!hasApi()) {
      setText("teleGPU", "Preview Mode");
      return;
    }
    const info = await api("get_bootstrap_info");
    setText("aboutVersionPill", `v${info.app_version} • Free & Open Source (MIT)`);
    state.onlineProviders = info.online_providers || [];
    const s = info.settings || {};
    applyDisplayName(s.display_name || "ELZAINE USER");
    if ($("editProfileNameInput")) $("editProfileNameInput").value = s.display_name || "ELZAINE USER";
    $("providerSelect").value = s.active_ai_provider || "local";
    $("professionSelect").value = s.default_profession || "general";
    $("genDefaultProfession").value = s.default_profession || "general";
    $("setCtx").value = String(s.n_ctx || 4096);
    $("setKvType").value = s.kv_cache_type || "q8_0";
    $("setKvQualityMode").value = s.kv_quality_mode || "balanced";
    $("setSpeculativeMode").value = s.speculative_mode || "auto";
    $("setTensorSplit").value = s.tensor_split || "";
    $("gpuBackendSelect").value = s.gpu_mode || "auto";
    $("bgDimSlider").value = String(Math.round((s.bg_opacity ?? 0.45) * 100));
    $("bgBlurSlider").value = String(s.bg_blur ?? 4);
    $("chatboxAlphaSlider").value = String(Math.round((s.chatbox_alpha ?? 0.56) * 100));
    $("chkAutoSaveHistory").checked = s.auto_save_history !== false;
    $("chkStreamTokens").checked = s.stream_tokens !== false;
    $("chkBreakReminder").checked = s.break_reminder_enabled !== false;
    $("chkNotifyCompletion").checked = s.notify_completion !== false;
    $("dailyLimitSlider").value = String(s.daily_limit_mins || 180);
    setText("dailyLimitVal", `${s.daily_limit_mins || 180} mins`);
    setText("dailyGoalDisplay", `${s.daily_limit_mins || 180} mins`);
    applyWallpaperStyle();
    if (info.wallpaper_data_url) setWallpaperImage(info.wallpaper_data_url);
    applyTelemetry(info.telemetry);
    connectTelemetryWS(info.ws_url);
    syncProviderUI();
    renderOnlineProviders();

    if (!s.terms_accepted_v1) openModal("termsModal");

    state.history = await api("get_chat_history");
    renderInstalled(await api("list_models"));
    state.catalog = await api("list_catalog_models");
    renderCatalog();
    renderSidebarList();

    setInterval(async () => {
      try {
        state.downloads = await api("get_download_progress");
        if ($("modelsCatalogSidebar").classList.contains("open")) renderCatalog();
        if (state.activeSidebarTab === "library" && $("geminiSidebar").classList.contains("expanded")) renderSidebarList();
        const jobs = await api("get_quantization_jobs");
        if (jobs && jobs.length) {
          $("quantJobsList").innerHTML = jobs.map((j) =>
            `<div class="mini-list-row" style="flex-direction:column;align-items:stretch;gap:4px;">
              <strong>${escapeHtml(j.target_quant)} — ${escapeHtml(j.status)} (${j.progress_pct}%)</strong>
              <div class="dl-progress-wrap"><div class="dl-progress-bar" style="width:${j.progress_pct}%"></div></div>
              <span style="font-size:10.5px;color:#9aa0a6;">${escapeHtml(j.log_tail || "")}</span>
            </div>`
          ).join("");
        }
      } catch (_) {}
    }, 1200);
  }

  // Bind UI controls
  $("btnToggleSidebarLogo").onclick = $("btnToggleSidebarTitle").onclick = $("btnCollapseSidebar").onclick = () => toggleSidebar();
  $("btnToggleSbSearch").onclick = () => {
    $("sbSearchWrapper").classList.toggle("open");
    if ($("sbSearchWrapper").classList.contains("open")) $("sbSearchInput").focus();
  };
  $("navRailSearch").onclick = () => {
    toggleSidebar(true);
    $("sbSearchWrapper").classList.add("open");
    $("sbSearchInput").focus();
  };
  $("sbSearchInput").oninput = renderSidebarList;
  $("navNewChat").onclick = () => {
    $("chatContainer").innerHTML = "";
    $("chatContainer").style.display = "none";
    $("heroSection").style.display = "block";
    $("navNewChat").classList.add("active");
    $("navLibrary").classList.remove("active");
    $("navHistory").classList.remove("active");
  };
  $("navLibrary").onclick = () => showSidebarTab("library");
  $("navHistory").onclick = () => showSidebarTab("history");
  $("navApiKeys").onclick = () => openSettingsModal("api-keys");
  $("navQuantLab").onclick = () => openSettingsModal("engine-lab");
  $("btnRailSettings").onclick = $("btnExpandedSettings").onclick = () => openSettingsModal("visuals");
  $("btnProfileTrigger").onclick = () => openSettingsModal("api-keys");
  $("btnCloseSettings").onclick = () => closeModal("settingsModal");

  document.querySelectorAll(".settings-tab-btn").forEach((b) => {
    b.onclick = () => switchSettingsTab(b.dataset.tab);
  });
  document.querySelectorAll("[data-close]").forEach((b) => {
    b.onclick = () => closeModal(b.dataset.close);
  });

  $("btnOpenAllModels").onclick = $("heroBtnModels").onclick = () => toggleModelsSidebar(true);
  $("btnCloseCatalog").onclick = $("modelsBackdrop").onclick = () => toggleModelsSidebar(false);
  $("heroBtnApiKeys").onclick = () => openSettingsModal("api-keys");
  $("heroBtnQuantLab").onclick = () => openSettingsModal("engine-lab");
  $("modeStatusPill").onclick = () => openSettingsModal("api-keys");
  $("btnDockConfigKey").onclick = () => openSettingsModal("api-keys");

  document.querySelectorAll(".hf-tier-tab").forEach((t) => {
    t.onclick = async () => {
      document.querySelectorAll(".hf-tier-tab").forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      state.activeTier = t.dataset.tier;
      state.activeSubcat = "All";
      renderSubcatBar();
      if (state.activeTier === "LIVE_HUB" && !state.liveResults.length) {
        $("btnHfSearch").click();
      } else {
        renderCatalog();
      }
    };
  });
  $("hfSearchInput").oninput = () => { if (state.activeTier !== "LIVE_HUB") renderCatalog(); };
  $("hfSearchInput").onkeydown = (e) => { if (e.key === "Enter") $("btnHfSearch").click(); };
  $("btnHfSearch").onclick = async () => {
    const q = $("hfSearchInput").value.trim();
    showToast("Searching Hugging Face Hub...");
    state.liveResults = await api("search_huggingface", q);
    state.activeTier = "LIVE_HUB";
    document.querySelectorAll(".hf-tier-tab").forEach((x) => x.classList.toggle("active", x.dataset.tier === "LIVE_HUB"));
    renderSubcatBar();
    renderCatalog();
  };

  $("providerSelect").onchange = async () => {
    const pid = $("providerSelect").value;
    syncProviderUI();
    if (hasApi()) await api("save_ui_settings", { active_ai_provider: pid });
  };
  $("btnDockLoad").onclick = () => runLoadModel($("modelSelect").value);
  $("btnDockStop").onclick = async () => {
    await api("stop_model");
    showToast("llama-server stopped. RAM/VRAM freed.");
    renderInstalled(await api("list_models"));
  };
  $("btnDockPreflight").onclick = async () => {
    const name = $("modelSelect").value || (state.catalog[0] && state.catalog[0].name);
    if (!name) return;
    const pf = await api("preflight_check_model", name, parseInt($("setCtx").value, 10), $("setKvType").value);
    renderPreflightModal(name, pf);
  };
  $("btnAutoCompress").onclick = async () => {
    if (!state.lastPreflightFile || !state.lastPreflightPlan) return;
    closeModal("preflightModal");
    $("setCtx").value = String(state.lastPreflightPlan.ctx_size);
    $("setKvType").value = state.lastPreflightPlan.kv_cache_type;
    await runLoadModel(state.lastPreflightFile, state.lastPreflightPlan);
  };
  $("btnStreamFromSsd").onclick = async () => {
    if (!state.lastPreflightFile) return;
    closeModal("preflightModal");
    await runLoadModel(state.lastPreflightFile, { streaming_mode: true });
  };
  $("btnForceLoad").onclick = async () => {
    closeModal("preflightModal");
    await runLoadModel(state.lastPreflightFile, { force: true });
  };
  $("btnForceDownload").onclick = async () => {
    const t = state.lastAlertTarget;
    closeModal("deviceAlertModal");
    if (!t) return;
    const res = await api("install_catalog_model", t.model_name, t.title, t.size_gb, t.repo_id, t.filename, true);
    showToast(res.message || "Download started.");
  };

  $("btnSend").onclick = sendMessage;
  $("userInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  $("btnAttachFile").onclick = () => $("fileUploader").click();
  $("fileUploader").onchange = async (e) => {
    const files = Array.from(e.target.files || []);
    for (const f of files.slice(0, 5)) {
      if (f.size > 200_000) {
        showToast(`${f.name} skipped (>200 KB).`);
        continue;
      }
      const txt = await f.text();
      state.attachments.push({ name: f.name, content: txt });
    }
    renderAttachments();
    e.target.value = "";
  };
  $("voiceBtn").onclick = toggleVoice;

  // API key file upload (.txt / .env / .json)
  $("btnUploadKeyFile").onclick = () => $("apiKeyFileInput").click();
  $("apiKeyFileInput").onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const content = await f.text();
    const res = await api("import_api_key_file", f.name, content, "");
    if (res.providers) state.onlineProviders = res.providers;
    renderOnlineProviders();
    syncProviderUI();
    showToast(res.message || "Key file processed.", 4500);
    e.target.value = "";
  };

  // Wallpaper & visuals
  $("btnUploadWallpaper").onclick = () => $("bgImageUploader").click();
  $("bgImageUploader").onchange = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const url = String(reader.result || "");
      setWallpaperImage(url);
      if (hasApi()) await api("save_custom_wallpaper", url);
      showToast("Custom wallpaper applied.");
    };
    reader.readAsDataURL(f);
  };
  $("btnResetWallpaper").onclick = async () => {
    setWallpaperImage("");
    if (hasApi()) await api("save_custom_wallpaper", "");
    showToast("Wallpaper reset.");
  };
  $("bgDimSlider").oninput = $("bgBlurSlider").oninput = $("chatboxAlphaSlider").oninput = applyWallpaperStyle;
  $("btnSaveVisuals").onclick = async () => {
    if (hasApi()) {
      await api("save_ui_settings", {
        bg_opacity: parseInt($("bgDimSlider").value, 10) / 100,
        bg_blur: parseInt($("bgBlurSlider").value, 10),
        chatbox_alpha: parseInt($("chatboxAlphaSlider").value, 10) / 100,
        gpu_mode: $("gpuBackendSelect").value,
      });
    }
    closeModal("settingsModal");
    showToast("Visual settings saved.");
  };

  // General, Engine, History, Data, Terms, Feedback
  $("btnSaveDisplayName").onclick = async () => {
    const name = $("editProfileNameInput").value.trim() || "ELZAINE USER";
    applyDisplayName(name);
    await api("save_ui_settings", { display_name: name });
    showToast("Display name saved.");
  };
  $("genDefaultProfession").onchange = async () => {
    $("professionSelect").value = $("genDefaultProfession").value;
    await api("save_ui_settings", { default_profession: $("genDefaultProfession").value });
  };
  $("chkStreamTokens").onchange = () => api("save_ui_settings", { stream_tokens: $("chkStreamTokens").checked });
  $("chkAutoSaveHistory").onchange = () => api("save_ui_settings", { auto_save_history: $("chkAutoSaveHistory").checked });
  $("chkBreakReminder").onchange = () => api("save_ui_settings", { break_reminder_enabled: $("chkBreakReminder").checked });
  $("chkNotifyCompletion").onchange = () => api("save_ui_settings", { notify_completion: $("chkNotifyCompletion").checked });
  $("dailyLimitSlider").oninput = () => {
    const v = $("dailyLimitSlider").value;
    setText("dailyLimitVal", `${v} mins`);
    setText("dailyGoalDisplay", `${v} mins`);
  };
  $("dailyLimitSlider").onchange = () => api("save_ui_settings", { daily_limit_mins: parseInt($("dailyLimitSlider").value, 10) });

  $("btnSaveEngineSettings").onclick = async () => {
    await api("save_ui_settings", {
      n_ctx: parseInt($("setCtx").value, 10),
      kv_cache_type: $("setKvType").value,
      kv_quality_mode: $("setKvQualityMode").value,
      speculative_mode: $("setSpeculativeMode").value,
      tensor_split: $("setTensorSplit").value.trim(),
    });
    showToast("Engine settings saved.");
  };
  $("btnToggleApiServer").onclick = async () => {
    const next = !state.apiProxyRunning;
    const res = await api("toggle_openai_api_server", next, 8080);
    showToast(res.message);
  };
  $("btnClearPromptCache").onclick = async () => {
    const res = await api("clear_prompt_cache");
    showToast(`Prompt cache cleared (${res.removed || 0} files).`);
  };
  $("btnStartQuant").onclick = async () => {
    const res = await api(
      "start_quantization_job",
      $("qSourcePath").value.trim(),
      $("qTargetQuant").value,
      $("qImatrixPath").value.trim(),
      parseInt($("qTargetSizeMb").value || "0", 10),
      0.0,
      $("qDeleteFp16").checked,
      parseInt($("qMaxBuf").value || "2048", 10),
      $("qPreserveQuality").checked,
      $("qAutoImatrix").checked,
      $("qCorpusPath").value.trim()
    );
    $("quantSafetyNotice").innerHTML = res.device_alert ? `<span style="color:#f87171;">⚠ ${escapeHtml(res.message)}</span>` : "";
    showToast(res.message || `Started job ${res.job_id}`);
  };
  $("btnShardLayers").onclick = async () => {
    const res = await api("shard_model_to_layers", $("qSourcePath").value.trim());
    showToast(res.message || (res.success ? "Sharded to .elzpack!" : "Failed."));
  };

  $("btnClearHistory").onclick = async () => {
    await api("clear_chat_history");
    state.history = [];
    renderSettingsHistory();
    renderSidebarList();
    showToast("Chat history cleared.");
  };
  $("btnRefreshVault").onclick = refreshVaultSummary;
  $("btnExportData").onclick = async () => {
    const data = await api("export_workspace_data");
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "elzaine-ai-export.json";
    a.click();
    showToast("Exported non-secret workspace JSON.");
  };
  $("btnSubmitFeedback").onclick = async () => {
    const res = await api("submit_feedback", $("fbCategorySelect").value, parseInt($("fbRatingSelect").value, 10), $("fbMessageInput").value.trim());
    setText("fbStatusMsg", `Saved locally (${res.count || 1} total entries).`);
    $("fbMessageInput").value = "";
  };
  $("btnOpenTermsModal").onclick = () => { closeModal("settingsModal"); openModal("termsModal"); };
  $("btnAcceptTerms").onclick = async () => {
    try { await api("save_ui_settings", { terms_accepted_v1: true }); } catch (_) {}
    closeModal("termsModal");
  };

  window.addEventListener("pywebviewready", bootstrap);
  setTimeout(() => { if (!hasApi()) bootstrap(); }, 300);
})();
