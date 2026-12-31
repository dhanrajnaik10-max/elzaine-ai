(() => {
  "use strict";

  const state = {
    catalog: [],
    liveResults: [],
    installed: [],
    downloads: {},
    activeTier: "All",
    license: { is_pro: false },
    lastPreflightFile: "",
    lastPreflightPlan: null,
    ws: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 3200) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), ms);
  }

  function hasApi() {
    return Boolean(window.pywebview && window.pywebview.api);
  }

  async function api(method, ...args) {
    if (!hasApi()) {
      throw new Error("Desktop bridge not active (preview mode).");
    }
    return window.pywebview.api[method](...args);
  }

  // Minimal DOM repaint helper for 1 Hz WebSocket telemetry
  function setText(id, val) {
    const el = $(id);
    if (el && el.textContent !== val) el.textContent = val;
  }

  function applyTelemetry(t) {
    if (!t) return;
    setText("tCpu", t.cpu_percent_str || "--%");
    setText("tFreq", t.cpu_freq_str && t.cpu_freq_str !== "N/A" ? `(${t.cpu_freq_str})` : "");
    setText("tRam", `${(t.used_ram ?? 0).toFixed(1)}/${(t.total_ram ?? 0).toFixed(1)} GB`);
    setText("tSafe", `${(t.safe_budget_gb ?? 0).toFixed(1)} GB`);
    setText("tGpu", t.gpu_util_str || t.gpu_name || "--");
    setText("tNet", `↓${t.download_str || "0 KB/s"}`);
    setText("tRss", `${(t.app_rss_mb ?? 0).toFixed(0)} MB`);

    const stopBtn = $("btnStopModel");
    if (stopBtn && t.server) {
      stopBtn.style.display = t.server.running ? "inline-block" : "none";
    }
    const apiBadge = $("apiBadge");
    if (apiBadge && t.server) {
      apiBadge.textContent = t.server.api_proxy_running
        ? `:${t.server.api_proxy_port}`
        : state.license.is_pro
          ? "Ready"
          : "Pro";
      apiBadge.className = t.server.api_proxy_running ? "badge badge-ok" : "badge badge-pro";
    }
  }

  function connectTelemetryWS(wsUrl) {
    if (!wsUrl) return;
    try {
      const ws = new WebSocket(wsUrl);
      state.ws = ws;
      ws.onopen = () => $("wsDot").classList.add("live");
      ws.onmessage = (evt) => {
        try {
          applyTelemetry(JSON.parse(evt.data));
        } catch (_) {}
      };
      ws.onclose = () => {
        $("wsDot").classList.remove("live");
        setTimeout(() => connectTelemetryWS(wsUrl), 2000);
      };
      ws.onerror = () => ws.close();
    } catch (_) {
      $("wsDot").classList.remove("live");
    }
  }

  function updateLicenseUI(lic) {
    state.license = lic || { is_pro: false };
    const card = $("licenseCard");
    if (state.license.is_pro) {
      card.classList.add("pro");
      setText("licenseTierTitle", "Elzaine Pro");
      const b = $("licenseTierBadge");
      b.textContent = "Lifetime";
      b.className = "badge badge-ok";
      setText("licenseTierSub", state.license.email || "20B–50B, Quant Lab, Dual-GPU & API unlocked.");
      $("btnActivatePro").textContent = "Manage License";
      $("btnDeactivateLicense").style.display = "inline-block";
    } else {
      card.classList.remove("pro");
      setText("licenseTierTitle", "Elzaine Free");
      const b = $("licenseTierBadge");
      b.textContent = "≤ 9B";
      b.className = "badge badge-free";
      setText("licenseTierSub", "Unlock 20B–50B MoE, Quant Lab, Dual-GPU & API Server.");
      $("btnActivatePro").textContent = "Activate Pro Key";
      $("btnDeactivateLicense").style.display = "none";
    }
    $("licenseStatusDetail").innerHTML = state.license.is_pro
      ? `<b>Active:</b> ${state.license.tier_label}<br>Mode: ${state.license.activation_mode}<br>Key: <code>${state.license.key_masked}</code>`
      : `Free tier lets you <b>download and run any model size</b> that fits your PC natively with unoptimized <code>f16</code> KV cache (no 9B cap!). Upgrade once (<b>$15 Global</b> / <b>₹799 India UPI</b>) to unlock RAM/KV compression (<code>q4_0</code> / <code>q8_0/q4_0</code>), MoE offloading, SSD layer streaming, Quant Lab, Speculative Decoding, Prompt Caching, Dual-GPU splitting, and the local OpenAI API server.`;
  }

  function appendMessage(role, text) {
    const hero = $("heroState");
    if (hero) hero.style.display = "none";
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.textContent = text;
    const wrap = $("chatWrap");
    wrap.appendChild(div);
    wrap.scrollTop = wrap.scrollHeight;
  }

  function renderInstalled(models) {
    state.installed = models || [];
    const list = $("installedList");
    const sel = $("modelSelect");
    const prev = sel.value;
    list.innerHTML = "";
    sel.innerHTML = `<option value="">Select model...</option>`;

    if (!state.installed.length) {
      list.innerHTML = `<div style="font-size:11.5px;color:var(--text-muted);padding:4px;">No .gguf models yet. Open All Models to download.</div>`;
      return;
    }

    state.installed.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = `${m.title || m.name} (${m.size_gb} GB)`;
      sel.appendChild(opt);

      const item = document.createElement("div");
      item.className = "list-item";
      item.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${m.title || m.name}</strong>
          ${m.active ? '<span class="badge badge-ok">Live</span>' : m.needs_pro_ram_opt ? '<span class="badge badge-pro">Pro RAM Opt</span>' : m.exceeds_pro_recommended && state.license.is_pro ? '<span class="badge badge-warn">&gt;50B</span>' : ""}
        </div>
        <div class="meta">
          <span>${m.quant} • ${m.size_gb} GB${m.param_b ? ` • ${Number(m.param_b).toFixed(1)}B` : ""}${m.is_moe ? " • MoE" : ""}</span>
          <span>${m.status}</span>
        </div>`;
      item.onclick = () => {
        sel.value = m.name;
        runLoadModel(m.name);
      };
      list.appendChild(item);
    });
    if (prev) sel.value = prev;
  }

  function renderHistory(items) {
    const el = $("historyList");
    el.innerHTML = "";
    if (!items || !items.length) {
      el.innerHTML = `<div style="font-size:11.5px;color:var(--text-muted);padding:4px;">No saved chats yet.</div>`;
      return;
    }
    items.slice(0, 15).forEach((h) => {
      const d = document.createElement("div");
      d.className = "list-item";
      d.innerHTML = `<span>${h.title}</span><div class="meta"><span>${h.profession}</span><span>${(h.timestamp || "").slice(0, 10)}</span></div>`;
      d.onclick = () => {
        $("chatWrap").innerHTML = "";
        appendMessage("user", h.user);
        appendMessage("assistant", h.assistant);
      };
      el.appendChild(d);
    });
  }

  function renderCatalog() {
    const list = $("catalogList");
    list.innerHTML = "";
    const items =
      state.activeTier === "Live"
        ? state.liveResults
        : state.activeTier === "All"
          ? state.catalog
          : state.catalog.filter((c) => c.category === state.activeTier);

    if (!items.length) {
      list.innerHTML = `<div class="model-card-sub" style="text-align:center;padding:24px;">No models found in this view.</div>`;
      return;
    }

    items.forEach((m) => {
      const dl = state.downloads[m.name];
      const badgeCls =
        m.alert_level === "unsupported"
          ? "badge-err"
          : m.alert_level === "disk_streaming"
            ? "badge-moe"
            : m.compatibility === "Compatible"
              ? "badge-ok"
              : m.compatibility === "Tight Fit"
                ? "badge-warn"
                : "badge-err";
      const needsOpt = Boolean(m.needs_pro_ram_opt);
      const dlBtnLabel =
        m.alert_level === "unsupported"
          ? "⚠ Low Disk"
          : needsOpt
            ? "Download (Needs Pro Opt)"
            : m.alert_level === "disk_streaming"
              ? "Download (SSD Stream)"
              : m.free_runs_natively && !state.license.is_pro
                ? "Download (Fits PC Free)"
                : "Download";

      const card = document.createElement("div");
      card.className = "model-card";
      if (m.alert_level === "unsupported") {
        card.style.borderColor = "rgba(248, 113, 113, 0.45)";
      }
      card.innerHTML = `
        <div class="model-card-head">
          <div class="model-card-title">${m.title}</div>
          <span class="badge ${badgeCls}">${m.compatibility || "Est."}</span>
        </div>
        <div class="model-card-sub">${m.tier || m.subcategory || ""}</div>
        <div class="model-card-tags">
          <span class="badge badge-free">${m.quant || "Q4_K_M"} • ${m.size_gb} GB</span>
          ${m.is_moe ? '<span class="badge badge-moe">MoE</span>' : ""}
          ${needsOpt ? '<span class="badge badge-pro">Needs Pro RAM Opt</span>' : ""}
          ${m.free_runs_natively && !state.license.is_pro ? '<span class="badge badge-ok">Runs Natively</span>' : ""}
          ${m.exceeds_pro_recommended && state.license.is_pro ? '<span class="badge badge-warn">&gt;50B Tier</span>' : ""}
        </div>
        <div class="model-card-sub" style="${m.alert_level === "unsupported" ? "color:#fca5a5;" : ""}">${m.compat_msg || ""}</div>
        ${dl ? `
          <div class="progress-bar"><div class="progress-fill" style="width:${dl.percent || 0}%"></div></div>
          <div class="model-card-sub">${dl.message || dl.status} (${dl.speed_str || ""})</div>
        ` : ""}
        <div class="model-card-actions">
          ${m.downloaded
            ? `<button class="btn btn-primary btn-sm" data-act="load">${needsOpt ? "Load (Needs Pro Opt)" : "Load"}</button>`
            : dl && dl.status === "downloading"
              ? `<button class="btn btn-sm" data-act="pause">Pause</button>`
              : dl && dl.status === "paused"
                ? `<button class="btn btn-primary btn-sm" data-act="resume">Resume</button><button class="btn btn-sm" data-act="restart">Restart</button>`
                : `<button class="btn ${m.alert_level === "unsupported" ? "btn-danger" : "btn-primary"} btn-sm" data-act="download">${dlBtnLabel}</button>`}
          <button class="btn btn-sm" data-act="inspect">Inspect Quants</button>
        </div>`;

      card.querySelectorAll("button[data-act]").forEach((btn) => {
        btn.onclick = async () => {
          const act = btn.dataset.act;
          if (act === "download") {
            const res = await api("install_catalog_model", m.name, m.title, m.size_gb, m.repo_id, "", false);
            if (res.device_alert) {
              openDeviceAlertModal(res);
              return;
            }
            if (res.warnings && res.warnings.length) {
              appendMessage("system", `⚠ Download note (${m.title}): ${res.warnings.join(" | ")}`);
            }
            showToast(res.message || "Download started.", res.warnings && res.warnings.length ? 4800 : 3200);
          } else if (act === "pause") {
            await api("pause_model_download", m.name);
          } else if (act === "resume") {
            await api("resume_model_download", m.name);
          } else if (act === "restart") {
            await api("restart_model_download", m.name);
          } else if (act === "load") {
            $("catalogDrawer").classList.remove("open");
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
            $("catalogDrawer").classList.remove("open");
          }
        };
      });

      list.appendChild(card);
    });
  }

  function openModal(id) { $(id).classList.add("open"); }
  function closeModal(id) { $(id).classList.remove("open"); }

  function renderPreflightModal(filename, pf, opts = {}) {
    state.lastPreflightFile = filename;
    state.lastPreflightPlan = pf.auto_compress_plan || null;
    const isPro = Boolean(state.license.is_pro);
    const blockedByCapacity = Boolean(opts.blockedByCapacity);
    const safetyBlocked = Boolean(opts.safetyBlocked);
    const recommendedAction = String(opts.recommendedAction || "");
    const procs = (pf.top_processes || [])
      .map((p) => `<tr><td>${p.pid}</td><td>${p.name}</td><td>${p.ram_mb} MB</td></tr>`)
      .join("");
    $("preflightBody").innerHTML = `
      <div style="font-size:13px;line-height:1.5;">
        <b>${filename || "System Budget"}</b> —
        <span class="badge ${pf.fits && !safetyBlocked ? "badge-ok" : "badge-err"}">${safetyBlocked ? "Safety Blocked" : pf.status}</span>
        <p style="margin-top:6px;color:var(--text-muted);">${safetyBlocked ? (opts.safetyMessage || pf.message) : pf.message}</p>
      </div>
      ${safetyBlocked ? `
        <div class="msg system" style="margin-top:10px;border-color:rgba(248,113,113,0.65);background:rgba(248,113,113,0.16);color:#fecaca;">
          <b>Blocked for System Safety (Applies to Free &amp; Pro):</b> Direct override is disabled to prevent severe swap thrashing, OS crashes, or data loss.
          ${recommendedAction === "ssd_streaming" && isPro ? " Switch to read-only SSD Layer Streaming below." : " Free disk space, lower context/KV cache, or choose a smaller model."}
        </div>` : blockedByCapacity ? `
        <div class="msg system" style="margin-top:10px;border-color:rgba(248,113,113,0.45);background:rgba(248,113,113,0.12);color:#fecaca;">
          <b>Blocked on Free Tier:</b> This model exceeds your current system capacity. Close heavy apps below or
          upgrade to Pro for compression, MoE offloading, and SSD layer streaming.
          <div style="margin-top:8px;"><button class="btn btn-primary btn-sm" id="btnPreflightUpgrade">Upgrade to Pro</button></div>
        </div>` : ""}
      <div class="field-grid" style="margin-top:10px;font-size:12px;">
        <div>Weights: <b>${pf.weight_gb} GB</b><br>KV Cache (${pf.offload.kv_cache_type}): <b>${pf.kv_cache_gb} GB</b></div>
        <div>Safe VRAM: <b>${pf.budget.safe_vram_gb} GB</b><br>Safe RAM: <b>${pf.budget.safe_ram_gb} GB</b></div>
      </div>
      <div style="margin-top:10px;">
        <div class="list-header">Computed llama-server Flags</div>
        <div class="code-preview">${pf.offload.cli_preview}</div>
      </div>
      ${pf.device_check && pf.device_check.can_stream_from_ssd && !pf.fits ? `
        <div class="msg system" style="margin-top:10px;border-color:rgba(168,85,247,0.45);background:rgba(168,85,247,0.12);color:#e9d5ff;">
          <b>SSD Layer Streaming Available (Pro):</b> Only ~2 layers kept in RAM at once
          (Peak RAM ~<b>${pf.device_check.peak_streaming_ram_gb} GB</b>, honest wait time ~<b>${pf.device_check.estimated_sec_per_token}s/token</b> on NVMe Gen3).
        </div>` : ""}
      ${pf.fp16_conversion_locked ? `<div class="msg system" style="margin-top:10px;">${pf.fp16_lock_message}</div>` : ""}
      ${procs ? `
        <div style="margin-top:10px;">
          <div class="list-header">Top 5 RAM-Hungry Processes (~${pf.reclaimable_mb} MB reclaimable)</div>
          <table class="proc-table"><thead><tr><th>PID</th><th>Process</th><th>RAM</th></tr></thead><tbody>${procs}</tbody></table>
        </div>` : ""}`;

    const upgBtn = $("btnPreflightUpgrade");
    if (upgBtn) {
      upgBtn.onclick = () => {
        closeModal("preflightModal");
        openModal("licenseModal");
      };
    }
    $("btnAutoCompress").style.display = isPro && !safetyBlocked && !pf.fits && pf.auto_compress_plan ? "inline-block" : "none";
    const canStreamOffer = safetyBlocked ? recommendedAction === "ssd_streaming" : (!pf.fits && (!pf.device_check || pf.device_check.can_stream_from_ssd));
    $("btnStreamFromSsd").style.display = isPro && filename && canStreamOffer ? "inline-block" : "none";
    $("btnForceLoad").style.display = isPro && !safetyBlocked && filename ? "inline-block" : "none";
    openModal("preflightModal");
  }

  async function runLoadModel(filename, opts = {}) {
    if (!filename) {
      showToast("Select a downloaded model first.");
      return;
    }
    const ctx = parseInt(opts.ctx_size || $("ctxSelect").value, 10);
    const kv = opts.kv_cache_type || $("kvSelect").value;
    const res = await api(
      "load_model",
      filename,
      ctx,
      kv,
      Boolean(state.license.is_pro),
      "",
      Boolean(opts.force),
      Boolean(opts.streaming_mode)
    );
    if (res.pro_required) {
      showToast(res.message, 4500);
      openModal("licenseModal");
      return;
    }
    if (res.safety_blocked || res.blocked_by_capacity || (res.preflight_blocked && res.preflight)) {
      showToast(res.message, 5000);
      if (res.safety_blocked) {
        appendMessage("system", `🛡 ${res.message}`);
      }
      if (res.preflight) {
        renderPreflightModal(filename, res.preflight, {
          blockedByCapacity: Boolean(res.blocked_by_capacity),
          safetyBlocked: Boolean(res.safety_blocked),
          safetyMessage: res.message,
          recommendedAction: res.recommended_action || "",
        });
      }
      return;
    }
    if (res.warnings && res.warnings.length) {
      const prefix = res.risk_level === "critical" ? "⚠ CRITICAL MEMORY RISK" : "⚠";
      appendMessage("system", `${prefix} ${filename}: ${res.warnings.join(" | ")}`);
    }
    if (res.auto_healed_from && res.auto_healed_to) {
      appendMessage(
        "system",
        `Auto-healed launch: ${res.auto_healed_from.ctx_size} ctx / ${res.auto_healed_from.kv_cache_type} → ${res.auto_healed_to.ctx_size} ctx / ${res.auto_healed_to.kv_cache_type} (${res.auto_healed_to.mode}).`
      );
    }
    showToast(res.message, res.warnings && res.warnings.length ? 4800 : 3200);
    if (res.success) {
      appendMessage("system", `Loaded ${filename} | Flags: ${res.offload?.cli_preview || ""}`);
      renderInstalled(await api("list_models"));
    }
  }

  async function bootstrap() {
    if (!hasApi()) {
      setText("tGpu", "Preview Mode");
      return;
    }
    const info = await api("get_bootstrap_info");
    setText("appVersionLabel", `v${info.app_version} • Local Engine`);
    updateLicenseUI(info.license);
    applyTelemetry(info.telemetry);
    connectTelemetryWS(info.ws_url);
    $("ctxSelect").value = String(info.settings.n_ctx || 4096);
    $("setCtx").value = String(info.settings.n_ctx || 4096);
    $("setTensorSplit").value = info.settings.tensor_split || "";
    if ($("setKvQualityMode")) $("setKvQualityMode").value = info.settings.kv_quality_mode || "balanced";
    if ($("setSpeculativeMode")) $("setSpeculativeMode").value = info.settings.speculative_mode || "auto";
    if (!info.settings.terms_accepted_v1 && $("termsModal")) {
      openModal("termsModal");
    }
    renderInstalled(await api("list_models"));
    renderHistory(await api("get_chat_history"));
    state.catalog = await api("list_catalog_models");
    renderCatalog();

    // Poll download progress & quant jobs lightly every 1s only when active
    setInterval(async () => {
      try {
        state.downloads = await api("get_download_progress");
        if ($("catalogDrawer").classList.contains("open")) renderCatalog();
        const jobs = await api("get_quantization_jobs");
        if (jobs && jobs.length) {
          $("quantJobsList").innerHTML = jobs
            .map(
              (j) => `<div class="list-item"><strong>${j.target_quant} — ${j.status} (${j.progress_pct}%)</strong>
              <div class="progress-bar"><div class="progress-fill" style="width:${j.progress_pct}%"></div></div>
              <div class="meta"><span>${j.log_tail}</span></div></div>`
            )
            .join("");
        }
      } catch (_) {}
    }, 1200);
  }

  // Event bindings
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.onclick = () => closeModal(btn.dataset.close);
  });

  $("btnNewChat").onclick = () => {
    $("chatWrap").innerHTML = "";
    const hero = document.createElement("div");
    hero.className = "hero";
    hero.id = "heroState";
    hero.innerHTML = `<h1>New Local Session</h1><p>100% offline chat running against your selected GGUF model.</p>`;
    $("chatWrap").appendChild(hero);
  };

  $("btnOpenCatalog").onclick = $("btnTopCatalog").onclick = () => $("catalogDrawer").classList.add("open");
  $("btnCloseCatalog").onclick = () => $("catalogDrawer").classList.remove("open");

  document.querySelectorAll(".tier-tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tier-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.activeTier = tab.dataset.tier;
      renderCatalog();
    };
  });

  $("btnHfSearch").onclick = async () => {
    const q = $("hfSearchInput").value.trim();
    showToast("Searching Hugging Face Hub...");
    state.liveResults = await api("search_huggingface", q);
    state.activeTier = "Live";
    document.querySelectorAll(".tier-tab").forEach((t) => t.classList.toggle("active", t.dataset.tier === "Live"));
    renderCatalog();
  };

  $("btnLoadSelected").onclick = () => runLoadModel($("modelSelect").value);
  $("btnStopModel").onclick = async () => {
    await api("stop_model");
    showToast("llama-server stopped. VRAM/RAM freed.");
    renderInstalled(await api("list_models"));
  };

  $("btnPreflight").onclick = async () => {
    const name = $("modelSelect").value || (state.catalog[0] && state.catalog[0].name);
    if (!name) return;
    const pf = await api("preflight_check_model", name, parseInt($("ctxSelect").value, 10), $("kvSelect").value);
    renderPreflightModal(name, pf);
  };

  $("btnAutoCompress").onclick = async () => {
    if (!state.lastPreflightFile || !state.lastPreflightPlan) return;
    closeModal("preflightModal");
    $("ctxSelect").value = String(state.lastPreflightPlan.ctx_size);
    $("kvSelect").value = state.lastPreflightPlan.kv_cache_type;
    await runLoadModel(state.lastPreflightFile, state.lastPreflightPlan);
  };

  $("btnForceLoad").onclick = async () => {
    closeModal("preflightModal");
    await runLoadModel(state.lastPreflightFile, { force: true });
  };

  $("btnSend").onclick = async () => {
    const text = $("promptInput").value.trim();
    if (!text) return;
    $("promptInput").value = "";
    appendMessage("user", text);
    try {
      const res = await api("generate", text, $("professionSelect").value);
      appendMessage(res.success ? "assistant" : "system", res.text);
      if (res.success) renderHistory(await api("get_chat_history"));
    } catch (err) {
      appendMessage("system", String(err));
    }
  };

  $("promptInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("btnSend").click();
    }
  });

  $("btnOpenQuantLab").onclick = () => {
    if (!state.license.is_pro) {
      openModal("licenseModal");
      return;
    }
    openModal("quantModal");
  };

  function openDeviceAlertModal(res) {
    const dc = res.device_check || {};
    state.lastAlertTarget = {
      model_name: res.model_name,
      title: res.title,
      size_gb: res.size_gb,
      repo_id: res.repo_id,
      filename: res.filename || "",
    };
    const isCritical = dc.alert_level === "unsupported";
    setText("deviceAlertHeadline", dc.headline || "Device Cannot Handle This Model");
    $("deviceAlertHeadline").style.color = isCritical ? "var(--accent-red)" : "var(--accent-amber)";

    const reasonsHtml = (dc.alerts || [res.message || "Model exceeds device limits."])
      .map((a) => `<li style="margin-bottom:6px;">${a}</li>`)
      .join("");

    $("deviceAlertBody").innerHTML = `
      <div style="font-size:13px;line-height:1.5;">
        <b>${res.title || res.model_name}</b>
        <span class="badge ${isCritical ? "badge-err" : "badge-warn"}" style="margin-left:6px;">${dc.status_label || "Warning"}</span>
      </div>
      <ul style="margin:10px 0 12px 18px;font-size:12.5px;color:#fecaca;line-height:1.45;">${reasonsHtml}</ul>
      <div class="field-grid" style="font-size:12px;background:rgba(0,0,0,0.3);padding:10px;border-radius:8px;border:1px solid var(--border-subtle);">
        <div>Hardware Ceiling: <b>${dc.total_hardware_ceiling_gb ?? "--"} GB</b><br>Live Free Safe: <b>${dc.live_safe_total_gb ?? "--"} GB</b></div>
        <div>Min (IQ2_XXS + 2K): <b>${dc.min_iq2_gb ?? "--"} GB</b><br>Free Disk: <b>${dc.disk_free_gb ?? "--"} GB</b> (req ${dc.disk_required_gb ?? "--"} GB)</div>
      </div>
      <div class="model-card-sub" style="margin-top:8px;">
        Recommended for your hardware: <b>${dc.recommended_tier || "Smaller quantized model"}</b>
      </div>`;

    const alts = res.alternatives || [];
    if (alts.length) {
      $("deviceAlertAlts").innerHTML = `
        <div class="list-header" style="margin-top:10px;">Safer Alternatives That Fit Your Device</div>
        <div style="display:flex;flex-direction:column;gap:6px;" id="deviceAltList"></div>`;
      const altList = $("deviceAltList");
      alts.forEach((alt) => {
        const row = document.createElement("div");
        row.className = "list-item";
        row.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span><b>${alt.title}</b> (${alt.quant} • ${alt.size_gb} GB)</span>
          <button class="btn btn-primary btn-sm">Download This Instead</button>
        </div>`;
        row.querySelector("button").onclick = async () => {
          closeModal("deviceAlertModal");
          const r = await api("install_catalog_model", alt.name, alt.title, alt.size_gb, alt.repo_id, "", false);
          if (r.device_alert) {
            openDeviceAlertModal(r);
          } else {
            showToast(r.message || `Started safe download: ${alt.title}`);
          }
        };
        altList.appendChild(row);
      });
    } else {
      $("deviceAlertAlts").innerHTML = "";
    }
    if ($("btnForceDownload")) {
      $("btnForceDownload").style.display = res.safety_blocked ? "none" : "inline-block";
    }
    openModal("deviceAlertModal");
  }

  $("btnForceDownload").onclick = async () => {
    const t = state.lastAlertTarget;
    closeModal("deviceAlertModal");
    if (!t) return;
    const res = await api("install_catalog_model", t.model_name, t.title, t.size_gb, t.repo_id, t.filename, true);
    showToast(res.message || "Download started (override).");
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
      $("qPreserveQuality") ? $("qPreserveQuality").checked : true,
      $("qAutoImatrix") ? $("qAutoImatrix").checked : true,
      $("qCorpusPath") ? $("qCorpusPath").value.trim() : ""
    );
    if (res.device_alert) {
      $("quantSafetyNotice").innerHTML = `<span style="color:var(--accent-red);font-weight:600;">⚠ ${res.message}</span>`;
    }
    showToast(res.message || `Started job ${res.job_id}`);
  };

  $("btnToggleApi").onclick = async () => {
    if (!state.license.is_pro) {
      openModal("licenseModal");
      return;
    }
    const status = await api("get_telemetry");
    const next = !(status.server && status.server.api_proxy_running);
    const res = await api("toggle_openai_api_server", next, 8080);
    showToast(res.message);
  };

  $("btnActivatePro").onclick = () => openModal("licenseModal");

  $("btnSubmitLicense").onclick = async () => {
    const key = $("licenseKeyInput").value.trim();
    const res = await api("activate_license_key", key);
    showToast(res.message);
    if (res.success) {
      updateLicenseUI(res.status);
      $("licenseKeyInput").value = "";
      state.catalog = await api("list_catalog_models");
      renderCatalog();
      renderInstalled(await api("list_models"));
      closeModal("licenseModal");
    }
  };

  $("btnDeactivateLicense").onclick = async () => {
    const res = await api("deactivate_license");
    updateLicenseUI(res.status);
    showToast("License deactivated.");
  };

  $("btnOpenSettings").onclick = async () => {
    const v = await api("get_vault_summary");
    const rt = v.runtime || {};
    $("vaultSummaryBox").textContent =
      `SQLite DB: ${v.db_path} (${v.db_size_kb} KB)\nModels dir: ${v.models_dir}\n` +
      `Chats: ${v.history_count} | Installed: ${v.models_count} | App RSS: ${v.app_rss_mb} MB\n` +
      `Prompt Cache: ${v.prompt_cache_mb ?? 0} MB / ${rt.prompt_cache_cap_mb ?? 512} MB cap\n` +
      `Runtime: server=${rt.llama_server_found ? "OK" : "MISSING"}, quantize=${rt.llama_quantize_found ? "OK" : "MISSING"}, imatrix=${rt.llama_imatrix_found ? "OK" : "MISSING"}`;
    openModal("settingsModal");
  };

  $("btnSaveSettings").onclick = async () => {
    const n_ctx = parseInt($("setCtx").value, 10);
    const tensor_split = $("setTensorSplit").value.trim();
    const kv_quality_mode = $("setKvQualityMode") ? $("setKvQualityMode").value : "balanced";
    const speculative_mode = $("setSpeculativeMode") ? $("setSpeculativeMode").value : "auto";
    await api("save_ui_settings", { n_ctx, tensor_split, kv_quality_mode, speculative_mode });
    $("ctxSelect").value = String(n_ctx);
    closeModal("settingsModal");
    showToast("Settings saved to SQLite.");
  };

  $("btnClearHistory").onclick = async () => {
    await api("clear_chat_history");
    renderHistory([]);
    showToast("Chat history cleared.");
  };

  if ($("btnClearPromptCache")) {
    $("btnClearPromptCache").onclick = async () => {
      const res = await api("clear_prompt_cache");
      showToast(`Prompt cache cleared (${res.removed || 0} files removed).`);
      $("btnOpenSettings").click();
    };
  }

  if ($("btnViewTerms")) {
    $("btnViewTerms").onclick = () => {
      closeModal("settingsModal");
      openModal("termsModal");
    };
  }

  if ($("btnAcceptTerms")) {
    $("btnAcceptTerms").onclick = async () => {
      try {
        await api("save_ui_settings", { terms_accepted_v1: true });
      } catch (_) {}
      closeModal("termsModal");
      showToast("Terms & safety notice accepted.");
    };
  }

  window.addEventListener("pywebviewready", bootstrap);
  // Fallback if opened directly in a browser for layout preview
  setTimeout(() => {
    if (!hasApi()) bootstrap();
  }, 300);
})();
