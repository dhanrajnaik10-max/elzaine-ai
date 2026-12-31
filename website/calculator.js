(() => {
  "use strict";

  const VRAM_HEADROOM_GB = 0.75;
  const RAM_HEADROOM_GB = 2.5;
  const COMPUTE_BUFFER_GB = 1.5;
  const DISK_HEADROOM_GB = 2.0;
  const BYTES_PER_GB = 1024 ** 3;
  const FREE_MAX_PARAM_B = 9.5;

  const KV_BYTES_PER_ELEM = {
    f16: 2.0,
    q8_0: 1.0625,
    q4_0: 0.5625,
  };

  const QUANT_SPECS = [
    { name: "Q4_K_M", gbPerB: 0.58, note: "Best balance (~4-bit)" },
    { name: "IQ4_XS", gbPerB: 0.53, note: "Compact 4-bit imatrix" },
    { name: "IQ3_M", gbPerB: 0.42, note: "3-bit dynamic imatrix" },
    { name: "IQ3_XS", gbPerB: 0.38, note: "Tight 3-bit imatrix" },
    { name: "IQ2_M", gbPerB: 0.32, note: "2-bit squeeze imatrix" },
    { name: "IQ2_XXS", gbPerB: 0.25, note: "Extreme 2-bit floor" },
  ];

  const STORAGE_PROFILES = {
    nvme_gen4: { label: "NVMe Gen4 SSD", bwGbps: 5.0 },
    nvme_gen3: { label: "NVMe Gen3 SSD", bwGbps: 2.8 },
    sata_ssd: { label: "SATA SSD", bwGbps: 0.5 },
    hdd: { label: "HDD (7200 RPM)", bwGbps: 0.14 },
  };

  const MODELS = [
    { id: "smollm2-1.7b", name: "SmolLM2 1.7B", paramB: 1.7, layers: 24, kvHeads: 4, headDim: 64, isMoe: false, activeFrac: 1.0, role: "School & ultra-light tasks" },
    { id: "llama32-3b", name: "Llama 3.2 3B", paramB: 3.2, layers: 28, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Daily homework & summaries" },
    { id: "qwen25-coder-7b", name: "Qwen 2.5 Coder 7B", paramB: 7.6, layers: 28, kvHeads: 4, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Coding, DSA & scripts" },
    { id: "llama31-8b", name: "Llama 3.1 8B", paramB: 8.0, layers: 32, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "All-rounder chat & reasoning" },
    { id: "mistral-nemo-12b", name: "Mistral Nemo 12B", paramB: 12.2, layers: 40, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Long-context research & docs" },
    { id: "ds-coder-v2-lite", name: "DeepSeek-Coder-V2 Lite (16B MoE)", paramB: 16.0, layers: 27, kvHeads: 8, headDim: 128, isMoe: true, activeFrac: 0.22, role: "RTL, Verilog & systems coding" },
    { id: "mistral-small-24b", name: "Mistral Small 24B (2501)", paramB: 24.0, layers: 40, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "High-precision enterprise Dense" },
    { id: "qwen3-30b-a3b", name: "Qwen3 30B-A3B (MoE)", paramB: 30.0, layers: 48, kvHeads: 4, headDim: 128, isMoe: true, activeFrac: 0.16, role: "Fast sparse reasoning (3B active)" },
    { id: "qwen25-32b", name: "Qwen 2.5 32B (Dense)", paramB: 32.0, layers: 64, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Deep architecture & math" },
    { id: "mixtral-8x7b", name: "Mixtral 8x7B (47B MoE)", paramB: 47.0, layers: 32, kvHeads: 8, headDim: 128, isMoe: true, activeFrac: 0.26, role: "Flagship sparse MoE assistant" },
    { id: "llama33-70b", name: "Llama 3.3 70B (Dense)", paramB: 70.0, layers: 80, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Frontier-grade offline reasoning" },
    { id: "mixtral-8x22b", name: "Mixtral 8x22B (141B MoE)", paramB: 141.0, layers: 56, kvHeads: 8, headDim: 128, isMoe: true, activeFrac: 0.28, role: "Heavy sparse workstation MoE" },
    { id: "llama31-405b", name: "Llama 3.1 405B (Dense)", paramB: 405.0, layers: 126, kvHeads: 8, headDim: 128, isMoe: false, activeFrac: 1.0, role: "Extreme SSD-stream showcase" },
  ];

  const RAM_OPTIONS = [8, 16, 32, 64, 128, 256];
  const VRAM_OPTIONS = [0, 4, 6, 8, 12, 16, 24, 48, 80];
  const CTX_OPTIONS = [2048, 4096, 8192, 16384];
  const KV_OPTIONS = ["q8_0", "q4_0", "f16"];

  const state = {
    ramGb: 16,
    vramGb: 8,
    storage: "nvme_gen3",
    ctx: 4096,
    kv: "q8_0",
    selectedModelId: "mistral-small-24b",
  };

  function calcKvGb(model, ctx, kvType) {
    const bpe = KV_BYTES_PER_ELEM[kvType] || 1.0625;
    const bytes = model.layers * 2 * model.kvHeads * model.headDim * bpe * ctx;
    return bytes / BYTES_PER_GB;
  }

  function estimateGpuBandwidthGbps(vramGb) {
    if (vramGb <= 0) return 0;
    if (vramGb <= 4) return 140;
    if (vramGb <= 8) return 260;
    if (vramGb <= 12) return 380;
    if (vramGb <= 16) return 520;
    if (vramGb <= 24) return 820;
    if (vramGb <= 48) return 1100;
    return 1800;
  }

  function estimateRamBandwidthGbps(ramGb) {
    // Conservative DDR4/DDR5 laptop/workstation bandwidth estimate
    if (ramGb <= 16) return 36;
    if (ramGb <= 64) return 52;
    return 75;
  }

  function formatDuration(sec) {
    if (sec < 60) return `${sec.toFixed(sec < 10 ? 1 : 0)}s`;
    const mins = sec / 60;
    if (mins < 60) return `${mins.toFixed(1)} min`;
    return `${(mins / 60).toFixed(1)} hr`;
  }

  function evaluateModel(model) {
    const safeVram = Math.max(0, state.vramGb - VRAM_HEADROOM_GB);
    const safeRam = Math.max(0, state.ramGb - RAM_HEADROOM_GB);
    const totalSafe = safeVram + safeRam;
    const stor = STORAGE_PROFILES[state.storage];

    let effectiveKv = state.kv;
    let effectiveCtx = state.ctx;
    let kvGb = calcKvGb(model, effectiveCtx, effectiveKv);

    // Choose best quant fitting in totalSafe after KV + compute buffer
    const budgetForWeights = Math.max(0.25, totalSafe - COMPUTE_BUFFER_GB - kvGb);
    let chosenQuant = QUANT_SPECS[QUANT_SPECS.length - 1];
    let fitsInMemory = false;

    for (const q of QUANT_SPECS) {
      const wGb = model.paramB * q.gbPerB;
      if (wGb <= budgetForWeights) {
        chosenQuant = q;
        fitsInMemory = true;
        break;
      }
    }

    // Try stepping down KV to q4_0 & ctx to 2048 if it rescues the fit
    let autoCompressed = false;
    if (!fitsInMemory) {
      const minKvGb = calcKvGb(model, 2048, "q4_0");
      const rescuedBudget = Math.max(0.25, totalSafe - COMPUTE_BUFFER_GB - minKvGb);
      for (const q of QUANT_SPECS) {
        if (model.paramB * q.gbPerB <= rescuedBudget) {
          chosenQuant = q;
          effectiveKv = "q4_0";
          effectiveCtx = 2048;
          kvGb = minKvGb;
          fitsInMemory = true;
          autoCompressed = true;
          break;
        }
      }
    }

    const weightGb = model.paramB * chosenQuant.gbPerB;
    const requiredGb = weightGb + kvGb + COMPUTE_BUFFER_GB;
    const diskReqGb = weightGb + DISK_HEADROOM_GB;
    const singleLayerGb = weightGb / model.layers;
    const peakStreamRamGb = singleLayerGb * 2.0 + 0.7;

    let mode = "";
    let statusClass = "";
    let statusLabel = "";
    let offloadMode = "";
    let flags = [];
    let speedText = "";
    let secPerToken = 0;
    let tokPerSec = 0;

    const gpuAvailForWeights = Math.max(0, safeVram - kvGb - COMPUTE_BUFFER_GB);
    const gpuBw = estimateGpuBandwidthGbps(state.vramGb);
    const ramBw = estimateRamBandwidthGbps(state.ramGb);
    const activeWeightGb = weightGb * (model.isMoe ? model.activeFrac : 1.0);

    if (fitsInMemory) {
      const margin = totalSafe - requiredGb;
      if (safeVram > 0 && weightGb <= gpuAvailForWeights) {
        mode = "In-Memory (Full GPU)";
        statusClass = margin >= 2.0 ? "tag-ok" : "tag-warn";
        statusLabel = margin >= 2.0 ? "Compatible — Fast" : "Tight Fit";
        offloadMode = `Full GPU (-ngl ${model.layers})`;
        flags = ["--flash-attn on", `--cache-type-k ${effectiveKv}`, `--cache-type-v ${effectiveKv}`, `--ctx-size ${effectiveCtx}`, "--mmap", `-ngl ${model.layers}`];
        // Realistic single-stream decode ~65% memory BW efficiency
        tokPerSec = Math.max(4, Math.min(120, (gpuBw * 0.6) / Math.max(0.5, activeWeightGb)));
        secPerToken = 1 / tokPerSec;
        speedText = `~${tokPerSec.toFixed(tokPerSec >= 20 ? 0 : 1)} tok/s (Fast)`;
      } else if (model.isMoe) {
        const attnGb = weightGb * 0.18;
        const expertPerLayer = (weightGb - attnGb) / model.layers;
        const gpuExpertLayers = Math.min(model.layers, Math.max(0, Math.floor(Math.max(0, gpuAvailForWeights - attnGb) / Math.max(0.01, expertPerLayer))));
        const cpuMoe = Math.max(0, model.layers - gpuExpertLayers);
        mode = "MoE / Quant Hybrid";
        statusClass = "tag-warn";
        statusLabel = autoCompressed ? "Hybrid (Auto-Compressed)" : "Hybrid MoE";
        offloadMode = safeVram > 0 ? `MoE Split (-ngl 99 --n-cpu-moe ${cpuMoe})` : "CPU-Only MoE (-ngl 0)";
        flags = ["--flash-attn on", `--cache-type-k ${effectiveKv}`, `--cache-type-v ${effectiveKv}`, `--ctx-size ${effectiveCtx}`, "--mmap", safeVram > 0 ? `-ngl 99 --n-cpu-moe ${cpuMoe}` : "-ngl 0"];
        const cpuFrac = cpuMoe / model.layers;
        const readTimeSec = (activeWeightGb * (1 - cpuFrac)) / Math.max(100, gpuBw * 0.55) + (activeWeightGb * cpuFrac) / Math.max(15, ramBw * 0.65);
        secPerToken = Math.max(0.025, readTimeSec * 1.15);
        tokPerSec = 1 / secPerToken;
        speedText = tokPerSec >= 1 ? `~${tokPerSec.toFixed(1)} tok/s (Moderate)` : `~${secPerToken.toFixed(1)}s/tok`;
      } else {
        const perLayerGb = weightGb / model.layers;
        const ngl = safeVram > 0 ? Math.min(model.layers, Math.max(0, Math.floor(gpuAvailForWeights / Math.max(0.01, perLayerGb)))) : 0;
        mode = ngl > 0 ? "Dense Hybrid (GPU+RAM)" : "In-Memory (CPU RAM)";
        statusClass = margin >= 1.5 ? "tag-warn" : "tag-warn";
        statusLabel = autoCompressed ? "Hybrid (Auto-Compressed)" : (ngl > 0 ? "Hybrid Offload" : "CPU RAM Only");
        offloadMode = ngl > 0 ? `Dense Split (-ngl ${ngl}/${model.layers})` : "CPU-Only (-ngl 0)";
        flags = ["--flash-attn on", `--cache-type-k ${effectiveKv}`, `--cache-type-v ${effectiveKv}`, `--ctx-size ${effectiveCtx}`, "--mmap", `-ngl ${ngl}`];
        const gpuFrac = ngl / model.layers;
        const readTimeSec = (weightGb * gpuFrac) / Math.max(100, gpuBw * 0.55) + (weightGb * (1 - gpuFrac)) / Math.max(15, ramBw * 0.65);
        secPerToken = Math.max(0.04, readTimeSec * 1.15);
        tokPerSec = 1 / secPerToken;
        speedText = tokPerSec >= 1 ? `~${tokPerSec.toFixed(1)} tok/s` : `~${secPerToken.toFixed(1)}s/tok`;
      }
    } else {
      // Town -> Neighborhood SSD Streaming Mode
      effectiveCtx = 2048;
      effectiveKv = "q4_0";
      kvGb = calcKvGb(model, 2048, "q4_0");
      mode = "SSD Stream Mode (Ultra)";
      const streamFits = peakStreamRamGb <= totalSafe;
      statusClass = streamFits ? "tag-stream" : "tag-err";
      statusLabel = streamFits ? "SSD Stream Mode" : "Single Layer > RAM";
      offloadMode = "Demand-Paged SSD (--no-warmup / .elzpack)";
      flags = ["--flash-attn on", "--cache-type-k q4_0", "--cache-type-v q4_0", "--ctx-size 2048", "--mmap", "--batch-size 128", "--ubatch-size 64", "--no-warmup", safeVram > 0 ? `-ngl ${Math.max(0, Math.floor(gpuAvailForWeights / Math.max(0.01, singleLayerGb)))}` : "-ngl 0"];
      const effReadGb = weightGb * (model.isMoe ? model.activeFrac : 1.0);
      secPerToken = (effReadGb / stor.bwGbps) * 1.15;
      tokPerSec = 1 / Math.max(0.01, secPerToken);
      speedText = `~${secPerToken.toFixed(secPerToken >= 10 ? 0 : 1)}s/tok (${(60 / secPerToken).toFixed(1)} tok/min)`;
    }

    const f16KvGb = calcKvGb(model, state.ctx, "f16");
    const freeReqUnoptGb = weightGb + f16KvGb + COMPUTE_BUFFER_GB;
    const freeFitsUnopt = freeReqUnoptGb <= totalSafe;
    const proRequired = !freeFitsUnopt;
    const fp16Locked = state.ramGb <= 16 && model.paramB > 14.0;
    const reply250Sec = secPerToken * 250;

    // Collect honest real-world constraints
    const constraints = [];
    if (fp16Locked) {
      constraints.push(`16 GB RAM Safety Lock: Local FP16→GGUF conversion disabled for ${model.paramB}B (prevents SSD thrashing/OOM). Use pre-quantized GGUF.`);
    }
    if (!fitsInMemory) {
      constraints.push(`Full ${weightGb.toFixed(1)} GB weights exceed your ${totalSafe.toFixed(1)} GB safe ceiling — streams 1–2 layers (~${peakStreamRamGb.toFixed(1)} GB peak RAM) from ${stor.label}.`);
      constraints.push(`Latency warning: A 250-token reply takes ~${formatDuration(reply250Sec)} on ${stor.label} (${stor.bwGbps} GB/s). Best for overnight/deep offline jobs.`);
      if (state.storage === "sata_ssd" || state.storage === "hdd") {
        constraints.push(`Storage bottleneck: Upgrading to NVMe Gen3/Gen4 speeds up SSD streaming by ${((2.8) / stor.bwGbps).toFixed(1)}–${((5.0) / stor.bwGbps).toFixed(1)}×.`);
      }
    } else if (autoCompressed) {
      constraints.push(`Auto-compressed context from ${state.ctx / 1024}K→2K and KV cache to q4_0 to fit inside ${totalSafe.toFixed(1)} GB safe memory.`);
    }
    if (model.paramB > 30 && state.ramGb <= 16 && fitsInMemory) {
      constraints.push(`Extreme 2-bit quant (${chosenQuant.name}): noticeable quality drop vs 4-bit; imatrix/dynamic quant strongly recommended.`);
    }
    if (state.vramGb === 0) {
      constraints.push(`No dedicated GPU VRAM: all matrix math runs on CPU + system RAM (expect slower prompt processing).`);
    }
    if (!freeFitsUnopt) {
      constraints.push(`Unoptimized Free mode (f16 KV) needs ~${freeReqUnoptGb.toFixed(1)} GB vs ${totalSafe.toFixed(1)} GB safe free — requires Pro RAM/KV optimization or a smaller model.`);
    }
    if (state.ramGb <= 16) {
      constraints.push(`--mlock is forcefully disabled on ≤16 GB RAM machines so the OS stays responsive.`);
    }
    constraints.push(`Requires ~${diskReqGb.toFixed(1)} GB free disk (${weightGb.toFixed(1)} GB model + 2.0 GB OS buffer).`);

    // What Basic (Free) vs Premium (Pro) actually do for this model + hardware
    const basicSummary = freeFitsUnopt
      ? `Runs natively on Free (no 9B cap!) using unoptimized f16 KV (~${freeReqUnoptGb.toFixed(1)} GB). No KV compression, MoE offloading, SSD streaming, Quant Lab, or local API.`
      : `Download allowed, but blocked from running unoptimized (needs ~${freeReqUnoptGb.toFixed(1)} GB with f16 KV vs ${totalSafe.toFixed(1)} GB safe). Upgrade to Pro for RAM optimization.`;

    const proSummary = !fitsInMemory
      ? `Unlocks ${model.paramB}B SSD Layer Stream Mode (--no-warmup / .elzpack sharder), q4_0 KV compression, Quant Lab, Speculative Decoding, Prompt Cache, and OpenAI-compatible API.`
      : model.isMoe
        ? `Unlocks ${model.paramB}B surgical MoE offloading (--n-cpu-moe / -ot), q8_0/q4_0 KV ladder, Quant Lab, Dual-GPU split, and local OpenAI API.`
        : `Unlocks KV/RAM compression (q4_0 & q8_0/q4_0), mixed-precision Quant Lab, Speculative Decoding, Prompt Cache, Dual-GPU split, and local OpenAI API.`;

    return {
      model,
      safeVram,
      safeRam,
      totalSafe,
      quant: chosenQuant,
      weightGb,
      kvType: effectiveKv,
      ctx: effectiveCtx,
      kvGb,
      requiredGb,
      diskReqGb,
      singleLayerGb,
      peakStreamRamGb,
      fitsInMemory,
      autoCompressed,
      mode,
      statusClass,
      statusLabel,
      offloadMode,
      flags,
      speedText,
      secPerToken,
      tokPerSec,
      reply250Sec,
      proRequired,
      fp16Locked,
      constraints,
      basicSummary,
      proSummary,
    };
  }

  function maxDenseInMemoryLabel(totalSafeGb) {
    const usable = Math.max(0.5, totalSafeGb - COMPUTE_BUFFER_GB - 0.35);
    const maxB = usable / 0.58;
    if (maxB >= 400) return "Up to ~405B (Q4_K_M)";
    if (maxB >= 120) return `Up to ~${Math.floor(maxB)}B (Q4_K_M)`;
    if (maxB >= 70) return `Up to ~${Math.floor(maxB)}B (Q4_K_M)`;
    return `Up to ~${Math.max(1, Math.floor(maxB))}B (Q4_K_M)`;
  }

  function maxHybridLabel(totalSafeGb) {
    const usable = Math.max(0.5, totalSafeGb - COMPUTE_BUFFER_GB - 0.25);
    const maxB = usable / 0.25;
    if (maxB >= 405) return "Up to 405B+ (IQ2–IQ3 / MoE)";
    if (maxB >= 141) return `Up to ~${Math.min(405, Math.floor(maxB))}B (IQ2/IQ3 + MoE)`;
    return `Up to ~${Math.max(3, Math.floor(maxB))}B (IQ2/IQ3 + --n-cpu-moe)`;
  }

  function renderButtons(containerId, values, activeVal, formatter, onPick) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = "";
    values.forEach((v) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `calc-chip${v === activeVal ? " active" : ""}`;
      btn.textContent = formatter(v);
      btn.onclick = () => {
        onPick(v);
        renderAll();
      };
      el.appendChild(btn);
    });
  }

  function renderModeTable(safeVram, safeRam, totalSafe) {
    const stor = STORAGE_PROFILES[state.storage];
    const gpuUsable = Math.max(0, safeVram - COMPUTE_BUFFER_GB - 0.35);
    const gpuMaxB = Math.floor(gpuUsable / 0.58);
    const inMemTotalMaxB = Math.max(1, Math.floor((totalSafe - COMPUTE_BUFFER_GB - 0.35) / 0.58));
    const hybridMaxB = Math.max(3, Math.floor((totalSafe - COMPUTE_BUFFER_GB - 0.25) / 0.25));
    const ssd70Sec = ((70 * 0.58) / stor.bwGbps) * 1.15;
    const ssd141Sec = ((141 * 0.32 * 0.28) / stor.bwGbps) * 1.15;

    const fastModelLabel = state.vramGb <= 0
      ? `Up to ~${inMemTotalMaxB}B (Q4_K_M — CPU RAM only)`
      : gpuMaxB >= 1
        ? `Up to ~${gpuMaxB}B (Q4_K_M in VRAM)`
        : `Up to ~${Math.max(1, Math.floor(gpuUsable / 0.42))}B (IQ3_M in VRAM)`;

    const fastRamLabel = state.vramGb <= 0
      ? `~${Math.min(totalSafe, Math.max(1.8, inMemTotalMaxB * 0.58 + 1.8)).toFixed(1)} GB RAM`
      : `~${Math.min(state.vramGb, Math.max(1.8, Math.max(1, gpuMaxB) * 0.58 + 1.8)).toFixed(1)} GB VRAM`;

    const fastSpeed = state.vramGb >= 16
      ? "Fast (~25–90 tok/s)"
      : state.vramGb >= 8
        ? "Fast (~15–45 tok/s)"
        : state.vramGb > 0
          ? "Good (~8–20 tok/s)"
          : "CPU-bound (~3–10 tok/s)";

    const hybridSpeed = state.vramGb >= 24 && totalSafe <= 64
      ? "Moderate–Fast (~8–24 tok/s)"
      : state.ramGb >= 64
        ? "Moderate (~2–14 tok/s, DDR BW-bound)"
        : "Moderate (~2–8 tok/s)";

    const tbody = document.getElementById("modeScaleBody");
    if (!tbody) return;
    tbody.innerHTML = `
      <tr>
        <td><b>In-Memory (Fast)</b></td>
        <td>${fastModelLabel}</td>
        <td>${fastRamLabel}</td>
        <td>${fastSpeed}</td>
        <td><span class="tag tag-free">Free (F16, No Opt)</span> <span class="tag tag-pro">Pro (Opt)</span></td>
      </tr>
      <tr>
        <td><b>MoE / Quant Hybrid</b></td>
        <td>Up to ~${Math.min(405, inMemTotalMaxB)}B (Q4) / ~${Math.min(405, hybridMaxB)}B (IQ2–IQ3 + MoE)</td>
        <td>~${Math.min(totalSafe, Math.max(2.5, hybridMaxB * 0.25 + 1.7)).toFixed(1)} GB combined</td>
        <td>${hybridSpeed}</td>
        <td><span class="tag tag-pro">Pro</span></td>
      </tr>
      <tr>
        <td><b>SSD Stream Mode (Ultra)</b></td>
        <td>70B–405B+ (demand-paged / <code>.elzpack</code>)</td>
        <td>~1.7–5.5 GB (only 2 layers resident)</td>
        <td>Slow (~${ssd141Sec.toFixed(1)}s/tok MoE 141B • ~${ssd70Sec.toFixed(0)}s/tok Dense 70B on ${stor.label})</td>
        <td><span class="tag tag-pro">Pro</span></td>
      </tr>`;

    const headSpec = document.getElementById("calcSpecTitle");
    if (headSpec) {
      headSpec.textContent = `${state.vramGb} GB VRAM + ${state.ramGb} GB RAM`;
    }
    const strip = document.getElementById("calcBudgetStrip");
    if (strip) {
      strip.innerHTML = `
        <span class="budget-pill">Safe VRAM: <b>${safeVram.toFixed(2)} GB</b></span>
        <span class="budget-pill">Safe RAM: <b>${safeRam.toFixed(1)} GB</b></span>
        <span class="budget-pill">Total Safe Ceiling: <b>${totalSafe.toFixed(1)} GB</b></span>
        <span class="budget-pill">Storage: <b>${stor.label} (${stor.bwGbps} GB/s)</b></span>
        <span class="budget-pill ${state.ramGb <= 16 ? "pill-warn" : "pill-ok"}">${state.ramGb <= 16 ? "FP16 Safety Lock: ON" : "FP16 Conversion: Unlocked"}</span>`;
    }
  }

  function renderDiagnosticCard(ev) {
    const card = document.getElementById("modelDiagCard");
    if (!card) return;

    const memDenom = Math.max(ev.totalSafe, ev.requiredGb, 1);
    const wPct = Math.min(100, (ev.weightGb / memDenom) * 100);
    const kvPct = Math.min(100 - wPct, (ev.kvGb / memDenom) * 100);
    const cPct = Math.min(100 - wPct - kvPct, (COMPUTE_BUFFER_GB / memDenom) * 100);
    const ceilPct = Math.min(100, (ev.totalSafe / memDenom) * 100);

    const constraintsHtml = ev.constraints.map((c) => `<li>${c}</li>`).join("");

    card.innerHTML = `
      <div class="diag-head">
        <div>
          <div class="diag-title">${ev.model.name} <span class="badge-mini">${ev.model.isMoe ? "MoE" : "Dense"} • ${ev.model.paramB}B</span></div>
          <div class="diag-sub">${ev.model.role} • ${ev.model.layers} layers • ${ev.model.kvHeads} KV heads</div>
        </div>
        <div class="diag-badges">
          <span class="tag ${ev.statusClass}">${ev.statusLabel}</span>
          <span class="tag ${ev.proRequired ? "tag-pro" : "tag-free"}">${ev.proRequired ? "Pro Required" : "Works on Free"}</span>
        </div>
      </div>

      <div class="diag-metrics">
        <div class="metric-box"><span>Execution Mode</span><b>${ev.mode}</b></div>
        <div class="metric-box"><span>Best Quant</span><b>${ev.quant.name}</b><small>${ev.weightGb.toFixed(1)} GB weights</small></div>
        <div class="metric-box"><span>Peak Memory</span><b>${ev.fitsInMemory ? `${ev.requiredGb.toFixed(1)} GB` : `~${ev.peakStreamRamGb.toFixed(1)} GB (SSD stream)`}</b><small>KV ${ev.kvType} (${ev.ctx / 1024}K): ${ev.kvGb.toFixed(2)} GB</small></div>
        <div class="metric-box"><span>Est. Speed / 250-tok Reply</span><b>${ev.speedText}</b><small>~${formatDuration(ev.reply250Sec)} for 250 tokens</small></div>
      </div>

      <div class="mem-bar-wrap">
        <div class="mem-bar-label">
          <span>Memory Footprint vs. Your Safe Ceiling (${ev.totalSafe.toFixed(1)} GB)</span>
          <span>${ev.fitsInMemory ? `${Math.max(0, ev.totalSafe - ev.requiredGb).toFixed(1)} GB headroom` : `Short by ${(ev.requiredGb - ev.totalSafe).toFixed(1)} GB → streams from SSD`}</span>
        </div>
        <div class="mem-bar">
          <div class="mem-seg seg-w" style="width:${wPct}%" title="Weights: ${ev.weightGb.toFixed(1)} GB"></div>
          <div class="mem-seg seg-kv" style="width:${kvPct}%" title="KV Cache: ${ev.kvGb.toFixed(2)} GB"></div>
          <div class="mem-seg seg-c" style="width:${cPct}%" title="Compute Buffer: ${COMPUTE_BUFFER_GB} GB"></div>
          <div class="mem-marker" style="left:${ceilPct}%" title="Safe RAM+VRAM Ceiling: ${ev.totalSafe.toFixed(1)} GB"></div>
        </div>
        <div class="mem-legend">
          <span><i class="dot dot-w"></i> Weights (${ev.weightGb.toFixed(1)} GB)</span>
          <span><i class="dot dot-kv"></i> KV (${ev.kvGb.toFixed(2)} GB)</span>
          <span><i class="dot dot-c"></i> Compute (1.5 GB)</span>
          <span><i class="dot dot-m"></i> Safe Ceiling (${ev.totalSafe.toFixed(1)} GB)</span>
        </div>
      </div>

      <div class="flags-box">
        <div class="flags-label">Exact Engine Flags Preview</div>
        <code>llama-server -m ${ev.model.id}-${ev.quant.name}.gguf ${ev.flags.join(" ")}</code>
      </div>

      <div class="diag-split">
        <div class="plan-box plan-basic">
          <div class="plan-box-head"><span class="tag tag-free">Elzaine Basic (Free)</span></div>
          <p>${ev.basicSummary}</p>
        </div>
        <div class="plan-box plan-pro">
          <div class="plan-box-head"><span class="tag tag-pro">Elzaine Premium (Pro)</span></div>
          <p>${ev.proSummary}</p>
          <a href="#pricing" class="link" style="display:inline-block;margin-top:8px;font-size:12px;">See full Basic vs Pro table →</a>
        </div>
      </div>

      <div class="constraints-box">
        <div class="flags-label">Real Hardware Constraints &amp; Wait-Time Notes</div>
        <ul>${constraintsHtml}</ul>
      </div>`;
  }

  function renderAllModelsMatrix() {
    const tbody = document.getElementById("allModelsMatrixBody");
    if (!tbody) return;
    tbody.innerHTML = "";
    MODELS.forEach((m) => {
      const ev = evaluateModel(m);
      const tr = document.createElement("tr");
      tr.className = `matrix-row${m.id === state.selectedModelId ? " selected" : ""}`;
      tr.onclick = () => {
        state.selectedModelId = m.id;
        renderAll();
      };
      tr.innerHTML = `
        <td><b>${m.name}</b><div class="cell-sub">${m.isMoe ? "MoE" : "Dense"} • ${m.paramB}B</div></td>
        <td><code>${ev.quant.name}</code><div class="cell-sub">${ev.weightGb.toFixed(1)} GB</div></td>
        <td>${ev.fitsInMemory ? `${ev.requiredGb.toFixed(1)} GB` : `~${ev.peakStreamRamGb.toFixed(1)} GB`}<div class="cell-sub">${ev.fitsInMemory ? "in RAM/VRAM" : "SSD stream"}</div></td>
        <td>${ev.speedText}<div class="cell-sub">${formatDuration(ev.reply250Sec)} / 250 tok</div></td>
        <td><span class="tag ${ev.statusClass}">${ev.statusLabel}</span></td>
        <td><span class="tag ${ev.proRequired ? "tag-pro" : "tag-free"}">${ev.proRequired ? "Pro" : "Free"}</span></td>`;
      tbody.appendChild(tr);
    });
  }

  function renderModelPicker() {
    const sel = document.getElementById("modelDropdown");
    if (!sel) return;
    if (sel.options.length !== MODELS.length) {
      sel.innerHTML = "";
      MODELS.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} (${m.paramB}B ${m.isMoe ? "MoE" : "Dense"})`;
        sel.appendChild(opt);
      });
      sel.onchange = () => {
        state.selectedModelId = sel.value;
        renderAll();
      };
    }
    sel.value = state.selectedModelId;
  }

  function renderAll() {
    renderButtons("ramButtons", RAM_OPTIONS, state.ramGb, (v) => `${v} GB`, (v) => (state.ramGb = v));
    renderButtons("vramButtons", VRAM_OPTIONS, state.vramGb, (v) => (v === 0 ? "0 GB (CPU)" : `${v} GB`), (v) => (state.vramGb = v));
    renderButtons("storageButtons", Object.keys(STORAGE_PROFILES), state.storage, (k) => STORAGE_PROFILES[k].label.replace(" SSD", ""), (k) => (state.storage = k));
    renderButtons("ctxButtons", CTX_OPTIONS, state.ctx, (v) => `${v / 1024}K`, (v) => (state.ctx = v));
    renderButtons("kvButtons", KV_OPTIONS, state.kv, (k) => (k === "q4_0" ? "q4_0 (Pro)" : k), (k) => (state.kv = k));

    const safeVram = Math.max(0, state.vramGb - VRAM_HEADROOM_GB);
    const safeRam = Math.max(0, state.ramGb - RAM_HEADROOM_GB);
    renderModeTable(safeVram, safeRam, safeVram + safeRam);
    renderModelPicker();

    const selectedModel = MODELS.find((m) => m.id === state.selectedModelId) || MODELS[0];
    renderDiagnosticCard(evaluateModel(selectedModel));
    renderAllModelsMatrix();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderAll);
  } else {
    renderAll();
  }
})();
