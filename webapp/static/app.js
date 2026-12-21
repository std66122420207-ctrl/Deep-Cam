/* Deep-Live-Cam Web — frontend controller (vanilla JS, no dependencies) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const el = {
    enginePill: $("enginePill"), engineText: $("engineText"),
    stageWrap: $("stageWrap"), stageCanvas: $("stageCanvas"), stageEmpty: $("stageEmpty"),
    emptyTitle: $("emptyTitle"), emptyText: $("emptyText"), stageChips: $("stageChips"),
    chipFace: $("chipFace"), chipPreset: $("chipPreset"), chipSync: $("chipSync"),
    stageNotice: $("stageNotice"), noticeSpinner: $("noticeSpinner"), noticeText: $("noticeText"),
    statBar: $("statBar"), stFps: $("stFps"), stLat: $("stLat"), stLatLabel: $("stLatLabel"),
    stProc: $("stProc"), stRes: $("stRes"), stSwap: $("stSwap"),
    btnStart: $("btnStart"), btnStartLabel: $("btnStartLabel"), btnPause: $("btnPause"),
    btnPauseLabel: $("btnPauseLabel"), btnMirror: $("btnMirror"), btnSnap: $("btnSnap"), btnFull: $("btnFull"),
    modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
    modeDesc: $("modeDesc"), camRow: $("camRow"), camSelect: $("camSelect"),
    btnScanCam: $("btnScanCam"), camHint: $("camHint"),
    presetPills: $("presetPills"), presetHint: $("presetHint"),
    sourceThumb: $("sourceThumb"), sourceName: $("sourceName"), sourceDesc: $("sourceDesc"),
    sourceScore: $("sourceScore"), btnUpload: $("btnUpload"), fileInput: $("fileInput"),
    btnCaptureSource: $("btnCaptureSource"), btnClearSource: $("btnClearSource"),
    sampleGrid: $("sampleGrid"), sourceBusy: $("sourceBusy"),
    phoneCard: $("phoneCard"), qrWrap: $("qrWrap"), phoneUrl: $("phoneUrl"), btnCopyUrl: $("btnCopyUrl"),
    detState: $("detState"), detProvider: $("detProvider"), detMode: $("detMode"),
    detDet: $("detDet"), detTrack: $("detTrack"), detSwapAge: $("detSwapAge"), detBytes: $("detBytes"),
    detNote: $("detNote"),
    toast: $("toast"), video: $("video"), sendCanvas: $("sendCanvas"),
  };

  const DEFAULT_EMPTY_TITLE = "ยังไม่เริ่มกล้อง";
  const DEFAULT_EMPTY_HTML = "เลือกกล้องและใบหน้าต้นทาง แล้วกด <b>เริ่ม</b> เพื่อสลับหน้าแบบเรียลไทม์";
  const EMPTY_THUMB_SVG = '<svg viewBox="0 0 48 48" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="18" r="8"/><path d="M9 41c2.5-8 8.3-12 15-12s12.5 4 15 12"/></svg>';
  const ICON_PLAY = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>';
  const ICON_STOP = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg>';
  const ICON_PAUSE = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';

  const PRESET_FALLBACK = {
    auto: { id: "auto", label: "อัตโนมัติ", hint: "30 fps · 640p", fps: 30, width: 640, quality: 65 },
  };
  const MODE_DESC = {
    browser: "ใช้กล้องของอุปกรณ์ที่เปิดหน้านี้ (มือถือหรือโน้ตบุ๊ก)",
    server: "ใช้กล้องที่ต่อกับคอมพิวเตอร์โดยตรง (USB หรือ Iriun) หน่วงต่ำกว่า",
  };
  const PROVIDER_SHORT = {
    DmlExecutionProvider: "DirectML",
    CUDAExecutionProvider: "CUDA",
    CPUExecutionProvider: "CPU",
    CoreMLExecutionProvider: "CoreML",
    OpenVINOExecutionProvider: "OpenVINO",
  };

  function storeGet(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch (_) { return fallback; }
  }
  function storeSet(key, value) {
    try { localStorage.setItem(key, String(value)); } catch (_) { /* private mode */ }
  }
  function safeJson(text) {
    try { return JSON.parse(text); } catch (_) { return null; }
  }
  function providerShort(name) {
    return PROVIDER_SHORT[name] || String(name || "—").replace("ExecutionProvider", "");
  }
  function wsUrl(path) {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    return proto + "//" + location.host + path;
  }

  const state = {
    info: null, ready: false,
    preset: storeGet("dlc.preset", "auto"),
    mode: storeGet("dlc.mode", "browser"),
    mirror: storeGet("dlc.mirror", "1") !== "0",
    running: false, connecting: false, paused: false, autoPaused: false, stopping: false,
    ws: null, wsKind: null, stream: null,
    // inFlight = frames sent and not answered yet (1, or 2 for >= 60 fps
    // presets so the round trip overlaps); sendTimes = their send times.
    inFlight: 0, sendTimes: [], sendAt: 0, nextSendAt: 0, rafId: 0, sendTimer: 0,
    // requestVideoFrameCallback bookkeeping: never send the same camera frame twice.
    vfc: 0, vfcAt: 0, sentVfc: -1, vfcToken: 0,
    renderSeq: 0, drawnSeq: 0, sessionId: 0,
    renderTimes: [], rttEma: null, procEma: null, lastMeta: null, lastJpegBytes: 0,
    hasFrame: false,
    reconnectAttempt: 0, reconnectTimer: 0,
    infoTimer: 0, statsTimer: 0, toastTimer: 0,
    sourceBusy: false, camsLoaded: false,
    presetKey: "", sampleKey: "", phoneKey: "", sourceKey: "",
    startKey: "", pauseKey: "", camErr: "",
  };

  // Write only on change: avoids needless style/layout work every frame.
  function setText(node, txt) {
    if (node.textContent !== txt) node.textContent = txt;
  }
  function setChip(node, txt, kind) {
    setText(node, txt);
    const cls = kind ? "chip " + kind : "chip";
    if (node.className !== cls) node.className = cls;
  }

  // ------------------------------------------------------------------ toast
  function toast(msg, kind = "info", ms = 3200) {
    el.toast.textContent = msg;
    el.toast.className = "toast " + kind;
    el.toast.hidden = false;
    clearTimeout(state.toastTimer);
    // Slide out (CSS .out) before hiding instead of vanishing abruptly.
    state.toastTimer = setTimeout(() => {
      el.toast.classList.add("out");
      state.toastTimer = setTimeout(() => { el.toast.hidden = true; }, 260);
    }, ms);
  }

  // ------------------------------------------------------------------ engine / info
  function preset(id) {
    const list = (state.info && state.info.presets) || PRESET_FALLBACK;
    return list[id] || list.auto || PRESET_FALLBACK.auto;
  }
  function curPreset() { return preset(state.preset); }

  async function loadInfo(showErrors = false) {
    let failed = false;
    try {
      const res = await fetch("/api/info", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const info = await res.json();
      applyInfo(info);
    } catch (err) {
      failed = true;
      if (!state.info) {
        el.enginePill.className = "engine-pill error";
        el.engineText.textContent = "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้";
        el.detState.textContent = "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ – ตรวจสอบว่าเซิร์ฟเวอร์ยังทำงานอยู่";
        if (showErrors) toast("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ – กำลังลองใหม่", "error", 3000);
      }
    } finally {
      clearTimeout(state.infoTimer);
      const delay = state.ready ? 15000 : failed ? 2500 : 1200;
      state.infoTimer = setTimeout(() => loadInfo(false), delay);
    }
  }

  function applyInfo(info) {
    if (!info) return;
    state.info = info;
    const wasReady = state.ready;
    state.ready = !!info.ready;
    if (info.presets && !info.presets[state.preset]) state.preset = "auto";
    applyEngineInfo(info);
    applySourceInfo(info.source);
    renderPresets();
    renderSamples(info.samples || []);
    applyPhone(info);
    if (state.ready && !wasReady) toast("โมเดลพร้อมใช้งานแล้ว", "success", 2200);
    syncUI();
  }

  function applyEngineInfo(info) {
    const swapMs = info.swap_ema_ms != null ? Math.round(info.swap_ema_ms) : null;
    if (info.ready) {
      const modeTxt = info.mode === "async" ? "อะซิงก์" : "ซิงก์";
      el.enginePill.className = "engine-pill ready";
      el.engineText.textContent = `พร้อม · ${providerShort(info.provider)} · ${modeTxt}`;
      el.detState.textContent = "พร้อมใช้งาน";
      el.detProvider.textContent = `${info.provider || "–"} · ${info.swap_model || "–"} · ${info.threads} เธรด`;
      if (info.mode === "async") {
        const hz = swapMs ? (1000 / Math.max(1, swapMs)).toFixed(1) : "?";
        el.detMode.textContent = `อะซิงก์ – พรีวิวตามกล้อง สลับหน้าเบื้องหลัง (สูงสุด ~${hz} ครั้ง/วิ)`;
      } else {
        el.detMode.textContent = "ซิงก์ – สลับหน้าทุกเฟรม";
      }
      if (info.mode === "async" && info.swap_ema_ms && info.swap_ema_ms > 80) {
        el.detNote.textContent = "อุปกรณ์นี้สลับหน้าแต่ละครั้งใช้เวลา ~" + Math.round(info.swap_ema_ms) + " ms จึงใช้โหมดอะซิงก์: พรีวิววิ่งตามกล้องลื่น ๆ โดยเอาผลสลับล่าสุดมาปะกับตำแหน่งใบหน้าปัจจุบัน และอัปเดตใบหน้าเบื้องหลังให้สดที่สุดเท่าที่ทำได้ (ไม่มีคิวสะสม)";
      }
    } else if (info.error) {
      el.enginePill.className = "engine-pill error";
      el.engineText.textContent = "โหลดโมเดลไม่สำเร็จ";
      el.detState.textContent = "ผิดพลาด: " + info.error;
      el.detProvider.textContent = "–";
      el.detMode.textContent = "–";
    } else if (info.missing && info.missing.length) {
      el.enginePill.className = "engine-pill error";
      el.engineText.textContent = "ไม่พบไฟล์โมเดล";
      el.detState.textContent = "ไม่พบโมเดล: " + info.missing.join(", ");
      el.detProvider.textContent = "–";
      el.detMode.textContent = "–";
    } else {
      el.enginePill.className = "engine-pill loading";
      el.engineText.textContent = "กำลังโหลดโมเดล…";
      el.detState.textContent = "กำลังโหลดโมเดล… (ครั้งแรกอาจใช้เวลาสักครู่)";
    }
  }

  function applySourceInfo(src) {
    const key = JSON.stringify(src || null);
    if (key !== state.sourceKey) {
      state.sourceKey = key;
      if (src && src.thumb) {
        el.sourceThumb.className = "source-thumb";
        el.sourceThumb.innerHTML = "";
        const img = document.createElement("img");
        img.alt = "ใบหน้าต้นทาง";
        img.src = src.thumb;
        el.sourceThumb.appendChild(img);
        el.sourceName.textContent = src.label || "ใบหน้าต้นทาง";
        el.sourceName.title = src.label || "";
        el.sourceScore.hidden = false;
        el.sourceScore.textContent = "ความชัด " + Number(src.score || 0).toFixed(2);
        el.btnClearSource.hidden = false;
        el.sourceDesc.textContent = "ระบบจะสลับใบหน้าในภาพกล้องให้เป็นใบหน้านี้";
      } else {
        el.sourceThumb.className = "source-thumb empty";
        el.sourceThumb.innerHTML = EMPTY_THUMB_SVG;
        el.sourceName.textContent = "ยังไม่ได้เลือกใบหน้า";
        el.sourceName.title = "";
        el.sourceScore.hidden = true;
        el.btnClearSource.hidden = true;
        el.sourceDesc.textContent = "อัปโหลดรูปที่เห็นใบหน้าชัด หรือเลือกจากตัวอย่าง ภาพจะถูกเก็บไว้ในเครื่องคุณเท่านั้น";
      }
    }
    renderSamples((state.info && state.info.samples) || []);
  }

  function applyPhone(info) {
    const url = info.phone_url || "";
    const svg = String(info.qr_svg || "").replace(/<\?xml[^>]*\?>/g, "").trim();
    const key = url + "|" + svg.length + "|" + (info.https ? "1" : "0");
    if (key === state.phoneKey) return;
    state.phoneKey = key;
    el.phoneCard.hidden = !url;
    el.phoneUrl.textContent = url;
    el.qrWrap.innerHTML = svg || "";
    el.qrWrap.hidden = !svg;
  }

  // ------------------------------------------------------------------ presets
  function renderPresets() {
    const info = state.info;
    if (!info || !info.presets) return;
    const order = info.preset_order || Object.keys(info.presets);
    const key = order.join(",") + "|" + state.preset;
    if (key === state.presetKey) return;
    state.presetKey = key;
    el.presetPills.innerHTML = "";
    for (const id of order) {
      const p = info.presets[id];
      if (!p) continue;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill" + (id === state.preset ? " active" : "");
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", id === state.preset ? "true" : "false");
      // Roving tabindex: only the checked radio is in the Tab order; arrows move within the group.
      b.tabIndex = id === state.preset ? 0 : -1;
      b.dataset.preset = id;
      const t = document.createElement("b");
      t.textContent = p.label || id;
      const s = document.createElement("small");
      // Short spec in the row (e.g. "30 fps · 640p"); the full hint shows under the list.
      s.textContent = (p.hint || "").split(" · ").slice(0, 2).join(" · ");
      b.appendChild(t);
      b.appendChild(s);
      b.addEventListener("click", () => selectPreset(id));
      el.presetPills.appendChild(b);
    }
    // Under the list: the part of the active preset's hint that the row leaves out.
    const extra = (curPreset().hint || "").split(" · ").slice(2).join(" · ");
    el.presetHint.textContent = extra;
    el.presetHint.hidden = !extra;
  }

  function selectPreset(id) {
    if (!state.info || !state.info.presets || !state.info.presets[id]) return;
    if (state.preset === id) return;
    const prevCamFps = wantedCameraFps();
    state.preset = id;
    storeSet("dlc.preset", id);
    state.presetKey = "";
    renderPresets();
    sendWs({ type: "config", preset: id });
    // The 120 fps preset needs a faster camera mode (and other presets should
    // drop back to 30 to save power).
    if (state.running && wantedCameraFps() !== prevCamFps) {
      if (state.mode === "browser" && state.stream) {
        for (const t of state.stream.getVideoTracks()) {
          try {
            const r = t.applyConstraints({ frameRate: { ideal: wantedCameraFps() } });
            if (r && r.catch) r.catch(() => { /* camera keeps its current rate */ });
          } catch (_) { /* ignore */ }
        }
      } else if (state.mode === "server" && state.wsKind === "webcam") {
        // Server cameras pick their frame rate when opened: reopen it.
        sendWs({ type: "start", camera: Number(el.camSelect.value) || 0, preset: id });
      }
    }
    if (state.running) toast(`เปลี่ยนเป็นโหมด “${curPreset().label}”`, "info", 1700);
    syncUI();
  }

  function sendWs(obj) {
    const ws = state.ws;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.send(JSON.stringify(obj)); } catch (_) { /* ignore */ }
    }
  }

  // ------------------------------------------------------------------ samples
  function renderSamples(samples) {
    const srcLabel = state.info && state.info.source ? state.info.source.label : "";
    // Note: sourceBusy is deliberately not part of the key. Toggling it only
    // updates disabled/active state in place, so the thumbnail nodes (and the
    // click handlers Playwright/users hold) are never rebuilt mid-click.
    const key = JSON.stringify(samples.map((s) => [s.id, s.name, s.thumb])) + "|" + srcLabel + "|" + (state.ready ? 1 : 0);
    if (key === state.sampleKey) return;
    state.sampleKey = key;
    el.sampleGrid.innerHTML = "";
    if (!samples.length) {
      const sp = document.createElement("span");
      sp.className = "muted small";
      sp.textContent = "ไม่มีไฟล์ตัวอย่าง";
      el.sampleGrid.appendChild(sp);
      return;
    }
    for (const s of samples) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sample-btn" + (srcLabel && srcLabel === s.name ? " active" : "");
      b.title = s.name;
      b.setAttribute("aria-label", "ใช้" + s.name);
      b.disabled = !state.ready || state.sourceBusy;
      const img = document.createElement("img");
      img.src = s.thumb;
      img.alt = s.name;
      img.loading = "lazy";
      img.draggable = false;
      b.appendChild(img);
      b.addEventListener("click", () => useSample(s.id));
      el.sampleGrid.appendChild(b);
    }
  }

  async function useSample(id) {
    if (!state.ready) { toast("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", "info"); return; }
    if (state.sourceBusy) return;
    setSourceBusy(true);
    try {
      const res = await fetch("/api/source/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) throw new Error(data.error || "ใช้ตัวอย่างไม่สำเร็จ");
      if (data.info) applyInfo(data.info);
      toast("ใช้ใบหน้าตัวอย่างแล้ว", "success", 2000);
    } catch (err) {
      toast(err.message || "ใช้ตัวอย่างไม่สำเร็จ", "error", 4500);
    } finally {
      setSourceBusy(false);
    }
  }

  function setSourceBusy(busy) {
    state.sourceBusy = !!busy;
    el.sourceBusy.hidden = !busy;
    for (const b of el.sampleGrid.querySelectorAll(".sample-btn")) {
      b.disabled = !state.ready || state.sourceBusy;
    }
    syncUI();
  }

  async function uploadSource(blob, name) {
    if (!blob) return;
    if (!state.ready) { toast("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", "info"); return; }
    if (state.sourceBusy) return;
    if (blob.size > 12 * 1024 * 1024) { toast("ไฟล์ใหญ่เกินไป (สูงสุด 12 MB)", "error"); return; }
    setSourceBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", blob, name || "face.jpg");
      const res = await fetch("/api/source", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) throw new Error(data.error || "ตั้งต้นใบหน้าไม่สำเร็จ");
      if (data.info) applyInfo(data.info); else await loadInfo(false);
      toast("ตั้งใบหน้าต้นทางแล้ว", "success", 2200);
    } catch (err) {
      toast(err.message || "อัปโหลดไม่สำเร็จ", "error", 5000);
    } finally {
      setSourceBusy(false);
    }
  }

  async function clearSource() {
    if (state.sourceBusy) return;
    setSourceBusy(true);
    try {
      const res = await fetch("/api/source", { method: "DELETE" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) throw new Error(data.error || "ล้างใบหน้าไม่สำเร็จ");
      if (data.info) applyInfo(data.info); else await loadInfo(false);
      toast("ล้างใบหน้าต้นทางแล้ว – ตอนนี้กล้องจะแสดงภาพปกติ", "info", 2400);
    } catch (err) {
      toast(err.message || "ล้างใบหน้าไม่สำเร็จ", "error", 4500);
    } finally {
      setSourceBusy(false);
    }
  }

  function captureFromCamera() {
    if (state.mode !== "browser" || !state.stream) {
      toast("ถ่ายจากกล้องใช้ได้ในโหมด “กล้องจากเบราว์เซอร์” ขณะเปิดกล้องอยู่", "info", 3500);
      return;
    }
    if (state.paused) { toast("กด “ทำต่อ” ก่อนถ่ายภาพจากกล้อง", "info", 2500); return; }
    const v = el.video;
    if (!v.videoWidth || !v.videoHeight) { toast("ยังไม่ได้รับภาพจากกล้อง", "info"); return; }
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((blob) => {
      if (blob) uploadSource(blob, "กล้อง.jpg");
      else toast("ถ่ายภาพไม่สำเร็จ", "error");
    }, "image/jpeg", 0.92);
  }

  async function copyPhoneUrl() {
    const url = (state.info && state.info.phone_url) || el.phoneUrl.textContent || "";
    if (!url) return;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(url);
      } else {
        const ta = document.createElement("textarea");
        ta.value = url;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      toast("คัดลอกลิงก์แล้ว", "success", 1800);
    } catch (_) {
      toast("คัดลอกไม่สำเร็จ – กรุณาคัดลอกลิงก์ด้วยตนเอง", "error", 3000);
    }
  }

  // ------------------------------------------------------------------ UI state sync
  function setNotice(text, kind = "info", spinner = false) {
    if (!text) {
      el.stageNotice.hidden = true;
      el.noticeText.textContent = "";
      el.noticeSpinner.hidden = true;
      return;
    }
    el.stageNotice.hidden = false;
    el.stageNotice.className = "stage-notice " + kind;
    el.noticeText.textContent = text;
    el.noticeSpinner.hidden = !spinner;
  }

  function showEmpty(title, html) {
    el.stageEmpty.hidden = false;
    el.emptyTitle.textContent = title || DEFAULT_EMPTY_TITLE;
    el.emptyText.innerHTML = html || DEFAULT_EMPTY_HTML;
    setNotice("");
  }

  function resetStatsDisplay() {
    el.stFps.textContent = "0";
    el.stLat.textContent = "–";
    el.stProc.textContent = "–";
    el.stRes.textContent = "–";
    el.stSwap.textContent = "–";
    el.chipFace.textContent = "—"; el.chipFace.className = "chip";
    el.chipPreset.textContent = "—"; el.chipPreset.className = "chip";
    el.chipSync.textContent = "—"; el.chipSync.className = "chip";
    el.detDet.textContent = "–";
    el.detTrack.textContent = "–";
    el.detSwapAge.textContent = "–";
    el.detBytes.textContent = "–";
  }

  function syncUI() {
    const busy = state.running || state.connecting;
    // Start button
    const startKey = busy ? "stop" : state.ready ? "start" : "wait";
    if (startKey !== state.startKey) {
      state.startKey = startKey;
      el.btnStart.innerHTML = (busy ? ICON_STOP : ICON_PLAY) + `<span id="btnStartLabel">${busy ? "หยุด" : state.ready ? "เริ่ม" : "รอโมเดล…"}</span>`;
    }
    el.btnStart.disabled = !busy && !state.ready;
    // Pause button
    const pauseKey = state.paused ? "resume" : "pause";
    if (pauseKey !== state.pauseKey) {
      state.pauseKey = pauseKey;
      el.btnPause.innerHTML = (state.paused ? ICON_PLAY : ICON_PAUSE) + `<span id="btnPauseLabel">${state.paused ? "ทำต่อ" : "พัก"}</span>`;
    }
    el.btnPause.disabled = !state.running || state.connecting;
    // Mirror
    el.btnMirror.classList.toggle("active", state.mirror);
    el.btnMirror.setAttribute("aria-pressed", state.mirror ? "true" : "false");
    if (state.hasFrame) el.stageCanvas.style.transform = state.mirror ? "scaleX(-1)" : "none";
    // Snapshot
    el.btnSnap.disabled = !state.hasFrame;
    // Mode tabs
    for (const tab of el.modeTabs) {
      const active = tab.dataset.mode === state.mode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-pressed", active ? "true" : "false");
    }
    el.modeDesc.textContent = MODE_DESC[state.mode] || "";
    el.camRow.hidden = state.mode !== "server";
    el.stLatLabel.textContent = state.mode === "browser" ? "หน่วงรวม ms" : "หน่วง ms";
    el.btnScanCam.disabled = state.running || state.connecting;
    el.camSelect.disabled = state.running || state.connecting;
    // Source controls
    el.btnUpload.disabled = !state.ready || state.sourceBusy;
    el.btnClearSource.disabled = state.sourceBusy;
    const canCapture = state.mode === "browser" && !!state.stream && !state.paused && !state.sourceBusy && state.ready;
    el.btnCaptureSource.disabled = !canCapture;
    el.btnCaptureSource.title = canCapture ? "ถ่ายภาพจากกล้องเพื่อใช้เป็นใบหน้าต้นทาง" : "เปิดกล้องในโหมดเบราว์เซอร์ก่อน แล้วจึงถ่ายภาพจากกล้องได้";
  }

  // ------------------------------------------------------------------ stage drawing
  function decodeViaImage(blob) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); resolve(null); };
      img.src = url;
    });
  }

  function drawBitmap(bmp) {
    const w = bmp.width || bmp.videoWidth || 0;
    const h = bmp.height || bmp.videoHeight || 0;
    if (!w || !h) return false;
    const c = el.stageCanvas;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d");
    ctx.drawImage(bmp, 0, 0, w, h);
    const first = !state.hasFrame;
    state.hasFrame = true;
    if (first) {
      c.classList.add("visible");
      el.stageEmpty.hidden = true;
      el.stageChips.hidden = false;
      if (!state.paused) setNotice("");
    } else if (!state.paused && !el.stageNotice.hidden && el.noticeSpinner.hidden === false) {
      setNotice("");
    }
    c.style.transform = state.mirror ? "scaleX(-1)" : "none";
    return true;
  }

  async function toArrayBuffer(data) {
    if (data instanceof ArrayBuffer) return data;
    if (data && typeof data.arrayBuffer === "function") return await data.arrayBuffer();
    return null;
  }

  async function handlePacket(data, recvAt, session, sentAt) {
    const buf = await toArrayBuffer(data);
    if (!buf || buf.byteLength < 6) return;
    if (session !== state.sessionId || !state.running) return;
    let meta, blob, jpegBytes;
    try {
      const dv = new DataView(buf);
      const mlen = dv.getUint32(0);
      if (mlen <= 0 || 4 + mlen > buf.byteLength) return;
      meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, mlen)));
      jpegBytes = buf.byteLength - 4 - mlen;
      blob = new Blob([new Uint8Array(buf, 4 + mlen)], { type: "image/jpeg" });
    } catch (_) {
      return;
    }
    let bmp = null;
    try { bmp = await createImageBitmap(blob); } catch (_) { bmp = null; }
    if (!bmp) bmp = await decodeViaImage(blob);
    // A stop() / mode switch may have happened while the JPEG was decoding:
    // never draw or update stats for a session that is already over.
    if (!bmp) return;
    if (session !== state.sessionId || !state.running) { if (bmp.close) bmp.close(); return; }
    const seq = ++state.renderSeq;
    if (seq < state.drawnSeq) { if (bmp.close) bmp.close(); return; }
    state.drawnSeq = seq;
    const drawn = drawBitmap(bmp);
    if (bmp.close) bmp.close();
    if (!drawn) return;
    updateMeta(meta, recvAt, jpegBytes, sentAt);
  }

  function updateMeta(meta, recvAt, jpegBytes, sentAt) {
    const now = performance.now();
    state.lastMeta = meta;
    state.lastJpegBytes = jpegBytes || 0;

    if (meta.camera_error && meta.camera_error !== state.camErr) {
      state.camErr = meta.camera_error;
      toast("กล้อง: " + meta.camera_error, "error", 5200);
    } else if (!meta.camera_error) {
      state.camErr = "";
    }

    // FPS window (last 1000 ms of rendered frames)
    state.renderTimes.push(now);
    const cutoff = now - 1000;
    while (state.renderTimes.length && state.renderTimes[0] < cutoff) state.renderTimes.shift();
    const fps = state.renderTimes.length;

    // Latency estimate = age of the oldest thing on screen: the JPEG round
    // trip (or server processing) plus, in async mode, how stale the swapped
    // face texture is.
    const swapAge = Number(meta.swap_age_ms || 0);
    let lat;
    if (state.mode === "browser" && sentAt) {
      lat = Math.max(0, now - sentAt) + (meta.async && meta.source ? swapAge : 0);
    } else {
      lat = Math.max(0, swapAge + Number(meta.proc_ms || 0));
    }
    state.rttEma = state.rttEma == null ? lat : state.rttEma * 0.8 + lat * 0.2;
    state.procEma = state.procEma == null ? Number(meta.proc_ms || 0) : state.procEma * 0.8 + Number(meta.proc_ms || 0) * 0.2;

    if (meta.det) {
      state.lastDet = { ms: Number(meta.det_ms || 0), interval: Number(meta.interval || 0), async: !!meta.async };
    }

    // The numbers above are tracked every frame, but the text on screen is
    // refreshed ~5x per second: rewriting ~15 nodes at 60-120 fps made the
    // readouts flicker unreadably and cost layout time on every frame.
    if (state.uiAt && now - state.uiAt < 200) return;
    state.uiAt = now;
    setText(el.stFps, String(fps));
    setText(el.stLat, String(Math.round(state.rttEma)));
    setText(el.stProc, String(Math.round(state.procEma)));
    setText(el.stRes, `${el.stageCanvas.width}×${el.stageCanvas.height}`);
    if (!meta.source) {
      setText(el.stSwap, "–");
    } else if (meta.async) {
      const swapMs = Number(meta.swap_ms || 0);
      let hz = swapMs > 0 ? 1000 / swapMs : 0;
      // Presets with swap_fps (eco/balanced) cap the worker on purpose: a
      // faster inference must not make the displayed refresh rate lie.
      const cap = Number(curPreset().swap_fps || 0);
      if (cap > 0) hz = Math.min(hz, cap);
      setText(el.stSwap, hz > 0 ? `${hz.toFixed(1)} ครั้ง/วิ` : "–");
    } else {
      setText(el.stSwap, "ทุกเฟรม");
    }

    // Chips (one steady wording per state, so they don't flicker between
    // "detected" and "tracking" on alternate frames)
    if (!meta.source) setChip(el.chipFace, "ยังไม่เลือกใบหน้า", "warn");
    else if (meta.face) setChip(el.chipFace, "พบใบหน้า", "ok");
    else setChip(el.chipFace, "ไม่พบใบหน้า", "warn");
    setChip(el.chipPreset, curPreset().label || state.preset, "");
    if (meta.skipped && meta.source) setChip(el.chipSync, "ภาพนิ่ง · ประหยัดพลังงาน", "ok");
    else if (meta.source) setChip(el.chipSync, meta.async ? "อะซิงก์" : "ซิงก์ทุกเฟรม", "info");
    else setChip(el.chipSync, "ไม่ได้สลับหน้า", "");

    // Details (live info)
    const ld = state.lastDet;
    if (ld && meta.source) {
      const nextTxt = ld.async ? `~${(ld.interval / 1000).toFixed(1)} วิ` : `${ld.interval} เฟรม`;
      setText(el.detDet, `ล่าสุด ${Math.round(ld.ms)} ms · ตรวจใหม่ทุก ${nextTxt}`);
    } else {
      setText(el.detDet, meta.skipped ? "ภาพนิ่ง – ข้ามการตรวจหาใบหน้า" : "–");
    }
    if (!meta.source) {
      setText(el.detTrack, "–");
    } else if (meta.skipped) {
      setText(el.detTrack, "ภาพนิ่ง – ใช้เฟรมล่าสุดซ้ำ (idle skip)");
    } else if (meta.face) {
      setText(el.detTrack, "ติดตามความเคลื่อนไหวระหว่างการตรวจ (เฟสคอร์)");
    } else {
      setText(el.detTrack, "ไม่พบใบหน้า – รอการตรวจรอบถัดไป");
    }
    if (!meta.source) {
      setText(el.detSwapAge, "–");
    } else if (meta.async) {
      setText(el.detSwapAge, `ภาพหน้าเก่า ~${Math.round(Number(meta.swap_age_ms || 0))} ms · สลับ ~${Math.round(Number(meta.swap_ms || 0))} ms/ครั้ง`);
    } else {
      setText(el.detSwapAge, `สลับสดทุกเฟรม (${Math.round(Number(meta.swap_ms || 0))} ms)`);
    }
    const kb = state.lastJpegBytes / 1024;
    el.detBytes.textContent = `${kb.toFixed(1)} KB/เฟรม · ${el.stageCanvas.width}×${el.stageCanvas.height}${fps ? ` · ~${Math.round(kb * fps)} KB/วิ` : ""}`;
  }

  function tickStats() {
    const now = performance.now();
    const cutoff = now - 1000;
    while (state.renderTimes.length && state.renderTimes[0] < cutoff) state.renderTimes.shift();
    if (state.running && !state.paused && state.hasFrame) {
      const fps = state.renderTimes.length;
      el.stFps.textContent = String(fps);
      if (state.lastMeta && state.lastJpegBytes) {
        const kb = state.lastJpegBytes / 1024;
        el.detBytes.textContent = `${kb.toFixed(1)} KB/เฟรม · ${el.stageCanvas.width}×${el.stageCanvas.height}${fps ? ` · ~${Math.round(kb * fps)} KB/วิ` : ""}`;
      }
    } else {
      el.stFps.textContent = "0";
    }
  }

  // ------------------------------------------------------------------ browser camera
  function waitForVideo(video, timeoutMs) {
    return new Promise((resolve) => {
      if (video.videoWidth > 0 && video.videoHeight > 0) { resolve(true); return; }
      let done = false;
      const finish = (ok) => {
        if (done) return;
        done = true;
        video.removeEventListener("loadedmetadata", onMeta);
        resolve(ok);
      };
      const onMeta = () => finish(video.videoWidth > 0);
      video.addEventListener("loadedmetadata", onMeta);
      setTimeout(() => finish(video.videoWidth > 0), timeoutMs);
    });
  }

  function setConnectingUI(msg) {
    if (msg) {
      el.stageEmpty.hidden = true;
      setNotice(msg, "info", true);
    } else {
      setNotice("");
    }
  }

  async function startBrowser() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = "เบราว์เซอร์นี้ไม่อนุญาตให้ใช้กล้องบนที่อยู่นี้ – ต้องเปิดผ่าน https:// หรือ http://localhost (บนมือถือให้สแกน QR ในหน้า “ใช้มือถือเป็นกล้อง”)";
      showEmpty("เปิดกล้องไม่ได้", msg);
      toast("ต้องเปิดผ่าน HTTPS หรือ localhost เพื่อใช้กล้อง", "error", 5500);
      return;
    }
    state.connecting = true;
    state.reconnectAttempt = 0;
    syncUI();
    setConnectingUI("กำลังขออนุญาตใช้กล้อง…");
    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: wantedCameraFps() }, facingMode: "user" },
        audio: false,
      });
    } catch (err) {
      if (!state.connecting) return; // cancelled
      state.connecting = false;
      syncUI();
      const name = (err && err.name) || "";
      let msg = "เปิดกล้องไม่สำเร็จ";
      if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
        msg = "ไม่ได้รับอนุญาตให้ใช้กล้อง – กดไอคอนกล้องข้างแถบที่อยู่แล้วเลือก “อนุญาต” หรือตรวจสอบการตั้งค่าเว็บไซต์";
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        msg = "ไม่พบกล้องในอุปกรณ์นี้";
      } else if (name === "NotReadableError" || name === "TrackStartError") {
        msg = "เปิดกล้องไม่ได้ อาจมีแอปอื่นใช้กล้องอยู่";
      } else if (name === "OverconstrainedError") {
        msg = "กล้องไม่รองรับความละเอียดที่ขอ";
      }
      showEmpty("เปิดกล้องไม่สำเร็จ", msg);
      toast(msg, "error", 5000);
      return;
    }
    if (!state.connecting) {
      // Cancelled while the permission prompt was open.
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    state.stream = stream;
    try {
      const v = el.video;
      v.srcObject = stream;
      await v.play();
      await waitForVideo(v, 4000);
    } catch (err) {
      stopSession();
      showEmpty("เปิดกล้องไม่สำเร็จ", "เริ่มแสดงภาพจากกล้องไม่สำเร็จ ลองปิดแอปอื่นที่ใช้กล้องแล้วลองใหม่");
      toast("เริ่มแสดงภาพจากกล้องไม่สำเร็จ", "error", 4500);
      return;
    }
    if (!state.connecting) {
      // Cancelled during start-up.
      stream.getTracks().forEach((t) => t.stop());
      if (state.stream === stream) state.stream = null;
      el.video.srcObject = null;
      return;
    }
    state.connecting = false;
    state.running = true;
    state.sessionId += 1;
    state.paused = false;
    state.autoPaused = false;
    resetInFlight();
    state.nextSendAt = 0;
    clearTimeout(state.sendTimer);
    state.sendTimer = 0;
    state.renderTimes = [];
    state.rttEma = null;
    state.procEma = null;
    state.hasFrame = false;
    state.renderSeq = 0;
    state.drawnSeq = 0;
    setConnectingUI("กำลังรอภาพจากกล้อง…");
    syncUI();
    connectSwapWs();
    scheduleBrowserLoop();
    toast("เริ่มกล้องแล้ว", "success", 1600);
  }

  function connectSwapWs() {
    closeWs(false);
    const ws = new WebSocket(wsUrl("/ws/swap"));
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.wsKind = "swap";
    ws.onopen = () => {
      if (state.ws !== ws) return;
      state.reconnectAttempt = 0;
      try { ws.send(JSON.stringify({ type: "config", preset: state.preset })); } catch (_) { /* ignore */ }
      if (state.running && !state.paused) {
        if (state.hasFrame) setNotice("");
        else setNotice("กำลังรอภาพจากกล้อง…", "info", true);
        pumpBrowserSend();
      }
    };
    ws.onmessage = (ev) => {
      if (state.ws !== ws) return;
      if (typeof ev.data === "string") {
        const msg = safeJson(ev.data);
        if (msg && msg.type === "error" && msg.message) toast(msg.message, "error", 3500);
      } else {
        // Replies come back in send order (the server handles one socket
        // sequentially), so the oldest send time belongs to this reply.
        const sentAt = state.sendTimes.length ? state.sendTimes.shift() : 0;
        state.inFlight = Math.max(0, state.inFlight - 1);
        void handlePacket(ev.data, performance.now(), state.sessionId, sentAt);
        // Keep the capture cadence on time instead of waiting for the next rAF.
        pumpBrowserSend();
      }
    };
    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      state.wsKind = null;
      resetInFlight();
      if (state.running && !state.stopping && state.mode === "browser") scheduleReconnect("swap");
    };
    ws.onerror = () => { /* onclose follows */ };
  }

  function browserPeriodMs() {
    return 1000 / Math.max(1, Number(curPreset().fps) || 30);
  }

  function scheduleBrowserSend(waitMs) {
    clearTimeout(state.sendTimer);
    state.sendTimer = setTimeout(() => {
      state.sendTimer = 0;
      pumpBrowserSend();
    }, Math.max(0, waitMs));
  }

  // Up to 2 frames in flight on high-refresh presets so the network round
  // trip overlaps with server processing; 1 otherwise (lowest latency).
  function maxInFlight() {
    return (Number(curPreset().fps) || 30) >= 60 ? 2 : 1;
  }

  function resetInFlight() {
    state.inFlight = 0;
    state.sendTimes = [];
  }

  // Camera frame rate to ask for: the preset's rate, never below 30.
  function wantedCameraFps() {
    return Math.max(30, Number(curPreset().fps) || 30);
  }

  // Count presented camera frames so a frame is never encoded/sent twice
  // (a 30 fps camera under the 120 fps preset would otherwise send each frame
  // 4x). Each new frame also pumps the sender right away. The gate below is
  // ignored if callbacks stop arriving (paused track, unsupported browser).
  function watchVideoFrames() {
    const v = el.video;
    if (!v || typeof v.requestVideoFrameCallback !== "function") return;
    const token = ++state.vfcToken;
    const cb = (_now, md) => {
      if (token !== state.vfcToken || !state.running || state.mode !== "browser") return;
      state.vfc = (md && md.presentedFrames) || (state.vfc + 1);
      state.vfcAt = performance.now();
      v.requestVideoFrameCallback(cb);
      pumpBrowserSend();
    };
    v.requestVideoFrameCallback(cb);
  }

  // Frames are timed off a steady cadence (timer + rAF safety net + camera
  // frame callbacks) and the next one goes out as soon as a reply frees a
  // slot, rather than waiting for the next animation frame.
  function pumpBrowserSend() {
    if (!state.running || state.mode !== "browser" || state.paused || state.inFlight >= maxInFlight()) return;
    const ws = state.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || state.wsKind !== "swap") return;
    const v = el.video;
    if (v.readyState < 2 || !v.videoWidth) { scheduleBrowserSend(50); return; }
    const now = performance.now();
    const vfcLive = state.vfcAt > 0 && now - state.vfcAt < 250;
    if (vfcLive && state.vfc === state.sentVfc) return; // wait for a new camera frame
    if (!vfcLive && state.vfcAt > 0) watchVideoFrames(); // re-arm after a stall
    if (now < state.nextSendAt) { scheduleBrowserSend(state.nextSendAt - now); return; }
    const period = browserPeriodMs();
    const target = state.nextSendAt;
    // Stay on a fixed grid when on time; after a real stall, restart cleanly.
    state.nextSendAt = (target > 0 && now - target < period) ? target + period : now + period;
    sendBrowserFrame(curPreset());
  }

  // Undo the bookkeeping of one send that never reached the socket.
  function releaseSendSlot() {
    state.inFlight = Math.max(0, state.inFlight - 1);
    state.sendTimes.pop();
    state.nextSendAt = 0;
  }

  function browserSendFailed() {
    releaseSendSlot();
    scheduleBrowserSend(40);
  }

  function scheduleBrowserLoop() {
    cancelAnimationFrame(state.rafId);
    state.vfcAt = 0;
    state.sentVfc = -1;
    watchVideoFrames();
    const tick = () => {
      if (!state.running || state.mode !== "browser") return;
      state.rafId = requestAnimationFrame(tick);
      pumpBrowserSend();
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function sendBrowserFrame(p) {
    const v = el.video;
    state.inFlight += 1;
    state.sendAt = performance.now();
    state.sendTimes.push(state.sendAt);
    state.sentVfc = state.vfc;
    const vw = v.videoWidth, vh = v.videoHeight;
    if (!vw || !vh) { browserSendFailed(); return; }
    const outW = Math.max(64, Math.min(Number(p.width) || 640, vw));
    const outH = Math.max(48, Math.round((vh * outW) / vw / 2) * 2);
    const quality = Math.min(0.95, Math.max(0.2, (Number(p.quality) || 65) / 100));
    const deliver = (blob) => {
      if (!blob || !state.running || state.mode !== "browser") { browserSendFailed(); return; }
      const ws = state.ws;
      if (!ws || ws.readyState !== WebSocket.OPEN) { browserSendFailed(); return; }
      blob.arrayBuffer().then((buf) => {
        const ws2 = state.ws;
        if (!ws2 || ws2.readyState !== WebSocket.OPEN || !state.running) { browserSendFailed(); return; }
        try {
          ws2.send(buf);
        } catch (_) {
          browserSendFailed();
        }
      }).catch(() => { browserSendFailed(); });
    };
    // Prefer a detached OffscreenCanvas when the browser supports it: one
    // draw + async convertToBlob keeps the capture/encode off the visible
    // canvas path; otherwise fall back to the hidden canvas + toBlob.
    if (typeof OffscreenCanvas !== "undefined" && !state.noOffscreen) {
      try {
        let off = state.offCanvas;
        if (!off || off.width !== outW || off.height !== outH) {
          off = state.offCanvas = new OffscreenCanvas(outW, outH);
        }
        off.getContext("2d").drawImage(v, 0, 0, outW, outH);
        off.convertToBlob({ type: "image/jpeg", quality }).then(deliver, () => {
          state.noOffscreen = true;
          state.offCanvas = null;
          if (state.inFlight > 0) releaseSendSlot();
        });
        return;
      } catch (_) {
        state.noOffscreen = true;
        state.offCanvas = null;
      }
    }
    const c = el.sendCanvas;
    if (c.width !== outW) c.width = outW;
    if (c.height !== outH) c.height = outH;
    c.getContext("2d").drawImage(v, 0, 0, outW, outH);
    c.toBlob(deliver, "image/jpeg", quality);
  }

  // ------------------------------------------------------------------ server camera
  async function scanCameras(force) {
    el.camHint.textContent = "กำลังค้นหากล้อง…";
    try {
      const res = await fetch("/api/cameras" + (force ? "?refresh=1" : ""), { cache: "no-store" });
      const data = await res.json();
      const cams = (data && data.cameras) || [];
      state.camsLoaded = true;
      const prev = el.camSelect.value;
      el.camSelect.innerHTML = "";
      if (!cams.length) {
        const o = document.createElement("option");
        o.value = "0";
        o.textContent = "กล้อง #0 (ค่าเริ่มต้น)";
        el.camSelect.appendChild(o);
        el.camHint.textContent = "ไม่พบกล้องที่เซิร์ฟเวอร์ – ตรวจสอบสาย/ไดรเวอร์ หรือติดตั้ง Iriun Webcam ก่อน";
      } else {
        for (const c of cams) {
          const o = document.createElement("option");
          o.value = String(c.index);
          o.textContent = `${c.name || "กล้อง #" + c.index}${c.width && c.height ? ` (${c.width}×${c.height})` : ""}`;
          el.camSelect.appendChild(o);
        }
        if (cams.some((c) => String(c.index) === prev)) el.camSelect.value = prev;
        el.camHint.textContent = `พบ ${cams.length} กล้อง`;
      }
    } catch (_) {
      el.camHint.textContent = "ค้นหากล้องไม่สำเร็จ";
    }
  }

  function startServerCam() {
    state.sessionId += 1;
    state.connecting = true;
    state.reconnectAttempt = 0;
    state.paused = false;
    state.autoPaused = false;
    state.renderTimes = [];
    state.rttEma = null;
    state.procEma = null;
    state.hasFrame = false;
    state.renderSeq = 0;
    state.drawnSeq = 0;
    el.stageEmpty.hidden = true;
    el.stageChips.hidden = true;
    el.stageCanvas.classList.remove("visible");
    setConnectingUI("กำลังเชื่อมต่อกล้อง…");
    syncUI();
    connectWebcamWs(false);
    if (!state.camsLoaded) scanCameras(false);
  }

  function connectWebcamWs(reconnecting) {
    closeWs(false);
    const ws = new WebSocket(wsUrl("/ws/webcam"));
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.wsKind = "webcam";
    ws.onopen = () => {
      if (state.ws !== ws) return;
      const idx = Number(el.camSelect.value) || 0;
      try { ws.send(JSON.stringify({ type: "start", camera: idx, preset: state.preset })); } catch (_) { /* ignore */ }
      if (!reconnecting) setNotice("กำลังเชื่อมต่อกล้อง…", "info", true);
      else if (state.hasFrame) setNotice("กำลังเชื่อมต่อใหม่…", "info", true);
    };
    ws.onmessage = (ev) => {
      if (state.ws !== ws) return;
      if (typeof ev.data === "string") {
        const msg = safeJson(ev.data);
        if (msg) handleWebcamEvent(ws, msg);
      } else {
        void handlePacket(ev.data, performance.now(), state.sessionId);
      }
    };
    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      state.wsKind = null;
      if (state.running && !state.stopping && state.mode === "server") scheduleReconnect("webcam");
    };
    ws.onerror = () => { /* onclose follows */ };
  }

  function handleWebcamEvent(ws, msg) {
    switch (msg.type) {
      case "started": {
        state.connecting = false;
        state.running = true;
        state.paused = false;
        state.autoPaused = false;
        state.reconnectAttempt = 0;
        el.camHint.textContent = `${msg.name || "กล้อง #" + msg.camera} · ${msg.width}×${msg.height}${msg.fps ? ` · ${Math.round(msg.fps)} fps` : ""}`;
        if (!state.hasFrame) setNotice("กำลังรอภาพจากกล้อง…", "info", true);
        else if (!state.paused) setNotice("");
        syncUI();
        toast("เริ่มกล้องเซิร์ฟเวอร์แล้ว", "success", 1600);
        break;
      }
      case "stopped":
        break;
      case "config":
        break;
      case "paused":
        break;
      case "error": {
        const text = msg.message || "เกิดข้อผิดพลาด";
        if (state.connecting) {
          state.connecting = false;
          stopSession();
          showEmpty(msg.code === "camera" ? "เปิดกล้องไม่สำเร็จ" : "เริ่มกล้องไม่สำเร็จ", text);
          toast(text, "error", 5200);
        } else if (state.running && msg.code === "camera") {
          stopSession();
          showEmpty("กล้องหยุดทำงาน", text);
          toast(text, "error", 5200);
        } else {
          toast(text, "error", 3500);
        }
        break;
      }
      case "hello":
      case "pong":
      default:
        break;
    }
  }

  // ------------------------------------------------------------------ reconnect / stop
  function scheduleReconnect(kind) {
    if (!state.running || state.stopping) return;
    state.reconnectAttempt += 1;
    if (state.reconnectAttempt > 6) {
      stopSession();
      showEmpty("การเชื่อมต่อขาดหาย", "เชื่อมต่อเซิร์ฟเวอร์ใหม่ไม่สำเร็จ กรุณาตรวจสอบเซิร์ฟเวอร์แล้วกดเริ่มอีกครั้ง");
      toast("การเชื่อมต่อขาดหาย", "error", 5000);
      return;
    }
    const delay = Math.min(4000, 400 * state.reconnectAttempt);
    toast("การเชื่อมต่อหลุด กำลังเชื่อมต่อใหม่…", "info", Math.max(1600, delay + 400));
    setNotice("กำลังเชื่อมต่อใหม่…", "info", true);
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = setTimeout(() => {
      if (!state.running || state.stopping) return;
      if (kind === "swap") {
        if (state.mode === "browser" && state.stream) connectSwapWs();
      } else if (kind === "webcam") {
        if (state.mode === "server") connectWebcamWs(true);
      }
    }, delay);
  }

  function closeWs(sendStop) {
    const ws = state.ws;
    state.ws = null;
    state.wsKind = null;
    resetInFlight();
    clearTimeout(state.sendTimer);
    state.sendTimer = 0;
    if (!ws) return;
    ws.onopen = null;
    ws.onmessage = null;
    ws.onclose = null;
    ws.onerror = null;
    try {
      if (sendStop && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "stop" }));
    } catch (_) { /* ignore */ }
    try { ws.close(); } catch (_) { /* ignore */ }
  }

  function stopSession() {
    if (state.stopping) return;
    state.stopping = true;
    state.sessionId += 1;
    clearTimeout(state.reconnectTimer);
    clearTimeout(state.sendTimer);
    state.sendTimer = 0;
    cancelAnimationFrame(state.rafId);
    if (state.mode === "server") {
      // closeWs(true) sends "stop" so the server releases the camera immediately.
      closeWs(true);
    } else {
      closeWs(false);
    }
    if (state.stream) {
      try { state.stream.getTracks().forEach((t) => t.stop()); } catch (_) { /* ignore */ }
      state.stream = null;
    }
    try { el.video.pause(); } catch (_) { /* ignore */ }
    el.video.srcObject = null;
    state.running = false;
    state.connecting = false;
    state.paused = false;
    state.autoPaused = false;
    resetInFlight();
    state.hasFrame = false;
    state.renderSeq = 0;
    state.drawnSeq = 0;
    state.lastMeta = null;
    state.lastJpegBytes = 0;
    state.renderTimes = [];
    state.rttEma = null;
    state.procEma = null;
    state.reconnectAttempt = 0;
    state.nextSendAt = 0;
    el.stageCanvas.classList.remove("visible");
    el.stageCanvas.style.transform = "none";
    const ctx = el.stageCanvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, el.stageCanvas.width, el.stageCanvas.height);
    el.stageChips.hidden = true;
    resetStatsDisplay();
    showEmpty(DEFAULT_EMPTY_TITLE, DEFAULT_EMPTY_HTML);
    syncUI();
    state.stopping = false;
  }

  // ------------------------------------------------------------------ transport actions
  function onStartClick() {
    if (state.running || state.connecting) { stopSession(); return; }
    if (!state.ready) { toast("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", "info"); return; }
    if (state.mode === "browser") void startBrowser();
    else startServerCam();
  }

  function setPaused(paused) {
    if (!state.running || state.paused === paused) return;
    state.paused = paused;
    if (state.mode === "browser") {
      if (state.stream) {
        for (const t of state.stream.getVideoTracks()) {
          try { t.enabled = !paused; } catch (_) { /* ignore */ }
        }
      }
      if (!paused) {
        state.nextSendAt = 0;
        pumpBrowserSend();
      }
    }
    sendWs({ type: "pause", paused });
    updatePauseUI();
    syncUI();
  }

  function updatePauseUI() {
    if (!state.running) return;
    if (state.paused) setNotice("พักอยู่ – กด “ทำต่อ” เพื่อเริ่มใหม่", "info", false);
    else if (state.hasFrame) setNotice("");
    else setNotice("กำลังรอภาพจากกล้อง…", "info", true);
  }

  function togglePause() {
    if (!state.running || state.connecting) return;
    if (state.paused) {
      state.autoPaused = false;
      setPaused(false);
    } else {
      state.autoPaused = false;
      setPaused(true);
    }
  }

  function toggleMirror() {
    state.mirror = !state.mirror;
    storeSet("dlc.mirror", state.mirror ? "1" : "0");
    if (state.hasFrame) el.stageCanvas.style.transform = state.mirror ? "scaleX(-1)" : "none";
    syncUI();
  }

  function snapshot() {
    if (!state.hasFrame) return;
    const src = el.stageCanvas;
    const w = src.width, h = src.height;
    if (!w || !h) return;
    const tmp = document.createElement("canvas");
    tmp.width = w;
    tmp.height = h;
    const ctx = tmp.getContext("2d");
    if (state.mirror) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(src, 0, 0);
    tmp.toBlob((blob) => {
      if (!blob) { toast("บันทึกภาพไม่สำเร็จ", "error"); return; }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const ts = new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14);
      a.href = url;
      a.download = `deep-live-cam-${ts}.jpg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      toast("บันทึกภาพแล้ว", "success", 1800);
    }, "image/jpeg", 0.92);
  }

  function toggleFullscreen() {
    const wrap = el.stageWrap;
    if (document.fullscreenElement) {
      if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
      return;
    }
    try {
      if (wrap.requestFullscreen) wrap.requestFullscreen().catch(() => toast("เบราว์เซอร์ไม่อนุญาตให้ขยายเต็มจอ", "info", 2500));
      else if (wrap.webkitRequestFullscreen) wrap.webkitRequestFullscreen();
    } catch (_) {
      toast("เบราว์เซอร์ไม่อนุญาตให้ขยายเต็มจอ", "info", 2500);
    }
  }

  function setMode(mode) {
    if (mode !== "browser" && mode !== "server") return;
    if (state.mode === mode) return;
    if (state.running || state.connecting) stopSession();
    state.mode = mode;
    storeSet("dlc.mode", mode);
    syncUI();
    if (mode === "server" && !state.camsLoaded) scanCameras(false);
  }

  // ------------------------------------------------------------------ events
  function bindEvents() {
    el.btnStart.addEventListener("click", onStartClick);
    el.btnPause.addEventListener("click", togglePause);
    el.btnMirror.addEventListener("click", toggleMirror);
    el.btnSnap.addEventListener("click", snapshot);
    el.btnFull.addEventListener("click", toggleFullscreen);
    for (const tab of el.modeTabs) tab.addEventListener("click", () => setMode(tab.dataset.mode));
    // Radio-group keyboard: arrow keys pick the next/previous preset and keep focus on it.
    el.presetPills.addEventListener("keydown", (e) => {
      const keys = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
      if (!(e.key in keys)) return;
      const pills = Array.from(el.presetPills.querySelectorAll(".pill"));
      const i = pills.findIndex((b) => b.dataset.preset === state.preset);
      const next = pills[(i + keys[e.key] + pills.length) % pills.length];
      if (!next) return;
      e.preventDefault();
      selectPreset(next.dataset.preset);
      const focusEl = el.presetPills.querySelector(`.pill[data-preset="${next.dataset.preset}"]`);
      if (focusEl) focusEl.focus();
    });
    el.btnScanCam.addEventListener("click", () => { if (!state.running && !state.connecting) void scanCameras(true); });
    el.camSelect.addEventListener("change", () => {
      if (state.running && !state.connecting && state.mode === "server") {
        state.renderTimes = [];
        state.rttEma = null;
        state.procEma = null;
        sendWs({ type: "start", camera: Number(el.camSelect.value) || 0, preset: state.preset });
        setNotice("กำลังสลับกล้อง…", "info", true);
      }
    });
    el.btnUpload.addEventListener("click", () => {
      if (!state.ready) { toast("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", "info"); return; }
      if (!state.sourceBusy) el.fileInput.click();
    });
    el.fileInput.addEventListener("change", () => {
      const f = el.fileInput.files && el.fileInput.files[0];
      el.fileInput.value = "";
      if (f) void uploadSource(f, f.name);
    });
    el.btnCaptureSource.addEventListener("click", captureFromCamera);
    el.btnClearSource.addEventListener("click", () => void clearSource());
    el.btnCopyUrl.addEventListener("click", () => void copyPhoneUrl());

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        if (state.running && !state.paused) {
          state.autoPaused = true;
          setPaused(true);
        }
      } else if (state.autoPaused) {
        state.autoPaused = false;
        if (state.running && state.paused) setPaused(false);
      }
    });
    window.addEventListener("pagehide", () => {
      if (state.running || state.connecting) stopSession();
    });
    document.addEventListener("fullscreenchange", () => syncUI());
  }

  function init() {
    if (state.mode !== "browser" && state.mode !== "server") state.mode = "browser";
    bindEvents();
    // Initial camera select placeholder (populated by scanCameras when needed).
    if (!el.camSelect.options.length) {
      const o = document.createElement("option");
      o.value = "0";
      o.textContent = "กล้อง #0 (ค่าเริ่มต้น)";
      el.camSelect.appendChild(o);
    }
    resetStatsDisplay();
    syncUI();
    void loadInfo(true);
    state.statsTimer = setInterval(tickStats, 400);
    if (state.mode === "server") void scanCameras(false);
    setupIdleHide();
  }

  // While a stream plays, fade the chips and transport out after a few
  // seconds without pointer/touch/keyboard activity over the stage (and hide
  // the cursor), so the picture is unobstructed; any movement brings them back.
  function setupIdleHide() {
    const stage = el.stageWrap;
    let timer = 0;
    const show = () => {
      if (stage.dataset.idle === "1") stage.dataset.idle = "0";
      clearTimeout(timer);
      timer = setTimeout(() => {
        const watching = state.running && !state.paused && state.hasFrame;
        const hovering = stage.querySelector(".transport:hover, .transport :focus-visible");
        if (watching && !hovering) stage.dataset.idle = "1";
        else show();
      }, 2600);
    };
    for (const ev of ["pointermove", "pointerdown", "touchstart", "keydown"]) {
      stage.addEventListener(ev, show, { passive: true });
    }
    stage.addEventListener("focusin", show);
    // Bring the controls back by themselves when playback pauses or stops.
    setInterval(() => {
      if (stage.dataset.idle === "1" && !(state.running && !state.paused && state.hasFrame)) show();
    }, 400);
    show();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
