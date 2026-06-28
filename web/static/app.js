/** AI 摄影 Coach — Web 完整客户端 */
const RADAR_LABELS = ["美学", "曝光", "色彩", "构图", "清晰度", "水平"];

const state = {
  file: null,
  uploadId: null,
  analysis: null,
  originalB64: null,
  currentB64: null,
  history: [],
  recipeSteps: [],
  excludedRefs: new Set(),
  vlmText: "",
  pendingPreviews: [],
  previewRadar: null,
  loadedRecipe: null,
  charts: {},
  developParams: {},
  developBaseB64: null,
  developReportParams: null,
  developPreviewB64: null,
  developSchema: null,
  developBusy: false,
  compareSingle: true,
  editModule: "ai",
  wbEyedropActive: false,
  curveSets: null,
  curveChannel: "l",
  curveRgbLink: false,
  developHistogram: null,
  histogramSource: "base",
  curveDrag: null,
};

const DEFAULT_CURVE = [[0, 0], [64, 64], [128, 128], [192, 192], [255, 255]];
const CURVE_CHANNEL_META = {
  l: { label: "亮度", color: "#b4c8e8", histKey: "l" },
  r: { label: "红", color: "#e85c5c", histKey: "r" },
  g: { label: "绿", color: "#5cd68a", histKey: "g" },
  b: { label: "蓝", color: "#5c9ae8", histKey: "b" },
};

const $ = (id) => document.getElementById(id);

function setStatus(msg) { $("status").textContent = msg; }

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("json")) {
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
    return data;
  }
  if (!res.ok) throw new Error(await res.text());
  return res.text();
}

function b64Url(b64) {
  const s = String(b64 || "").trim();
  if (!s) return "";
  if (s.startsWith("data:")) return s;
  return `data:image/jpeg;base64,${s}`;
}

function currentB64() {
  if (state.currentB64) return state.currentB64;
  if (state.history.length) return state.history[state.history.length - 1].b64;
  return state.originalB64;
}

function pushHistory(label, b64, recipeEntry = null) {
  if (!b64 || !String(b64).trim()) {
    setStatus("预览图为空，未应用");
    return;
  }
  state.history.push({ label, b64, recipeEntry });
  if (recipeEntry) state.recipeSteps.push(recipeEntry);
  state.currentB64 = b64;
  renderHistory();
  showEditPreview(b64);
  refreshDevelopBase();
  goEditSection();
  $("btnUndo").disabled = state.history.length === 0;
  $("btnResetEdit").disabled = state.history.length === 0;
  enableEditTools(true);
}

function goEditSection() {
  location.hash = "sec-edit";
}

function setCompareMode(single) {
  state.compareSingle = single;
  const cmp = $("editCompare");
  const btn = $("btnCompareToggle");
  if (cmp) cmp.classList.toggle("edit-compare--single", single);
  if (btn) btn.textContent = single ? "并排对比" : "单图预览";
}

function scrollToEditCompare() {
  const cmp = $("editCompare");
  if (!cmp) return;
  cmp.classList.add("show");
  goEditSection();
}

function showEditPreview(b64) {
  const s = String(b64 || "").trim();
  if (!s) return;
  const afterUrl = b64Url(s);
  const imgAfter = $("imgAfter");
  const imgMain = $("imgMain");
  if (imgAfter) imgAfter.src = afterUrl;
  if (imgMain) {
    imgMain.src = afterUrl;
    imgMain.classList.add("show");
  }
  const ph = $("phMain");
  if (ph) ph.style.display = "none";
  const orig = state.originalB64;
  if (orig) {
    const imgBefore = $("imgBefore");
    if (imgBefore) imgBefore.src = b64Url(orig);
  }
  const cmp = $("editCompare");
  if (cmp) cmp.classList.add("show");
}

function updateEditImages() {
  const cur = currentB64();
  if (!cur || !String(cur).trim()) return;
  showEditPreview(cur);
}

function renderHistory() {
  const ul = $("historyList");
  ul.innerHTML = '<li data-i="-1">原图</li>';
  const cur = currentB64();
  state.history.forEach((h, i) => {
    const li = document.createElement("li");
    li.textContent = `步骤${i + 1}: ${h.label}`;
    li.dataset.i = String(i);
    if (h.b64 === cur) li.classList.add("active");
    ul.appendChild(li);
  });
  if (cur === state.originalB64) {
    ul.querySelector('li[data-i="-1"]')?.classList.add("active");
  }
  ul.querySelectorAll("li").forEach((li) => {
    li.onclick = () => jumpHistory(parseInt(li.dataset.i, 10));
  });
}

function jumpHistory(i) {
  if (i < 0) {
    state.currentB64 = state.originalB64;
  } else {
    state.currentB64 = state.history[i].b64;
  }
  renderHistory();
  updateEditImages();
  refreshDevelopBase();
}

function makeRadar(canvasId, radar, color = "#5b9cf5") {
  const el = $(canvasId);
  if (!el) return;
  if (state.charts[canvasId]) state.charts[canvasId].destroy();
  const vals = RADAR_LABELS.map((k) => radar[k] ?? 5);
  state.charts[canvasId] = new Chart(el.getContext("2d"), {
    type: "radar",
    data: {
      labels: RADAR_LABELS,
      datasets: [{ data: vals, backgroundColor: color + "40", borderColor: color, borderWidth: 2, pointRadius: 3 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0, max: 10, ticks: { stepSize: 2, color: "#666" },
          grid: { color: "#353b48" },
          pointLabels: { color: "#c8ccd2", font: { family: "Noto Sans SC", size: 12 } },
        },
      },
      plugins: { legend: { display: false } },
    },
  });
}

function renderAnalysis(data) {
  state.analysis = data;
  state.uploadId = data.upload_id;
  state.originalB64 = data.original_b64 || data.preview_b64;
  state.currentB64 = state.originalB64;
  state.history = [];
  state.recipeSteps = [];
  state.excludedRefs = new Set();
  state.previewRadar = null;
  state.vlmText = "";

  if (data.preview_b64) {
    $("imgMain").src = b64Url(data.preview_b64);
    $("imgMain").classList.add("show");
    $("phMain").style.display = "none";
  }
  const devCard = $("developReportCard");
  if (devCard) devCard.hidden = true;
  state.developReportParams = null;
  const loadBtn = $("btnDevelopLoadReport");
  if (loadBtn) { loadBtn.hidden = true; loadBtn.disabled = true; }
  state.aiToolBeforeB64 = null;
  resetDevelopParams();
  syncDevelopSliderUI();
  refreshDevelopBase();
  enableDevelopPanel(true);
  switchEditModule("ai");

  $("scoreMain").textContent = data.aesthetic_score != null ? data.aesthetic_score.toFixed(2) : "—";
  $("sceneMain").textContent = data.scene_zh ? `场景 · ${data.scene_zh}` : "";
  $("reportText").textContent = data.coach_text || "";
  $("vlmText").textContent = "点击「生成点评」";
  makeRadar("radarMain", data.radar || {});
  if (data.radar) makeRadar("radarOrig", data.radar);

  if (data.exif?.summary) {
    const tips = (data.exif.tips || []).map((t) => `• ${t}`).join("\n");
    $("exifBox").textContent = `拍摄参数：${data.exif.summary}${tips ? "\n" + tips : ""}`;
  } else $("exifBox").textContent = "";

  renderRefs(data.references || []);
  renderActions(data.actions || []);

  $("btnRefreshRefs").disabled = !data.has_retrieval;
  $("btnVlm").disabled = !state.uploadId;
  $("btnExportMd").disabled = false;
  $("btnExportXmp").disabled = !state.uploadId;
  $("btnSaveSession").disabled = false;
  $("btnApplyInstr").disabled = false;
  $("btnAiEdit").disabled = false;
  $("btnLut3d").disabled = false;
  $("btnPix2pix").disabled = false;
  enableEditTools(false);
  updateEditImages();
  $("editScoreLine").textContent = "";
  $("editDeltaLine").textContent = "";
  if (state.charts.radarPrev) { state.charts.radarPrev.destroy(); delete state.charts.radarPrev; }
}

function bestGradeReference() {
  const refs = state.analysis?.references || [];
  for (const r of refs) {
    if (String(r.ref_type || "").startsWith("user") && r.path) return r.path;
  }
  for (const r of refs) {
    if (r.same_scene && r.path) return r.path;
  }
  return refs[0]?.path || "";
}

function aiProgressMessages(goal) {
  const g = goal || "";
  if (/裁|切|框|特写/.test(g) && /猫|狗|人|后面|远处/.test(g)) {
    return ["正在理解你要裁哪只…", "在画面里定位目标…", "生成几种特写裁切…"];
  }
  if (/调色|色调|色彩/.test(g)) {
    return ["正在理解调色方向…", "匹配参考图与预设…", "生成几种色调方案…"];
  }
  if (/拉直|摆正|不直|倾斜/.test(g)) {
    return ["正在理解构图意图…", "检测地平线…", "生成预览方案…"];
  }
  return ["正在理解你的描述…", "规划编辑步骤…", "生成预览方案…"];
}

let _aiProgressTimer = null;
function startAiProgress(goal) {
  stopAiProgress();
  const msgs = aiProgressMessages(goal);
  let i = 0;
  $("aiCoachPlan").textContent = msgs[0];
  _aiProgressTimer = setInterval(() => {
    i = Math.min(i + 1, msgs.length - 1);
    $("aiCoachPlan").textContent = msgs[i];
  }, 2400);
}
function stopAiProgress() {
  if (_aiProgressTimer) {
    clearInterval(_aiProgressTimer);
    _aiProgressTimer = null;
  }
}

function showDevelopReport(report) {
  if (!report) return;
  let text = "";
  if (typeof report === "string") {
    text = report;
  } else if (typeof report === "object") {
    text = report.text || report.summary || "";
    if (!text && Array.isArray(report.lines) && report.lines.length) {
      text = report.lines.join("\n");
    }
  }
  if (!text) return;
  const body = $("developReport");
  const card = $("developReportCard");
  if (body) body.textContent = text;
  if (card) card.hidden = false;
  if (typeof report === "object" && report?.params && typeof report.params === "object") {
    state.developReportParams = report.params;
    const loadBtn = $("btnDevelopLoadReport");
    if (loadBtn) {
      loadBtn.hidden = false;
      loadBtn.disabled = false;
    }
  }
  const adv = $("advancedLine");
  if (adv) adv.textContent = text.slice(0, 600) + (text.length > 600 ? "…（完整内容见调色报告）" : "");
  goEditSection();
}

function switchEditModule(mod) {
  state.editModule = mod;
  document.querySelectorAll(".lr-mod-btn").forEach((btn) => {
    const on = btn.dataset.mod === mod;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  const ai = $("lrModAi");
  const dev = $("lrModDevelop");
  if (ai) {
    ai.hidden = mod !== "ai";
    ai.classList.toggle("active", mod === "ai");
  }
  if (dev) {
    dev.hidden = mod !== "develop";
    dev.classList.toggle("active", mod === "develop");
  }
  if (mod === "develop") {
    refreshDevelopBase();
    refreshDevelopHistogram();
    scheduleDevelopPreview();
  }
}

/** 手动将 Develop 参数载入微调滑块（AI 工具不会自动同步） */
function importDevelopParams(params, opts = {}) {
  if (!params || typeof params !== "object") return false;
  const keys = developKeys();
  if (!keys.length) return false;

  keys.forEach((k) => {
    state.developParams[k] = params[k] != null ? Number(params[k]) || 0 : 0;
  });
  state.developReportParams = params;

  if (opts.beforeB64) state.developBaseB64 = opts.beforeB64;
  else if (opts.refreshBase !== false) refreshDevelopBase();

  syncDevelopSliderUI();
  scheduleDevelopPreview();

  if (opts.switchModule !== false) switchEditModule("develop");

  const loadBtn = $("btnDevelopLoadReport");
  if (loadBtn && Object.keys(params).length) {
    loadBtn.hidden = false;
    loadBtn.disabled = false;
  }

  const hint = opts.hint || "参数已载入微调面板";
  $("developPreviewLine").textContent = hint;
  if (opts.status) setStatus(opts.status);
  return true;
}

function afterAiColorTool(_beforeB64, _afterB64, developReport, label) {
  if (developReport) showDevelopReport(developReport);
  switchEditModule("ai");
  if (label) setStatus(`${label} 完成 · 如需手动调色请切到「② 微调」`);
  return true;
}

let _developTimer = null;

function developKeys() {
  const keys = [];
  (state.developSchema?.sections || []).forEach((sec) => {
    if (sec.type === "toggle" && sec.key) keys.push(sec.key);
    (sec.items || []).forEach((it) => keys.push(it.key));
  });
  return keys;
}

function developValueActive(key, val) {
  const v = Number(val) || 0;
  if (key === "exposure") return Math.abs(v) >= 0.02;
  if (key === "treatment_bw") return v >= 0.5;
  return Math.abs(v) >= 0.5;
}

function defaultCurveSet() {
  return DEFAULT_CURVE.map(([x, y]) => ({ x, y }));
}

function resetCurveSets() {
  state.curveSets = {
    l: defaultCurveSet(),
    r: defaultCurveSet(),
    g: defaultCurveSet(),
    b: defaultCurveSet(),
  };
}

function currentCurvePoints() {
  if (!state.curveSets) resetCurveSets();
  return state.curveSets[state.curveChannel];
}

function syncRgbCurves(fromChannel) {
  if (!state.curveRgbLink || fromChannel === "l") return;
  const pts = state.curveSets[fromChannel].map((p) => ({ x: p.x, y: p.y }));
  ["r", "g", "b"].forEach((ch) => {
    if (ch !== fromChannel) state.curveSets[ch] = pts.map((p) => ({ x: p.x, y: p.y }));
  });
}

function curvePointsPayloadForChannel(points) {
  if (!points?.length) return null;
  const changed = points.length !== DEFAULT_CURVE.length
    || points.some((p, i) => {
      const d = DEFAULT_CURVE[i] || [p.x, p.x];
      return Math.abs(p.x - d[0]) > 1.5 || Math.abs(p.y - d[1]) > 1.5;
    });
  if (!changed) return null;
  return points.map((p) => [Math.round(p.x), Math.round(p.y)]);
}

function curvePointsPayload() {
  const out = {};
  const keys = [
    ["l", "curve_points_l"],
    ["r", "curve_points_r"],
    ["g", "curve_points_g"],
    ["b", "curve_points_b"],
  ];
  keys.forEach(([ch, key]) => {
    const cp = curvePointsPayloadForChannel(state.curveSets?.[ch]);
    if (cp) {
      out[key] = cp;
      if (ch === "l") out.curve_points = cp;
    }
  });
  return out;
}

function updateCurveHistLabel() {
  const el = document.querySelector(".curve-hist-label");
  if (!el) return;
  el.textContent = state.histogramSource === "preview"
    ? "直方图 · 当前预览"
    : "直方图 · 底图";
}

function resetDevelopParams() {
  developKeys().forEach((k) => { state.developParams[k] = 0; });
  resetCurveSets();
}

function formatDevelopVal(key, val) {
  const n = Number(val) || 0;
  if (key === "treatment_bw") return n >= 0.5 ? "开" : "关";
  if (key === "exposure") return (n >= 0 ? "+" : "") + n.toFixed(2);
  if (Math.abs(n) < 0.5) return "0";
  return (n > 0 ? "+" : "") + String(Math.round(n));
}

function activeDevelopParams() {
  const out = {};
  developKeys().forEach((k) => {
    const v = Number(state.developParams[k]) || 0;
    if (developValueActive(k, v)) out[k] = v;
  });
  const cp = curvePointsPayload();
  Object.assign(out, cp);
  return out;
}

function refreshDevelopBase() {
  state.developBaseB64 = currentB64() || state.originalB64 || null;
  $("developPreviewLine").textContent = state.developBaseB64
    ? "调色底图：当前预览（可点「更新底图」切换）"
    : "";
  refreshDevelopHistogram();
}

function syncDevelopSliderUI() {
  developKeys().forEach((key) => {
    const val = Number(state.developParams[key]) || 0;
    const toggle = document.getElementById(`dev_${key}`);
    if (toggle && toggle.type === "checkbox") {
      toggle.checked = val >= 0.5;
      return;
    }
    const row = document.querySelector(`.develop-row[data-key="${key}"]`);
    if (!row) return;
    const range = row.querySelector('input[type="range"]');
    const num = row.querySelector(".develop-val");
    if (range) range.value = String(val);
    if (num) {
      num.textContent = formatDevelopVal(key, val);
      num.classList.toggle("active", developValueActive(key, val));
    }
  });
}

function appendDevelopSlider(box, it) {
  state.developParams[it.key] = 0;
  const row = document.createElement("div");
  row.className = "develop-row";
  row.dataset.key = it.key;
  row.innerHTML = `
    <label for="dev_${it.key}">${it.label}</label>
    <input type="range" id="dev_${it.key}" min="${it.min}" max="${it.max}" step="${it.step}" value="0" />
    <span class="develop-val" data-key="${it.key}">0</span>`;
  const range = row.querySelector("input");
  range.addEventListener("input", () => {
    state.developParams[it.key] = parseFloat(range.value);
    syncDevelopSliderUI();
    scheduleDevelopPreview();
  });
  range.addEventListener("dblclick", () => {
    state.developParams[it.key] = 0;
    syncDevelopSliderUI();
    scheduleDevelopPreview();
  });
  box.appendChild(row);
}

function applyWbPreset(label, temp, tint, auto) {
  const base = state.developBaseB64 || currentB64() || state.originalB64;
  if (auto && base) {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      const d = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let r = 0; let g = 0; let b = 0; let n = 0;
      for (let i = 0; i < d.length; i += 16) {
        r += d[i]; g += d[i + 1]; b += d[i + 2]; n += 1;
      }
      r /= n; g /= n; b /= n;
      const avg = (r + g + b) / 3;
      state.developParams.temperature = Math.round(Math.max(-100, Math.min(100, (r - b) * 0.45)));
      state.developParams.tint = Math.round(Math.max(-100, Math.min(100, (g - avg) * 0.55)));
      syncDevelopSliderUI();
      scheduleDevelopPreview();
      setStatus(`白平衡 · ${label}`);
    };
    img.src = b64Url(base);
    return;
  }
  state.developParams.temperature = temp;
  state.developParams.tint = tint;
  syncDevelopSliderUI();
  scheduleDevelopPreview();
  setStatus(`白平衡 · ${label}`);
}

function stopWbEyedrop() {
  state.wbEyedropActive = false;
  const img = $("imgAfter");
  if (img) {
    img.style.cursor = "";
    img.onclick = null;
  }
}

function startWbEyedrop() {
  stopWbEyedrop();
  state.wbEyedropActive = true;
  $("developPreviewLine").textContent = "白平衡吸管：请点击左侧预览图中的中性灰区域";
  const img = $("imgAfter");
  if (!img) return;
  img.style.cursor = "crosshair";
  img.onclick = (e) => {
    if (!state.wbEyedropActive) return;
    const rect = img.getBoundingClientRect();
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const x = Math.max(0, Math.min(canvas.width - 1, Math.round((e.clientX - rect.left) / rect.width * canvas.width)));
    const y = Math.max(0, Math.min(canvas.height - 1, Math.round((e.clientY - rect.top) / rect.height * canvas.height)));
    const p = ctx.getImageData(x, y, 1, 1).data;
    const r = p[0]; const g = p[1]; const b = p[2];
    const avg = (r + g + b) / 3;
    state.developParams.temperature = Math.round(Math.max(-100, Math.min(100, (r - b) * 0.55)));
    state.developParams.tint = Math.round(Math.max(-100, Math.min(100, (g - avg) * 0.65)));
    stopWbEyedrop();
    syncDevelopSliderUI();
    scheduleDevelopPreview();
    $("developPreviewLine").textContent = `吸管白平衡：色温 ${state.developParams.temperature} · 色调 ${state.developParams.tint}`;
  };
}

async function refreshDevelopHistogram() {
  const base = state.developBaseB64 || currentB64() || state.originalB64;
  if (!base) return;
  try {
    const res = await api("/api/develop-histogram", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: base, params: {} }),
    });
    state.developHistogram = res.histogram;
    state.histogramSource = "base";
    updateCurveHistLabel();
    drawCurveCanvases();
  } catch (_) { /* ignore */ }
}

function curveCanvasMap(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const x = (clientX - rect.left) / rect.width * 255;
  const y = 255 - (clientY - rect.top) / rect.height * 255;
  return { x: Math.max(0, Math.min(255, x)), y: Math.max(0, Math.min(255, y)) };
}

function drawCurveCanvases() {
  const hist = document.querySelector(".curve-hist-canvas");
  const edit = document.querySelector(".curve-edit-canvas");
  if (!edit) return;
  const w = edit.width;
  const h = edit.height;

  if (hist) {
    const hctx = hist.getContext("2d");
    hctx.clearRect(0, 0, hist.width, hist.height);
    hctx.fillStyle = "#12151c";
    hctx.fillRect(0, 0, hist.width, hist.height);
    const hg = state.developHistogram;
    if (hg) {
      [["r", "rgba(220,80,80,0.35)"], ["g", "rgba(80,200,120,0.35)"], ["b", "rgba(80,140,220,0.35)"]].forEach(([k, col]) => {
        const bins = hg[k];
        if (!bins) return;
        hctx.fillStyle = col;
        for (let i = 0; i < 256; i++) {
          const bh = bins[i] * (hist.height - 4);
          hctx.fillRect(i / 255 * hist.width, hist.height - bh, Math.max(1, hist.width / 256), bh);
        }
      });
    }
  }

  const ctx = edit.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0d1016";
  ctx.fillRect(0, 0, w, h);

  const CURVE_HIST_OVERLAY = { l: "rgba(180,190,210,0.12)", r: "rgba(220,80,80,0.15)", g: "rgba(80,200,120,0.15)", b: "rgba(80,140,220,0.15)" };
  if (state.developHistogram) {
    const histKey = (CURVE_CHANNEL_META[state.curveChannel] || CURVE_CHANNEL_META.l).histKey;
    const bins = state.developHistogram[histKey];
    if (bins) {
      ctx.fillStyle = CURVE_HIST_OVERLAY[histKey] || CURVE_HIST_OVERLAY.l;
      for (let i = 0; i < 256; i++) {
        const bh = bins[i] * (h - 8);
        ctx.fillRect(i / 255 * w, h - bh, Math.max(1, w / 256), bh);
      }
    }
  }

  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(w, 0);
  ctx.stroke();

  const pts = currentCurvePoints();
  const curveColor = (CURVE_CHANNEL_META[state.curveChannel] || CURVE_CHANNEL_META.l).color;
  if (pts.length >= 2) {
    ctx.strokeStyle = curveColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const px = p.x / 255 * w;
      const py = h - p.y / 255 * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  pts.forEach((p, i) => {
    const px = p.x / 255 * w;
    const py = h - p.y / 255 * h;
    ctx.fillStyle = i === 0 || i === pts.length - 1 ? curveColor : curveColor;
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1;
    ctx.stroke();
  });
}

function bindCurveEditor(wrap) {
  resetCurveSets();
  const canvas = wrap.querySelector(".curve-edit-canvas");
  const btnReset = wrap.querySelector("#btnCurveReset");
  const tabs = wrap.querySelectorAll(".curve-channel-tab");
  const linkCb = wrap.querySelector("#curveRgbLink");

  const setChannel = (ch) => {
    state.curveChannel = ch;
    tabs.forEach((btn) => btn.classList.toggle("active", btn.dataset.ch === ch));
    drawCurveCanvases();
  };

  tabs.forEach((btn) => {
    btn.onclick = () => setChannel(btn.dataset.ch);
  });

  if (linkCb) {
    linkCb.checked = state.curveRgbLink;
    linkCb.onchange = () => {
      state.curveRgbLink = linkCb.checked;
      if (state.curveRgbLink && state.curveChannel !== "l") {
        syncRgbCurves(state.curveChannel);
        drawCurveCanvases();
        scheduleDevelopPreview();
      }
    };
  }

  if (btnReset) btnReset.onclick = () => {
    if (state.curveRgbLink && state.curveChannel !== "l") {
      ["r", "g", "b"].forEach((ch) => { state.curveSets[ch] = defaultCurveSet(); });
    } else {
      state.curveSets[state.curveChannel] = defaultCurveSet();
    }
    drawCurveCanvases();
    scheduleDevelopPreview();
  };

  const nearestPoint = (x, y) => {
    const pts = currentCurvePoints();
    let best = -1;
    let bestD = 16;
    pts.forEach((p, i) => {
      const d = Math.hypot(p.x - x, p.y - y);
      if (d < bestD) { bestD = d; best = i; }
    });
    return best;
  };

  canvas.addEventListener("mousedown", (e) => {
    const { x, y } = curveCanvasMap(canvas, e.clientX, e.clientY);
    const i = nearestPoint(x, y);
    if (i >= 0) state.curveDrag = i;
  });
  window.addEventListener("mousemove", (e) => {
    if (state.curveDrag == null) return;
    const { x, y } = curveCanvasMap(canvas, e.clientX, e.clientY);
    const i = state.curveDrag;
    const pts = currentCurvePoints();
    const p = pts[i];
    if (i === 0) p.x = 0;
    else if (i === pts.length - 1) p.x = 255;
    else p.x = Math.max(pts[i - 1].x + 2, Math.min(pts[i + 1].x - 2, x));
    p.y = y;
    if (state.curveRgbLink && state.curveChannel !== "l") syncRgbCurves(state.curveChannel);
    drawCurveCanvases();
  });
  window.addEventListener("mouseup", () => {
    if (state.curveDrag != null) {
      state.curveDrag = null;
      scheduleDevelopPreview();
    }
  });

  canvas.addEventListener("dblclick", (e) => {
    if (e.button !== 0) return;
    const { x, y } = curveCanvasMap(canvas, e.clientX, e.clientY);
    const pts = currentCurvePoints();
    if (pts.length >= 9) return;
    const ins = pts.findIndex((p) => p.x > x);
    const idx = ins < 0 ? pts.length - 1 : Math.max(1, ins);
    pts.splice(idx, 0, { x, y });
    if (state.curveRgbLink && state.curveChannel !== "l") syncRgbCurves(state.curveChannel);
    drawCurveCanvases();
    scheduleDevelopPreview();
  });

  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    const { x, y } = curveCanvasMap(canvas, e.clientX, e.clientY);
    const pts = currentCurvePoints();
    const i = nearestPoint(x, y);
    if (i <= 0 || i >= pts.length - 1) return;
    pts.splice(i, 1);
    if (state.curveRgbLink && state.curveChannel !== "l") syncRgbCurves(state.curveChannel);
    drawCurveCanvases();
    scheduleDevelopPreview();
  });

  updateCurveHistLabel();
  drawCurveCanvases();
}

function mountCurveEditor(container) {
  const wrap = document.createElement("div");
  wrap.className = "curve-editor-wrap";
  wrap.innerHTML = `
    <div class="curve-channel-bar">
      <div class="curve-channel-tabs">
        <button type="button" class="curve-channel-tab active" data-ch="l">亮度</button>
        <button type="button" class="curve-channel-tab" data-ch="r">红</button>
        <button type="button" class="curve-channel-tab" data-ch="g">绿</button>
        <button type="button" class="curve-channel-tab" data-ch="b">蓝</button>
      </div>
      <label class="curve-rgb-link"><input type="checkbox" id="curveRgbLink" /> RGB 联动</label>
    </div>
    <div class="curve-hist-label muted">直方图 · 底图</div>
    <canvas class="curve-hist-canvas" width="300" height="72" aria-label="直方图"></canvas>
    <canvas class="curve-edit-canvas" width="300" height="180" aria-label="色调曲线"></canvas>
    <div class="curve-toolbar">
      <button type="button" class="btn btn-ghost btn-sm" id="btnCurveReset">重置当前通道</button>
      <span class="muted curve-hint">拖拽控制点 · 双击添加 · 右键删点</span>
    </div>`;
  container.appendChild(wrap);
  bindCurveEditor(wrap);
}

function renderDevelopSliders(schema) {
  state.developSchema = schema;
  resetDevelopParams();
  const box = $("developSliders");
  if (!box || !schema?.sections) return;
  box.innerHTML = "";
  schema.sections.forEach((sec) => {
    if (sec.coming_soon) {
      const head = document.createElement("div");
      head.className = "develop-section develop-section-static";
      head.textContent = sec.title;
      box.appendChild(head);
      const ph = document.createElement("div");
      ph.className = "develop-coming-soon";
      ph.innerHTML = `<span class="develop-badge">正在开发</span>${sec.note ? `<p class="muted">${sec.note}</p>` : ""}`;
      box.appendChild(ph);
      return;
    }

    const fold = document.createElement("details");
    fold.className = "develop-fold";
    fold.open = sec.defaultOpen !== false;
    const sum = document.createElement("summary");
    sum.className = "develop-section";
    sum.textContent = sec.title;
    fold.appendChild(sum);
    const body = document.createElement("div");
    body.className = "develop-fold-body";

    if (sec.type === "toggle" && sec.key) {
      state.developParams[sec.key] = 0;
      const row = document.createElement("label");
      row.className = "develop-toggle";
      row.innerHTML = `<input type="checkbox" id="dev_${sec.key}" /> ${sec.label || "启用"}`;
      row.querySelector("input").addEventListener("change", (ev) => {
        state.developParams[sec.key] = ev.target.checked ? 1 : 0;
        scheduleDevelopPreview();
      });
      body.appendChild(row);
    }

    if (sec.type === "wb_panel") {
      const presets = document.createElement("div");
      presets.className = "wb-presets";
      [
        ["自动", 0, 0, true],
        ["日光", 18, 0],
        ["阴天", 28, 2],
        ["阴影", 35, 0],
        ["钨丝灯", -28, -4],
        ["荧光", -8, -8],
      ].forEach(([label, temp, tint, auto]) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-ghost btn-sm";
        btn.textContent = label;
        btn.onclick = () => applyWbPreset(label, temp, tint, auto);
        presets.appendChild(btn);
      });
      body.appendChild(presets);
      const eyedrop = document.createElement("button");
      eyedrop.type = "button";
      eyedrop.className = "btn btn-ghost btn-sm wb-eyedrop-btn";
      eyedrop.textContent = "吸管（点预览图）";
      eyedrop.onclick = () => startWbEyedrop();
      body.appendChild(eyedrop);
    }

    if (sec.type === "curve_editor") {
      mountCurveEditor(body);
    }

    (sec.items || []).forEach((it) => appendDevelopSlider(body, it));
    fold.appendChild(body);
    box.appendChild(fold);
  });
}

function scheduleDevelopPreview() {
  clearTimeout(_developTimer);
  _developTimer = setTimeout(previewDevelopSliders, 200);
}

async function previewDevelopSliders() {
  if (state.developBusy) return;
  const base = currentB64() || state.developBaseB64 || state.originalB64;
  if (!base) return;
  const params = activeDevelopParams();
  if (!Object.keys(params).length) {
    state.developPreviewB64 = null;
    showEditPreview(base);
    $("developPreviewLine").textContent = "所有滑块为 0 · 显示底图";
    await refreshDevelopHistogram();
    return;
  }
  state.developBusy = true;
  $("developPreviewLine").textContent = "预览更新中…";
  try {
    const res = await api("/api/develop-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: base, params }),
    });
    state.developPreviewB64 = res.preview_b64;
    showEditPreview(res.preview_b64);
    if (res.histogram) {
      state.developHistogram = res.histogram;
      state.histogramSource = "preview";
      updateCurveHistLabel();
      drawCurveCanvases();
    }
    $("developPreviewLine").textContent = (res.steps || []).join("；") || "Develop 预览";
  } catch (e) {
    $("developPreviewLine").textContent = "预览失败: " + e.message;
  } finally {
    state.developBusy = false;
  }
}

function loadDevelopFromReport() {
  const p = state.developReportParams;
  if (!p) return alert("暂无可载入的报告参数");
  importDevelopParams(p, {
    hint: "已从报告重新载入参数",
    status: "已载入 Develop 参数",
  });
}

function enableDevelopPanel(on) {
  ["btnDevelopApply", "btnDevelopReset", "btnDevelopBase"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = !on;
  });
}

function applyDevelopSliders() {
  const params = activeDevelopParams();
  if (!params || !Object.keys(params).length) return alert("请先拖动滑块");
  const b64 = state.developPreviewB64;
  if (!b64) return alert("请等待预览生成");
  const entry = {
    kind: "develop",
    label: "Develop 滑块",
    options: { tool_steps: [{ tool: "develop", args: { ...params } }] },
  };
  pushHistory("Develop 滑块", b64, entry);
  resetDevelopParams();
  syncDevelopSliderUI();
  refreshDevelopBase();
  state.developPreviewB64 = null;
  state.developReportParams = null;
  state.aiToolBeforeB64 = null;
  switchEditModule("ai");
  const loadBtn = $("btnDevelopLoadReport");
  if (loadBtn) loadBtn.hidden = true;
  $("developPreviewLine").textContent = "已应用 · 滑块已重置";
  $("stepsLine").textContent = entry.options.tool_steps[0] ? "Develop 手动调色" : "";
  setStatus("Develop 调色已应用");
  if ($("chkAutoAnalyze").checked) analyzePreview();
}

function renderRefs(refs) {
  const grid = $("refsGrid");
  grid.innerHTML = "";
  if (!refs.length) {
    grid.innerHTML = '<p class="muted">暂无参考图（请确认已分析且检索库可用）</p>';
    return;
  }
  const canStyle = Boolean(state.originalB64 || currentB64());
  refs.forEach((r) => {
    if (r.path) state.excludedRefs.add(r.path);
    let tag = "";
    if (String(r.ref_type || "").startsWith("user")) tag = "我的参考";
    else if (r.same_scene) tag = "同场景";
    else if (r.ref_type === "inspire") tag = "灵感";
    const div = document.createElement("div");
    div.className = "ref-item ref-clickable";
    div.setAttribute("role", "button");
    div.tabIndex = 0;
    div.title = "点击 → 风格迁移（LAB 色彩靠拢 + Swin 选优）";
    const wrap = document.createElement("div");
    wrap.className = "ref-thumb-wrap";
    if (r.thumb_b64) {
      const img = document.createElement("img");
      img.src = b64Url(r.thumb_b64);
      img.alt = "参考图";
      wrap.appendChild(img);
    }
    const badge = document.createElement("span");
    badge.className = "ref-badge";
    badge.textContent = "点击风格迁移";
    wrap.appendChild(badge);
    div.appendChild(wrap);
    const cap = document.createElement("div");
    cap.className = "ref-cap";
    cap.textContent = `AVA ${r.score?.toFixed(1) ?? "—"} · ${r.scene_zh || "—"}${tag ? " · " + tag : ""}`;
    div.appendChild(cap);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-accent btn-sm ref-apply-btn";
    btn.textContent = "风格迁移";
    btn.disabled = !canStyle || !r.path;
    btn.onclick = (e) => { e.stopPropagation(); applyReferenceStyle(r); };
    div.appendChild(btn);
    const trigger = () => applyReferenceStyle(r);
    div.onclick = trigger;
    div.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); trigger(); }
    };
    grid.appendChild(div);
  });
}

async function applyReferenceStyle(ref) {
  const b64 = currentB64() || state.originalB64;
  if (!b64) return alert("请先在「诊断」区上传并分析图片");
  if (!ref.path) return alert("参考图路径缺失，请点击「换一批」重试");
  setStatus("参考图风格迁移中…");
  $("previewChoices").hidden = true;
  state.aiToolBeforeB64 = b64;
  switchEditModule("ai");
  try {
    const res = await api("/api/apply-reference", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: b64,
        reference_path: ref.path,
        diagnosis: diagnosisPayload(),
        top_k: 3,
      }),
    });
    if (res.preview_only && res.previews?.length) {
      renderPreviewChoices(res.previews, (p) => applyPreviewItem(p, p.label || "参考图风格"));
      $("aiCoachPlan").textContent = res.summary;
      setStatus(`风格迁移 · ${res.previews.length} 个方案，预览后点「应用」确认`);
    } else {
      showDevelopReport(res.develop_report);
      setStatus(res.summary || "未能生成参考图方案");
    }
  } catch (e) {
    showDevelopReport("风格迁移失败: " + e.message);
    setStatus("风格迁移失败: " + e.message);
  }
}

function renderActions(actions) {
  const box = $("actionsList");
  box.innerHTML = "";
  if (!actions.length) { box.innerHTML = '<p class="muted">暂无后期建议</p>'; return; }
  actions.forEach((a, i) => {
    const row = document.createElement("div");
    row.className = "action-row";
    row.innerHTML = `<strong>${a.title}</strong><p>${a.reason}</p><button class="btn btn-accent btn-sm" data-i="${i}">应用</button>`;
    row.querySelector("button").onclick = () => applyAction(a);
    box.appendChild(row);
  });
}

function enableEditTools(on) {
  ["btnSavePng", "btnScorePrev", "btnAnalyzePrev", "btnSaveRecipe", "btnApplyRecipe"].forEach((id) => {
    $(id).disabled = !on;
  });
}

function diagnosisPayload() {
  return state.analysis?.diagnosis || {};
}

function renderPreviewChoices(previews, onPick) {
  const box = $("previewChoices");
  if (!previews?.length) {
    box.hidden = true;
    box.innerHTML = "";
    state.pendingPreviews = [];
    return;
  }
  state.pendingPreviews = previews;
  box.hidden = false;
  box.classList.remove("preview-choices--single", "preview-choices--double");
  if (previews.length === 1) box.classList.add("preview-choices--single");
  else if (previews.length === 2) box.classList.add("preview-choices--double");
  const hint = previews.length >= 3
    ? "Swin 选了 Top 方案，点击预览后点「应用」确认："
    : `仅 ${previews.length} 个可行方案，点击预览后点「应用」确认：`;
  box.innerHTML = `<p class="muted">${hint}</p>`;
  previews.forEach((p, i) => {
    const div = document.createElement("div");
    div.className = "preview-choice";
    const sign = p.score_delta >= 0 ? "+" : "";
    div.innerHTML = `
      <img src="${b64Url(p.preview_b64)}" alt="${p.label}" />
      <div class="pcap">${p.label}</div>
      <div class="pscore">美学 ${p.score_before?.toFixed(2)} → ${p.score?.toFixed(2)}（${sign}${p.score_delta?.toFixed(2)}）</div>
      <button type="button" class="btn btn-accent btn-sm pc-apply">应用</button>`;
    div.querySelector("img").onclick = (e) => {
      e.stopPropagation();
      box.querySelectorAll(".preview-choice").forEach((el) => el.classList.remove("selected"));
      div.classList.add("selected");
      if (p.preview_b64) showEditPreview(p.preview_b64);
      if (p.develop_report) showDevelopReport(p.develop_report);
    };
    div.querySelector(".pc-apply").onclick = (e) => {
      e.stopPropagation();
      box.querySelectorAll(".preview-choice").forEach((el) => el.classList.remove("selected"));
      div.classList.add("selected");
      onPick(p, i);
    };
    box.appendChild(div);
  });
  if (previews[0]?.preview_b64) {
    showEditPreview(previews[0].preview_b64);
    box.querySelector(".preview-choice")?.classList.add("selected");
  }
  goEditSection();
}

function applyPreviewItem(p, label) {
  const beforeB64 = state.aiToolBeforeB64 || currentB64() || state.originalB64;
  const stepLabel = label || p.label || "方案";
  pushHistory(stepLabel, p.preview_b64, {
    kind: "options",
    label: stepLabel,
    options: p.edit_options || {},
    steps: p.steps || [],
  });
  afterAiColorTool(beforeB64, p.preview_b64, p.develop_report, stepLabel);
  const stepsText = (p.steps || []).join("；");
  $("stepsLine").textContent = stepsText;
  $("previewChoices").hidden = true;
  setStatus(`已应用：${stepLabel}`);
  scrollToEditCompare();
  if ($("chkAutoAnalyze").checked) analyzePreview();
}

async function applyEdit(opts, label) {
  const b64 = currentB64();
  if (!b64) return;
  const smart = opts.smart_crop || opts.smart_grade || opts.greedy_optimize;
  if (smart) {
    setStatus(`生成 Top 预览：${label}…`);
    const res = await api("/api/edit-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: b64,
        edit_options: opts,
        diagnosis: diagnosisPayload(),
      }),
    });
    if (res.preview_only && res.previews?.length) {
      renderPreviewChoices(res.previews, (p) => applyPreviewItem(p, label));
      setStatus(`请从 ${res.previews.length} 个方案中选择`);
      return;
    }
  }
  setStatus(`编辑中：${label}…`);
  const res = await api("/api/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_b64: b64,
      edit_options: opts,
      diagnosis: diagnosisPayload(),
    }),
  });
  const entry = { kind: "options", label, options: { ...opts } };
  pushHistory(label, res.preview_b64, entry);
  $("stepsLine").textContent = res.steps.join("；");
  setStatus("编辑已应用");
  if ($("chkAutoAnalyze").checked) await analyzePreview();
  location.hash = "sec-edit";
}

async function applyAction(a) {
  await applyEdit(a.edit_options, a.title);
}

async function analyzePreview() {
  const b64 = currentB64();
  if (!b64 || !state.analysis) return;
  $("editDeltaLine").textContent = "预览深度分析中…";
  const res = await api("/api/analyze-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_b64: b64 }),
  });
  state.previewRadar = res.radar;
  makeRadar("radarPrev", res.radar, "#6ecf8a");
  const delta = await api("/api/radar-delta", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      radar_before: state.analysis.radar,
      radar_after: res.radar,
      aesthetic_before: state.analysis.aesthetic_score,
      aesthetic_after: res.aesthetic_score,
    }),
  });
  $("editDeltaLine").textContent = delta.text;
}

// ── 事件 ──
$("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) pickFile(e.target.files[0]); });
document.body.addEventListener("dragover", (e) => e.preventDefault());
document.body.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) pickFile(e.dataTransfer.files[0]);
});

function pickFile(file) {
  state.file = file;
  $("btnAnalyze").disabled = false;
  setStatus(`已选择：${file.name}`);
  const url = URL.createObjectURL(file);
  $("imgMain").src = url;
  $("imgMain").classList.add("show");
  $("phMain").style.display = "none";
}

$("btnAnalyze").addEventListener("click", async () => {
  if (!state.file) return;
  $("btnAnalyze").disabled = true;
  setStatus("分析中（只读）…");
  const fd = new FormData();
  fd.append("file", state.file);
  try {
    const data = await api("/api/analyze", { method: "POST", body: fd });
    renderAnalysis(data);
    setStatus(`分析完成 · 美学 ${data.aesthetic_score?.toFixed(2) ?? "—"}/10`);
  } catch (e) {
    setStatus("分析失败: " + e.message);
  } finally {
    $("btnAnalyze").disabled = false;
  }
});

$("btnRefreshRefs").addEventListener("click", async () => {
  const a = state.analysis;
  if (!a?.retrieval_feat) return;
  setStatus("换一批参考…");
  const res = await api("/api/refresh-refs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      retrieval_feat: a.retrieval_feat,
      scene_label: a.scene_label,
      composition_rules: a.composition_rules,
      exclude_paths: [...state.excludedRefs],
      image_path: a.image_path,
    }),
  });
  a.references = res.references;
  renderRefs(res.references);
  setStatus(`已换一批 · ${res.references.length} 张`);
});

$("btnVlm").addEventListener("click", async () => {
  if (!state.uploadId || !state.analysis) return;
  $("btnVlm").disabled = true;
  $("vlmText").textContent = "加载 Qwen2.5-VL…";
  try {
    const res = await api("/api/vlm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_id: state.uploadId,
        diagnosis: state.analysis.diagnosis,
        references: state.analysis.references,
      }),
    });
    state.vlmText = res.text;
    $("vlmText").textContent = res.text;
  } catch (e) {
    $("vlmText").textContent = "VLM 失败: " + e.message;
  } finally {
    $("btnVlm").disabled = false;
  }
});

$("btnApplyInstr").addEventListener("click", async () => {
  const instr = $("instrInput").value.trim();
  const preset = $("presetSelect").value;
  await applyEdit({ instruction: instr, preset, straighten: false, exposure: false, white_balance: false, clarity: false }, instr || preset);
});

$("btnAiEdit").addEventListener("click", async () => {
  const goal = $("aiGoalInput").value.trim();
  if (!goal) return alert("请先描述你想要的效果");
  const b64 = currentB64() || state.originalB64;
  if (!b64) return alert("请先上传并分析图片");
  if (b64.length < 100) return alert("当前图片数据无效，请重新上传并分析");
  $("btnAiEdit").disabled = true;
  state.aiToolBeforeB64 = currentB64() || state.originalB64;
  startAiProgress(goal);
  $("previewChoices").hidden = true;
  setStatus("AI Coach 生成预览…");
  try {
    const res = await api("/api/ai-edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: b64,
        goal,
        diagnosis: diagnosisPayload(),
        reference_path: bestGradeReference(),
        upload_id: state.uploadId || "",
        preview_only: true,
        top_k: 3,
      }),
    });
    stopAiProgress();
    $("aiCoachPlan").textContent = res.summary;
    if (res.preview_only && res.previews?.length) {
      const src = res.planner_source === "vlm" ? "VLM 规划" : (res.planner_source === "rules" ? "规则理解" : "诊断兜底");
      renderPreviewChoices(res.previews, (p) => {
        $("aiCoachPlan").textContent = res.summary + "\n\n实际步骤： " + (p.steps || []).join("；");
        applyPreviewItem(p, res.label || goal.slice(0, 24));
      });
      setStatus(`已生成 ${res.previews.length} 个方案（${src}），请点击选择`);
    } else {
      $("aiCoachPlan").textContent = res.summary + "\n\n实际步骤： " + (res.steps || []).join("；");
      pushHistory(res.label, res.preview_b64, { kind: "options", label: res.label, options: res.edit_options });
      $("stepsLine").textContent = (res.steps || []).join("；");
      setStatus("AI 改图完成");
      if ($("chkAutoAnalyze").checked) await analyzePreview();
    }
  } catch (e) {
    stopAiProgress();
    $("aiCoachPlan").textContent = "失败: " + e.message;
    setStatus("AI 改图失败");
  } finally {
    $("btnAiEdit").disabled = false;
  }
});

$("btnLut3d").addEventListener("click", async () => {
  const b64 = currentB64();
  if (!b64) return;
  const beforeB64 = b64;
  state.aiToolBeforeB64 = beforeB64;
  $("btnLut3d").disabled = true;
  setStatus("3D-LUT 处理中…");
  try {
    const res = await api("/api/lut3d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64 }),
    });
    pushHistory("3D-LUT", res.preview_b64, { kind: "options", label: "3D-LUT", options: { use_lut3d: true } });
    afterAiColorTool(beforeB64, res.preview_b64, res.develop_report, "3D-LUT");
    $("stepsLine").textContent = (res.steps || []).join("；");
    if ($("chkAutoAnalyze").checked) await analyzePreview();
  } catch (e) {
    setStatus("3D-LUT 失败: " + e.message);
    switchEditModule("ai");
  } finally {
    $("btnLut3d").disabled = false;
  }
});

$("btnPix2pix").addEventListener("click", async () => {
  const b64 = currentB64();
  if (!b64) return;
  if (!confirm("Pix2Pix 为生成式改图，可能明显失真。确定继续？")) return;
  const instr = $("pix2pixInput").value.trim() || "cinematic color grading";
  $("btnPix2pix").disabled = true;
  $("advancedLine").textContent = "Pix2Pix 生成中（较慢）…";
  try {
    const res = await api("/api/pix2pix", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, instruction: instr }),
    });
    pushHistory("Pix2Pix", res.preview_b64, { kind: "options", label: "Pix2Pix", options: { use_generative: true } });
    $("advancedLine").textContent = res.steps.join("；");
    if ($("chkAutoAnalyze").checked) await analyzePreview();
  } catch (e) {
    $("advancedLine").textContent = "失败: " + e.message;
  } finally {
    $("btnPix2pix").disabled = false;
  }
});

$("btnUndo").addEventListener("click", () => {
  if (!state.history.length) return;
  state.history.pop();
  state.recipeSteps.pop();
  state.currentB64 = state.history.length ? state.history.at(-1).b64 : state.originalB64;
  renderHistory();
  updateEditImages();
  refreshDevelopBase();
  $("btnUndo").disabled = state.history.length === 0;
  if (!state.history.length) enableEditTools(false);
});

$("btnResetEdit").addEventListener("click", () => {
  state.history = [];
  state.recipeSteps = [];
  state.currentB64 = state.originalB64;
  renderHistory();
  updateEditImages();
  refreshDevelopBase();
  enableEditTools(false);
  $("compareSlider").classList.remove("show");
  $("editScoreLine").textContent = "";
  $("editDeltaLine").textContent = "";
});

$("btnScorePrev").addEventListener("click", async () => {
  const b64 = currentB64();
  if (!b64) return;
  const res = await api("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_b64: b64 }),
  });
  const orig = state.analysis?.aesthetic_score;
  if (res.score != null && orig != null) {
    const d = res.score - orig;
    $("editScoreLine").textContent = `预览美学 ${res.score.toFixed(2)}（原图 ${orig.toFixed(2)}，${d >= 0 ? "+" : ""}${d.toFixed(2)}）`;
  } else if (res.score != null) {
    $("editScoreLine").textContent = `预览美学 ${res.score.toFixed(2)}/10`;
  }
});

$("btnAnalyzePrev").addEventListener("click", analyzePreview);

$("btnSavePng").addEventListener("click", () => {
  const b64 = currentB64();
  if (!b64) return;
  const a = document.createElement("a");
  a.href = b64Url(b64);
  a.download = "coach_preview.jpg";
  a.click();
});

$("btnSaveRecipe").addEventListener("click", () => {
  if (!state.recipeSteps.length) return alert("无编辑步骤");
  const name = prompt("配方名称", "我的配方") || "我的配方";
  const recipe = { version: 1, name, steps: state.recipeSteps };
  const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "coach_recipe.json";
  a.click();
});

$("recipeInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  state.loadedRecipe = JSON.parse(await f.text());
  alert(`已加载「${state.loadedRecipe.name}」`);
});

$("btnApplyRecipe").addEventListener("click", async () => {
  const recipe = state.loadedRecipe || (state.recipeSteps.length ? { version: 1, name: "当前栈", steps: state.recipeSteps } : null);
  if (!recipe) return alert("请先加载或编辑配方");
  const b64 = currentB64();
  const res = await api("/api/apply-recipe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_b64: b64, recipe }),
  });
  pushHistory(res.name, res.preview_b64);
  $("stepsLine").textContent = res.steps.join("；");
});

$("btnExportMd").addEventListener("click", async () => {
  const a = state.analysis;
  if (!a) return;
  const md = await api("/api/export-md", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: a.filename,
      diagnosis: a.diagnosis,
      coach_text: a.coach_text,
      references: a.references,
      vlm_text: state.vlmText,
      weak_drills: a.weak_drills,
    }),
  });
  const blob = new Blob([md], { type: "text/markdown" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "coach_report.md";
  link.click();
});

$("btnExportXmp").addEventListener("click", async () => {
  const a = state.analysis;
  if (!a || !state.uploadId) return;
  const res = await api("/api/export-xmp", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      upload_id: state.uploadId,
      aesthetic: a.aesthetic_score,
      scene_zh: a.scene_zh,
      coach_summary: a.coach_text?.slice(0, 200) || "",
      radar: a.radar,
    }),
  });
  setStatus(`XMP 已写入：${res.path}`);
});

$("btnSaveSession").addEventListener("click", () => {
  const snap = {
    analysis: state.analysis,
    uploadId: state.uploadId,
    originalB64: state.originalB64,
    currentB64: currentB64(),
    history: state.history,
    vlmText: state.vlmText,
    previewRadar: state.previewRadar,
    filename: state.file?.name,
  };
  const blob = new Blob([JSON.stringify(snap)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "coach_session.json";
  a.click();
});

$("sessionInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const snap = JSON.parse(await f.text());
  if (snap.analysis) renderAnalysis(snap.analysis);
  state.uploadId = snap.uploadId;
  state.history = snap.history || [];
  state.vlmText = snap.vlmText || "";
  state.previewRadar = snap.previewRadar;
  if (snap.originalB64) state.originalB64 = snap.originalB64;
  if (snap.currentB64) state.currentB64 = snap.currentB64;
  renderHistory();
  updateEditImages();
  if (snap.vlmText) $("vlmText").textContent = snap.vlmText;
  if (snap.previewRadar) makeRadar("radarPrev", snap.previewRadar, "#6ecf8a");
  enableEditTools(state.history.length > 0);
});

$("batchInput").addEventListener("change", async (e) => {
  const files = [...e.target.files];
  if (!files.length) return;
  setStatus(`批量分析 ${files.length} 张…`);
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  try {
    const res = await api("/api/batch", { method: "POST", body: fd });
    $("batchCard").hidden = false;
    $("albumText").textContent = res.album_text;
    const tbody = $("batchTable").querySelector("tbody");
    tbody.innerHTML = "";
    res.results.forEach((r, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${i + 1}</td><td>${r.filename}</td><td>${r.aesthetic?.toFixed(2) ?? "—"}</td><td>${r.scene_zh}</td><td>${r.summary}</td>`;
      tbody.appendChild(tr);
    });
    setStatus(`批量完成 · ${res.results.length} 张`);
    location.hash = "sec-tools";
  } catch (err) {
    setStatus("批量失败: " + err.message);
  }
});

$("compareInput").addEventListener("change", async (e) => {
  const files = [...e.target.files].slice(0, 3);
  if (files.length < 2) return alert("至少 2 张");
  setStatus("连拍对比分析…");
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  try {
    const res = await api("/api/compare", { method: "POST", body: fd });
    $("compareCard").hidden = false;
    const grid = $("compareGrid");
    grid.innerHTML = "";
    res.items.forEach((it) => {
      const div = document.createElement("div");
      div.className = "compare-item";
      div.innerHTML = `<img src="${b64Url(it.preview_b64)}" /><p><strong>${it.filename}</strong> · 美学 ${it.aesthetic_score?.toFixed(2) ?? "—"}</p><p class="muted">${it.summary}</p>`;
      grid.appendChild(div);
    });
    setStatus("连拍对比完成");
    location.hash = "sec-tools";
  } catch (err) {
    setStatus("连拍失败: " + err.message);
  }
});

$("btnDevelopReset").addEventListener("click", () => {
  resetDevelopParams();
  syncDevelopSliderUI();
  scheduleDevelopPreview();
});

$("btnDevelopBase").addEventListener("click", () => {
  refreshDevelopBase();
  scheduleDevelopPreview();
  setStatus("Develop 底图已更新为当前预览");
});

$("btnDevelopLoadReport").addEventListener("click", loadDevelopFromReport);

$("btnDevelopApply").addEventListener("click", applyDevelopSliders);

$("btnCompareToggle").addEventListener("click", () => {
  setCompareMode(!state.compareSingle);
});

document.querySelectorAll(".lr-mod-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchEditModule(btn.dataset.mod || "ai"));
});

setCompareMode(true);
switchEditModule("ai");

// 初始化
api("/api/develop-sliders").then((schema) => {
  renderDevelopSliders(schema);
}).catch(() => {});

api("/api/presets").then((r) => {
  $("presetSelect").innerHTML = r.presets.map((p) => `<option>${p}</option>`).join("");
}).catch(() => {});

api("/api/health").then((h) => {
  if (!h.model_ready) setStatus("⚠ 美学模型未就绪，仍可 DIP 诊断");
}).catch(() => {});
