"use strict";

// ---------------------------------------------------------------------------
// Text (English / Arabic). Arabic strings use Arabic punctuation; numbers and
// Latin tokens are inserted as isolated LTR spans by the code.
// ---------------------------------------------------------------------------
const I18N = {
  en: {
    title: "DeShade — shadow and background removal",
    tagline: "Remove shadows and backgrounds from photos — fast, on any CPU.",
    tool: "Tool",
    shadow: "Remove shadow",
    background: "Remove background",
    showMask: "Show detected shadow",
    newBg: "New background",
    transparent: "Transparent",
    color: "Color",
    blur: "Blur",
    image: "Image",
    blurAmount: "Blur strength",
    chooseBg: "Choose a background image",
    adjust: "Adjustments",
    brightness: "Brightness",
    contrast: "Contrast",
    saturation: "Saturation",
    reset: "Reset",
    export: "Export",
    download: "Download",
    drop: "Drop an image here or paste it from the clipboard",
    choose: "Choose an image",
    formats: "JPEG, PNG or WebP. Large photos are processed at full resolution.",
    before: "Before",
    after: "After",
    processing: "Processing…",
    another: "New image",
    doneIn: "Done in",
    ms: "ms",
    network: "network",
    downscaled: "image was downscaled",
    error: "Error:",
    notImage: "this file is not an image",
    privacy: "Images are processed on this server and are not stored.",
    footer: "Lightweight GAN (MobileNetV3 encoder, guided-filter upsampling). Research prototype.",
    lang: "العربية",
  },
  ar: {
    title: "DeShade — إزالة الظلال والخلفيات",
    tagline: "إزالة الظلال والخلفيات من الصور بسرعة، وعلى أي معالج.",
    tool: "الأداة",
    shadow: "إزالة الظل",
    background: "إزالة الخلفية",
    showMask: "إظهار الظل المكتشف",
    newBg: "الخلفية الجديدة",
    transparent: "شفافة",
    color: "لون",
    blur: "تمويه",
    image: "صورة",
    blurAmount: "شدة التمويه",
    chooseBg: "اختر صورة للخلفية",
    adjust: "تعديلات",
    brightness: "السطوع",
    contrast: "التباين",
    saturation: "التشبع",
    reset: "إعادة الضبط",
    export: "التصدير",
    download: "تنزيل",
    drop: "اسحب صورة وأفلتها هنا أو الصقها من الحافظة",
    choose: "اختر صورة",
    formats: "صيغ JPEG وPNG وWebP. تُعالَج الصور الكبيرة بدقتها الكاملة.",
    before: "قبل",
    after: "بعد",
    processing: "جارٍ المعالجة…",
    another: "صورة جديدة",
    doneIn: "اكتملت المعالجة في",
    ms: "ملّي ثانية",
    network: "الشبكة العصبية",
    downscaled: "صُغِّرت الصورة",
    error: "خطأ:",
    notImage: "هذا الملف ليس صورة",
    privacy: "تُعالَج الصور على هذا الخادم ولا تُخزَّن.",
    footer: "شبكة توليدية تنافسية خفيفة (مُرمِّز MobileNetV3 ورفع الدقة بالمرشح الموجَّه). نموذج بحثي أولي.",
    lang: "English",
  },
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const S = {
  lang: "en",
  tool: "shadow",
  file: null,
  name: "image",
  original: null, // ImageBitmap of the upload
  originalURL: null,
  cache: {}, // shadow, mask, matte (API results) and fg (RGBA canvas)
  bgImage: null,
  status: null,
  token: 0,
  busy: false,
};

const hasCtxFilter = (() => {
  try {
    const ctx = document.createElement("canvas").getContext("2d");
    ctx.filter = "blur(2px)";
    return ctx.filter === "blur(2px)";
  } catch {
    return false;
  }
})();

const t = (k) => (I18N[S.lang] && I18N[S.lang][k]) || I18N.en[k] || k;
const ltr = (text) => {
  const s = document.createElement("span");
  s.className = "ltr";
  s.textContent = text;
  return s;
};
const makeCanvas = (w, h) => {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
};

// ---------------------------------------------------------------------------
// Language
// ---------------------------------------------------------------------------
function applyLang(lang) {
  S.lang = lang;
  const root = document.documentElement;
  root.lang = lang;
  root.dir = lang === "ar" ? "rtl" : "ltr";
  $$("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  $("#lang").textContent = t("lang");
  $("#lang").lang = lang === "ar" ? "en" : "ar";
  document.title = t("title");
  try {
    localStorage.setItem("deshade-lang", lang);
  } catch {}
  refreshStatus();
}

function refreshStatus() {
  const el = $("#status");
  const s = S.status;
  el.classList.toggle("error", !!s && s.kind === "error");
  el.textContent = "";
  if (!s) return;
  if (s.kind === "error") {
    el.append(`${t("error")} ${s.key ? t(s.key) : s.msg}`);
    return;
  }
  el.append(`${t("doneIn")} `, ltr(String(Math.round(s.ms))), ` ${t("ms")} · `, ltr(`${s.w} × ${s.h}`));
  if (s.network != null) el.append(` · ${t("network")} `, ltr(String(Math.round(s.network))), ` ${t("ms")}`);
  if (s.downscaled) el.append(` · ${t("downscaled")}`);
}

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------
async function callApi(url, fields, exact = false) {
  const fd = new FormData();
  fd.append("image", S.file, S.file.name || "image");
  for (const [k, v] of Object.entries(fields)) fd.append(k, v);
  const res = await fetch(url, { method: "POST", body: fd });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {}
    throw new Error(msg);
  }
  const blob = await res.blob();
  const opts = exact ? { colorSpaceConversion: "none", premultiplyAlpha: "none" } : {};
  const bitmap = await createImageBitmap(blob, opts);
  let timing = {};
  try {
    timing = JSON.parse(res.headers.get("X-DeShade-Timing") || "{}");
  } catch {}
  return { blob, bitmap, timing, downscaled: res.headers.get("X-DeShade-Downscaled") === "1" };
}

// Foreground with the predicted matte as its alpha channel.
function makeForeground(matte) {
  const w = matte.width;
  const h = matte.height;
  const c = makeCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(S.original, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  const m = makeCanvas(w, h);
  const mctx = m.getContext("2d", { willReadFrequently: true });
  mctx.drawImage(matte, 0, 0);
  const a = mctx.getImageData(0, 0, w, h).data;
  const d = img.data;
  for (let i = 3; i < d.length; i += 4) d[i] = a[i - 3];
  ctx.putImageData(img, 0, 0);
  return c;
}

async function run() {
  if (!S.file) return;
  const token = S.token;
  setBusy(true);
  try {
    if (S.tool === "shadow") {
      const big = S.original && S.original.width * S.original.height > 4e6;
      if (!S.cache.shadow) S.cache.shadow = await callApi("/api/shadow", { format: big ? "jpeg" : "png" });
      if ($("#showmask").checked && !S.cache.mask) S.cache.mask = await callApi("/api/shadow", { output: "mask" });
    } else if (!S.cache.matte) {
      const matte = await callApi("/api/background", { mode: "alpha" }, true);
      if (token !== S.token) return;
      S.cache.matte = matte;
      S.cache.fg = makeForeground(matte.bitmap);
    }
    if (token !== S.token) return;
    const r = S.tool === "shadow" ? S.cache.shadow : S.cache.matte;
    S.status = {
      kind: "done",
      ms: r.timing.total_ms || 0,
      network: r.timing.network_ms,
      w: r.bitmap.width,
      h: r.bitmap.height,
      downscaled: r.downscaled,
    };
    render();
  } catch (e) {
    if (token !== S.token) return;
    S.status = { kind: "error", msg: e.message };
  } finally {
    if (token === S.token) {
      setBusy(false);
      refreshStatus();
    }
  }
}

function setBusy(b) {
  S.busy = b;
  $("#busy").hidden = !b;
  updateDownload();
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
const bgMode = () => ($$('input[name="bgmode"]').find((r) => r.checked) || {}).value || "transparent";

function cssFilter() {
  const b = +$("#brightness").value;
  const c = +$("#contrast").value;
  const s = +$("#saturation").value;
  if (b === 100 && c === 100 && s === 100) return "none";
  return `brightness(${b}%) contrast(${c}%) saturate(${s}%)`;
}

function drawOriginal() {
  if (!S.original) return;
  const out = $("#out");
  out.width = S.original.width;
  out.height = S.original.height;
  out.getContext("2d").drawImage(S.original, 0, 0);
}

function drawBlurredBackground(ctx, w, h) {
  const r = (+$("#blur").value * Math.max(w, h)) / 1000;
  if (hasCtxFilter) {
    const pad = Math.ceil(2 * r); // overscan so the blur does not darken the borders
    ctx.save();
    ctx.filter = `blur(${r}px)`;
    ctx.drawImage(S.original, -pad, -pad, w + 2 * pad, h + 2 * pad);
    ctx.restore();
  } else {
    // fallback without canvas filters: downscale, then upscale with smoothing
    const k = Math.max(2, r / 1.5);
    const sw = Math.max(1, Math.round(w / k));
    const sh = Math.max(1, Math.round(h / k));
    const small = makeCanvas(sw, sh);
    const sctx = small.getContext("2d");
    sctx.imageSmoothingQuality = "high";
    sctx.drawImage(S.original, 0, 0, sw, sh);
    ctx.save();
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(small, 0, 0, w, h);
    ctx.restore();
  }
}

function drawCover(ctx, img, w, h) {
  const s = Math.max(w / img.width, h / img.height);
  const dw = img.width * s;
  const dh = img.height * s;
  ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
}

function render() {
  const out = $("#out");
  const ctx = out.getContext("2d");
  if (S.tool === "shadow") {
    const r = $("#showmask").checked && S.cache.mask ? S.cache.mask : S.cache.shadow;
    if (!r) return drawOriginal();
    out.width = r.bitmap.width;
    out.height = r.bitmap.height;
    ctx.drawImage(r.bitmap, 0, 0);
  } else {
    const fg = S.cache.fg;
    if (!fg) return drawOriginal();
    const w = fg.width;
    const h = fg.height;
    out.width = w;
    out.height = h;
    const mode = bgMode();
    if (mode === "color") {
      ctx.fillStyle = $("#bgcolor").value;
      ctx.fillRect(0, 0, w, h);
    } else if (mode === "blur") {
      drawBlurredBackground(ctx, w, h);
    } else if (mode === "image" && S.bgImage) {
      drawCover(ctx, S.bgImage, w, h);
    }
    ctx.drawImage(fg, 0, 0);
  }
  out.style.filter = cssFilter();
  updateDownload();
}

let rafPending = false;
function scheduleRender() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => {
    rafPending = false;
    render();
  });
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------
function transparentOutput() {
  return S.tool === "background" && (bgMode() === "transparent" || (bgMode() === "image" && !S.bgImage));
}

function updateDownload() {
  const ready = S.tool === "shadow" ? !!S.cache.shadow : !!S.cache.fg;
  $("#download").disabled = S.busy || !ready;
  const jpeg = $('#fmt option[value="jpeg"]');
  jpeg.disabled = transparentOutput();
  if (jpeg.disabled) $("#fmt").value = "png";
}

// CSS filter maths (Filter Effects spec), used when canvas filters are unavailable.
function adjustPixels(ctx, w, h) {
  const b = +$("#brightness").value / 100;
  const c = +$("#contrast").value / 100;
  const s = +$("#saturation").value / 100;
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  const m = [
    0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s,
    0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s,
    0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s,
  ];
  for (let i = 0; i < d.length; i += 4) {
    let r = (d[i] * b - 127.5) * c + 127.5;
    let g = (d[i + 1] * b - 127.5) * c + 127.5;
    let bl = (d[i + 2] * b - 127.5) * c + 127.5;
    r = Math.min(255, Math.max(0, r));
    g = Math.min(255, Math.max(0, g));
    bl = Math.min(255, Math.max(0, bl));
    d[i] = m[0] * r + m[1] * g + m[2] * bl;
    d[i + 1] = m[3] * r + m[4] * g + m[5] * bl;
    d[i + 2] = m[6] * r + m[7] * g + m[8] * bl;
  }
  ctx.putImageData(img, 0, 0);
}

function download() {
  const out = $("#out");
  const w = out.width;
  const h = out.height;
  const fmt = $("#fmt").value;
  const filter = cssFilter();
  const c = makeCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: filter !== "none" && !hasCtxFilter });
  if (fmt === "jpeg") {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
  }
  if (filter !== "none" && hasCtxFilter) ctx.filter = filter;
  ctx.drawImage(out, 0, 0);
  ctx.filter = "none";
  if (filter !== "none" && !hasCtxFilter) adjustPixels(ctx, w, h);
  const mime = fmt === "jpeg" ? "image/jpeg" : "image/png";
  const suffix = S.tool === "shadow" ? ($("#showmask").checked ? "shadow_mask" : "no_shadow") : "no_background";
  c.toBlob(
    (blob) => {
      if (!blob) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${S.name}_${suffix}.${fmt === "jpeg" ? "jpg" : "png"}`;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    },
    mime,
    0.95,
  );
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------
async function loadFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type)) {
    S.status = { kind: "error", key: "notImage" };
    refreshStatus();
    return;
  }
  S.token += 1;
  S.file = file;
  S.name = (file.name || "image").replace(/\.[^.]+$/, "") || "image";
  S.cache = {};
  S.status = null;
  if (S.originalURL) URL.revokeObjectURL(S.originalURL);
  S.originalURL = URL.createObjectURL(file);
  $("#before").src = S.originalURL;
  try {
    S.original = await createImageBitmap(file);
  } catch {
    S.original = null;
  }
  $("#drop").hidden = true;
  $("#stage").hidden = false;
  setPos(50);
  drawOriginal();
  refreshStatus();
  run();
}

function resetToDrop() {
  S.token += 1;
  S.file = null;
  S.cache = {};
  S.status = null;
  setBusy(false);
  refreshStatus();
  $("#stage").hidden = true;
  $("#drop").hidden = false;
  $("#file").value = "";
}

function setPos(p) {
  p = Math.min(100, Math.max(0, p));
  $("#compare").style.setProperty("--pos", `${p}%`);
  $("#pos").value = p;
}

function selectTool(tool) {
  S.tool = tool;
  $$("[data-tool]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tool === tool)));
  $("#bg-options").hidden = tool !== "background";
  $("#shadow-options").hidden = tool !== "shadow";
  S.status = null;
  refreshStatus();
  render();
  run();
}

function showBgOptions() {
  const mode = bgMode();
  $$("#bg-options .opt").forEach((el) => (el.hidden = el.dataset.for !== mode));
}

function syncOutputs() {
  for (const id of ["brightness", "contrast", "saturation", "blur"]) {
    const out = document.querySelector(`output[for="${id}"]`);
    if (out) out.textContent = id === "blur" ? $("#" + id).value : `${$("#" + id).value}%`;
  }
}

function init() {
  let lang = "en";
  try {
    lang = localStorage.getItem("deshade-lang") || ((navigator.language || "").startsWith("ar") ? "ar" : "en");
  } catch {}
  applyLang(lang);
  syncOutputs();

  $("#lang").addEventListener("click", () => applyLang(S.lang === "ar" ? "en" : "ar"));
  $("#pick").addEventListener("click", () => $("#file").click());
  $("#drop").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      $("#file").click();
    }
  });
  $("#file").addEventListener("change", (e) => loadFile(e.target.files[0]));
  $("#another").addEventListener("click", resetToDrop);

  const drop = $("#drop");
  ["dragenter", "dragover"].forEach((ev) =>
    document.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    }),
  );
  ["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, () => drop.classList.remove("over")));
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer && e.dataTransfer.files[0];
    if (f) loadFile(f);
  });
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData ? e.clipboardData.items : [])].find((i) => i.type.startsWith("image/"));
    if (item) loadFile(item.getAsFile());
  });

  $$("[data-tool]").forEach((b) => b.addEventListener("click", () => selectTool(b.dataset.tool)));
  $("#showmask").addEventListener("change", () => (S.cache.mask ? render() : run()));

  $$('input[name="bgmode"]').forEach((r) =>
    r.addEventListener("change", () => {
      showBgOptions();
      render();
    }),
  );
  $("#bgcolor").addEventListener("input", scheduleRender);
  $$(".swatches button").forEach((b) =>
    b.addEventListener("click", () => {
      $("#bgcolor").value = b.dataset.color;
      render();
    }),
  );
  $("#blur").addEventListener("input", () => {
    syncOutputs();
    scheduleRender();
  });
  $("#bgfile").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      S.bgImage = await createImageBitmap(f);
      render();
    } catch {
      S.status = { kind: "error", key: "notImage" };
      refreshStatus();
    }
  });

  for (const id of ["brightness", "contrast", "saturation"]) {
    $("#" + id).addEventListener("input", () => {
      syncOutputs();
      $("#out").style.filter = cssFilter();
    });
  }
  $("#reset").addEventListener("click", () => {
    for (const id of ["brightness", "contrast", "saturation"]) $("#" + id).value = 100;
    syncOutputs();
    $("#out").style.filter = "none";
  });
  $("#fmt").addEventListener("change", updateDownload);
  $("#download").addEventListener("click", download);

  // before/after comparison
  const cmp = $("#compare");
  let dragging = false;
  const move = (e) => {
    const r = cmp.getBoundingClientRect();
    setPos(((e.clientX - r.left) / r.width) * 100);
  };
  cmp.addEventListener("pointerdown", (e) => {
    dragging = true;
    cmp.setPointerCapture(e.pointerId);
    move(e);
  });
  cmp.addEventListener("pointermove", (e) => dragging && move(e));
  cmp.addEventListener("pointerup", () => (dragging = false));
  cmp.addEventListener("pointercancel", () => (dragging = false));
  $("#pos").addEventListener("input", (e) => setPos(+e.target.value));

  showBgOptions();
  updateDownload();
}

document.addEventListener("DOMContentLoaded", init);
