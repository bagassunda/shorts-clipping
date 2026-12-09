const $ = (id) => document.getElementById(id);
const DEFAULTS = { enabled: true, mode: "karaoke", wpl: 3, active: "#ffff00", other: "#ffffff",
  outline: "#000000", outw: 4, font: "Arial", size: 64, scale: 110, pos: "bottom", margin: 260,
  bold: true, upper: true };
let project = null, words = [], playingClip = false;

// ---------- source tabs ----------
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  $("tab-url").hidden = b.dataset.tab !== "url";
  $("tab-file").hidden = b.dataset.tab !== "file";
});

$("go").onclick = async () => {
  const fd = new FormData();
  const isFile = !$("tab-file").hidden;
  if (isFile) { if (!$("file").files[0]) return alert("Pilih file dulu"); fd.append("file", $("file").files[0]); }
  else { if (!$("url").value.trim()) return alert("Isi URL dulu"); fd.append("url", $("url").value.trim()); }
  fd.append("model", $("model").value);
  fd.append("language", $("language").value);
  $("go").disabled = true; $("status").hidden = false; $("status-text").textContent = "Mengirim…";
  const r = await fetch("/api/projects", { method: "POST", body: fd });
  if (!r.ok) { $("status-text").textContent = (await r.json()).detail; $("go").disabled = false; return; }
  poll((await r.json()).id);
};

async function poll(id) {
  const j = await (await fetch(`/api/projects/${id}?with_transcript=false`)).json();
  $("bar-fill").style.width = (j.progress || 0) + "%";
  $("status-text").textContent = `${j.message || ""} ${j.progress ? j.progress + "%" : ""}`;
  if (j.status === "error") { $("status-text").innerHTML = `<span class="err">Gagal: ${j.message}</span>`; $("go").disabled = false; return; }
  if (j.status === "ready") { $("go").disabled = false; return openProject(id); }
  setTimeout(() => poll(id), 1000);
}

// ---------- editor ----------
async function openProject(id) {
  project = await (await fetch(`/api/projects/${id}`)).json();
  words = project.transcript.flatMap((s) => s.words);
  $("editor").hidden = false;
  $("video").src = `/api/projects/${id}/video`;
  renderTranscript();
  const end = Math.min(project.duration || 30, 45);
  $("start").value = 0; $("end").value = end.toFixed(1);
  updateInfo(); updatePhone(); loadSettings(); resetAi(); loadIntro();
  segments = []; renderSegList(); $("seg-title").value = "";
  $("editor").scrollIntoView({ behavior: "smooth" });
}

function renderTranscript() {
  const box = $("transcript"); box.innerHTML = "";
  project.transcript.forEach((seg) => {
    const d = document.createElement("div"); d.className = "seg";
    d.innerHTML = `<span class="t">${fmt(seg.s)}</span>`;
    seg.words.forEach((w) => {
      const s = document.createElement("span"); s.className = "w"; s.textContent = w.w + " ";
      s.dataset.s = w.s; s.dataset.e = w.e;
      s.onclick = (ev) => {
        if (ev.shiftKey) $("end").value = w.e.toFixed(2); else $("start").value = w.s.toFixed(2);
        $("video").currentTime = w.s; updateInfo(); markRange();
      };
      d.appendChild(s);
    });
    box.appendChild(d);
  });
}
function markRange() {
  const a = +$("start").value, b = +$("end").value;
  document.querySelectorAll(".w").forEach((el) => el.classList.toggle("in", +el.dataset.s >= a - 0.01 && +el.dataset.e <= b + 0.01));
}
const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
function updateInfo() {
  const a = +$("start").value, b = +$("end").value;
  $("clip-info").textContent = `Durasi klip: ${(b - a).toFixed(1)} dtk (${fmt(a)} → ${fmt(b)})`;
  markRange();
}
["start", "end"].forEach((i) => $(i).oninput = updateInfo);
$("set-start").onclick = () => { $("start").value = $("video").currentTime.toFixed(2); updateInfo(); };
$("set-end").onclick = () => { $("end").value = $("video").currentTime.toFixed(2); updateInfo(); };
$("play-clip").onclick = () => { const v = $("video"); v.currentTime = +$("start").value; playingClip = true; v.play(); };

// auto suggestions: cut at segment boundaries near target length
$("auto").onclick = () => {
  const L = +$("auto-len").value, segs = project.transcript, out = [];
  let st = segs[0]?.s ?? 0, last = st;
  for (const s of segs) {
    if (s.e - st > L && last > st) { out.push([st, last]); st = s.s; }
    last = s.e;
  }
  if (last - st > 8) out.push([st, last]);
  $("suggest").innerHTML = "";
  out.forEach(([a, b], i) => {
    const btn = document.createElement("button");
    btn.textContent = `#${i + 1} ${fmt(a)}–${fmt(b)}`;
    btn.onclick = () => { $("start").value = a.toFixed(2); $("end").value = b.toFixed(2); $("video").currentTime = a; updateInfo(); };
    $("suggest").appendChild(btn);
  });
};

// ---------- settings ----------
function getStyle() {
  return { mode: $("s-mode").value, words_per_line: +$("s-wpl").value, active_color: $("s-active").value,
    other_color: $("s-other").value, outline_color: $("s-outline").value, outline: +$("s-outw").value,
    font: $("s-font").value, font_size: +$("s-size").value, active_scale: +$("s-scale").value,
    position: $("s-pos").value, margin_v: +$("s-margin").value, bold: $("s-bold").checked,
    uppercase: $("s-upper").checked };
}
function loadSettings() {
  const s = JSON.parse(localStorage.getItem("clipper-settings") || "null") || DEFAULTS;
  $("s-enabled").checked = s.enabled; $("s-mode").value = s.mode; $("s-wpl").value = s.wpl;
  $("s-active").value = s.active; $("s-other").value = s.other; $("s-outline").value = s.outline;
  $("s-outw").value = s.outw; $("s-font").value = s.font; $("s-size").value = s.size;
  $("s-scale").value = s.scale; $("s-pos").value = s.pos; $("s-margin").value = s.margin;
  $("s-bold").checked = s.bold; $("s-upper").checked = s.upper;
}
function saveSettings() {
  localStorage.setItem("clipper-settings", JSON.stringify({ enabled: $("s-enabled").checked, mode: $("s-mode").value,
    wpl: +$("s-wpl").value, active: $("s-active").value, other: $("s-other").value, outline: $("s-outline").value,
    outw: +$("s-outw").value, font: $("s-font").value, size: +$("s-size").value, scale: +$("s-scale").value,
    pos: $("s-pos").value, margin: +$("s-margin").value, bold: $("s-bold").checked, upper: $("s-upper").checked }));
}
document.querySelectorAll("#settings input,#settings select,#crop,#crop-x,#res").forEach((el) =>
  el.addEventListener("input", () => { saveSettings(); updatePhone(); drawSub(); }));
$("reset-style").onclick = () => { localStorage.removeItem("clipper-settings"); loadSettings(); updatePhone(); drawSub(); };

function updatePhone() {
  $("phone").classList.toggle("fit", $("crop").value !== "fill" && $("crop").value !== "auto");
  $("phone").querySelector("video").style.objectPosition = `${$("crop-x").value}% 50%`;
}

// ---------- live subtitle preview (mirrors server logic) ----------
function drawSub() {
  const el = $("sub"), v = $("video");
  if (!project || !$("s-enabled").checked) { el.innerHTML = ""; return; }
  const st = getStyle(), t = v.currentTime, a = +$("start").value, b = +$("end").value;
  const cw = words.filter((w) => w.e > a && w.s < b);
  const n = st.mode === "word" ? 1 : st.words_per_line;
  let idx = cw.findIndex((w, i) => t >= w.s && (i + 1 >= cw.length || t < cw[i + 1].s));
  if (idx < 0) { el.innerHTML = ""; return; }
  const gap = idx + 1 < cw.length ? cw[idx + 1].s - cw[idx].e : 0;
  if (t > cw[idx].e + 0.3 && gap > 0.6) { el.innerHTML = ""; return; }
  const g0 = Math.floor(idx / n) * n, group = cw.slice(g0, g0 + n);
  const k = 0.25, f = (x) => st.uppercase ? x.w.toUpperCase() : x.w;
  el.style.fontFamily = `"${st.font}"`; el.style.fontWeight = st.bold ? 800 : 400;
  el.style.fontSize = st.font_size * k + "px";
  el.style.webkitTextStroke = `${st.outline * k * 2}px ${st.outline_color}`;
  el.style.paintOrder = "stroke fill";
  el.style.top = el.style.bottom = "auto";
  if (st.position === "bottom") el.style.bottom = st.margin_v * k + "px";
  else if (st.position === "top") el.style.top = st.margin_v * k + "px";
  else el.style.top = "50%", el.style.transform = "translateY(-50%)";
  if (st.position !== "center") el.style.transform = "";
  el.innerHTML = group.map((w, j) => {
    const cur = g0 + j === idx;
    if (st.mode === "karaoke") return `<span style="color:${cur ? st.active_color : st.other_color};display:inline-block;${cur ? `transform:scale(${st.active_scale / 100})` : ""}">${f(w)}</span>`;
    return `<span style="color:${st.active_color}">${f(w)}</span>`;
  }).join(" ");
}

function tick() {
  const v = $("video"), t = v.currentTime;
  if (playingClip && t >= +$("end").value) { v.pause(); playingClip = false; }
  drawSub(); drawIntro();
  document.querySelectorAll(".w.now").forEach((e) => e.classList.remove("now"));
  const cur = [...document.querySelectorAll(".w")].find((e) => t >= +e.dataset.s && t < +e.dataset.e);
  if (cur && !v.paused) { cur.classList.add("now"); }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// ---------- intro hook card ----------
function getIntro(fallbackTitle = "") {
  const on = $("i-enabled").checked;
  const text = on ? ($("i-text").value.trim() || fallbackTitle) : "";
  return { intro_text: text, intro_seconds: +$("i-seconds").value || 1.8, intro_bg: $("i-bg").value };
}
document.querySelectorAll("#i-templates button").forEach((b) => b.onclick = () => {
  $("i-text").value = b.dataset.tpl; $("i-enabled").checked = true; $("i-text").focus(); saveIntro();
});
function saveIntro() {
  localStorage.setItem("clipper-intro", JSON.stringify({ on: $("i-enabled").checked,
    text: $("i-text").value, seconds: $("i-seconds").value, bg: $("i-bg").value }));
}
function loadIntro() {
  try {
    const s = JSON.parse(localStorage.getItem("clipper-intro") || "null"); if (!s) return;
    $("i-enabled").checked = s.on; $("i-text").value = s.text || "";
    $("i-seconds").value = s.seconds || 1.8; $("i-bg").value = s.bg || "blur";
  } catch (e) { /* ignore */ }
}
["i-enabled", "i-text", "i-seconds", "i-bg"].forEach((id) => $(id).addEventListener("input", saveIntro));

function drawIntro() {
  const el = $("intro-ol"), v = $("video");
  const { intro_text, intro_seconds } = getIntro();
  const a = +$("start").value, t = v.currentTime;
  if (intro_text && t >= a && t < a + intro_seconds) {
    el.hidden = false; el.textContent = intro_text.toUpperCase();
  } else el.hidden = true;
}

// ---------- render ----------
$("render").onclick = async () => {
  const body = { start: +$("start").value, end: +$("end").value, style: getStyle(), crop: $("crop").value,
    crop_x: +$("crop-x").value, subtitles: $("s-enabled").checked, resolution: $("res").value, ...getIntro() };
  const r = await fetch(`/api/projects/${project.id}/render`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) return alert((await r.json()).detail);
  const { id } = await r.json();
  const row = document.createElement("div"); row.className = "clip";
  row.innerHTML = `<div class="info"><b>Klip ${fmt(body.start)}–${fmt(body.end)}</b><div class="bar"><div class="bf" style="height:100%;width:0;background:var(--acc)"></div></div><p class="hint">Rendering…</p></div>`;
  $("clips").prepend(row);
  const loop = async () => {
    const c = await (await fetch(`/api/clips/${id}`)).json();
    row.querySelector(".bf").style.width = c.progress + "%";
    const hint = row.querySelector(".hint"); if (hint) hint.textContent = statusHint(c.status);
    if (c.status === "done") {
      row.innerHTML = `<video src="/api/clips/${id}/file" controls></video><div class="info"><b>Klip ${fmt(body.start)}–${fmt(body.end)}</b>${noteHtml(c)}<p><a href="/api/clips/${id}/file?download=true"><button class="primary">⬇ Download</button></a></p></div>`;
    } else if (c.status === "error") {
      row.querySelector(".hint").innerHTML = `<span class="err">${c.message}</span>`;
    } else setTimeout(loop, 700);
  };
  loop();
};

// ---------- AI viral clips ----------
let aiClips = [];
$("ai-key").value = localStorage.getItem("clipper-ai-key") || "";
for (const [id, k] of [["ai-provider", "provider"], ["ai-zep", "zep"], ["ai-base", "base"], ["ai-model", "model"]]) {
  const v = localStorage.getItem("clipper-ai-" + k); if (v) $(id).value = v;
}
function syncAiUi() {
  const p = $("ai-provider").value;
  $("l-zep").hidden = p !== "zai"; $("l-base").hidden = p !== "openai";
  $("ai-model").placeholder = { zai: "glm-4.6", gemini: "gemini-3.8-flash", openai: "nama model" }[p];
}
$("ai-provider").onchange = syncAiUi; syncAiUi();
function resetAi() { aiClips = []; $("ai-list").innerHTML = ""; $("ai-actions").hidden = true; $("ai-note").textContent = ""; }

$("ai-go").onclick = async () => {
  const key = $("ai-key").value.trim();
  localStorage.setItem("clipper-ai-key", key);
  for (const [id, k] of [["ai-provider", "provider"], ["ai-zep", "zep"], ["ai-base", "base"], ["ai-model", "model"]])
    localStorage.setItem("clipper-ai-" + k, $(id).value);
  $("ai-go").disabled = true; $("ai-note").textContent = "Menganalisis transkrip…";
  try {
    const r = await fetch(`/api/projects/${project.id}/suggest`, { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ count: +$("ai-count").value, min_len: +$("ai-min").value, max_len: +$("ai-max").value,
        api_key: key, provider: $("ai-provider").value, model: $("ai-model").value, base_url: $("ai-base").value,
        zai_endpoint: $("ai-zep").value, target_language: $("ai-target").value }) });
    if (!r.ok) throw new Error((await r.json()).detail);
    const d = await r.json();
    aiClips = d.clips;
    $("ai-note").textContent = (d.engine !== "heuristic" ? `✅ Dianalisis oleh ${d.engine}. ` : "⚠️ Mode lokal (tanpa AI). ") + d.note;
    renderAi();
  } catch (e) { $("ai-note").innerHTML = `<span class="err">${e.message}</span>`; }
  $("ai-go").disabled = false;
};

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const statusHint = (s) => s === "queued" ? "Menunggu antrean…" : s === "analyzing" ? "Mendeteksi pembicara…" : "Rendering…";
const noteHtml = (c) => (c.note ? `<p class="hint">${esc(c.note)}</p>` : "");

function renderAi() {
  const box = $("ai-list"); box.innerHTML = "";
  $("ai-actions").hidden = !aiClips.length;
  aiClips.forEach((c, i) => {
    const el = document.createElement("div"); el.className = "vc"; el.id = "vc-" + i;
    el.innerHTML = `<input type="checkbox" class="sel" checked>
      <div>
        <div class="head"><span class="score">🔥 ${c.score}</span>
          <input type="text" class="title" value="${esc(c.title)}">
          <span class="time">${fmt(c.start)}–${fmt(c.end)} (${(c.end - c.start).toFixed(0)}s)</span></div>
        <input type="text" class="tags" value="${esc(c.hashtags.join(" "))}">
        <textarea class="desc" rows="2">${esc(c.description || "")}</textarea>
        <p class="hint">💡 ${esc(c.reason || "")}</p>
        <div class="btns">
          <button class="pv">▶ Preview</button>
          <button class="cp">📋 Salin judul + hashtag</button>
          <button class="rd">⚡ Render</button>
        </div>
        <div class="out"></div>
      </div>`;
    const get = () => ({ ...c, title: el.querySelector(".title").value, tags: el.querySelector(".tags").value,
      desc: el.querySelector(".desc").value });
    el.querySelector(".pv").onclick = () => {
      $("start").value = c.start; $("end").value = c.end; updateInfo();
      $("video").currentTime = c.start; $("play-clip").click();
      $("phone").scrollIntoView({ behavior: "smooth", block: "center" });
    };
    el.querySelector(".cp").onclick = async (ev) => {
      const g = get();
      await navigator.clipboard.writeText(`${g.title}\n\n${g.desc ? g.desc + "\n\n" : ""}${g.tags}`);
      ev.target.textContent = "✅ Tersalin"; setTimeout(() => ev.target.textContent = "📋 Salin judul + hashtag", 1500);
    };
    el.querySelector(".rd").onclick = () => renderAiClip(i);
    box.appendChild(el);
  });
}
$("ai-all").onclick = () => {
  const boxes = [...document.querySelectorAll("#ai-list .sel")];
  const all = boxes.every((b) => b.checked); boxes.forEach((b) => b.checked = !all);
};

function renderAiClip(i) {
  const c = aiClips[i], el = $("vc-" + i), out = el.querySelector(".out"), btn = el.querySelector(".rd");
  const title = el.querySelector(".title").value;
  btn.disabled = true; out.innerHTML = `<div style="flex:1"><div class="bar"><div class="bf" style="height:100%;width:0;background:var(--acc)"></div></div><p class="hint">Menunggu antrean…</p></div>`;
  const body = { start: c.start, end: c.end, style: getStyle(), crop: $("crop").value, crop_x: +$("crop-x").value,
    subtitles: $("s-enabled").checked, resolution: $("res").value, title, ...getIntro(title) };
  return new Promise(async (resolve) => {
    const r = await fetch(`/api/projects/${project.id}/render`, { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { out.innerHTML = `<span class="err">${(await r.json()).detail}</span>`; btn.disabled = false; return resolve(); }
    const { id } = await r.json();
    const loop = async () => {
      const s = await (await fetch(`/api/clips/${id}`)).json();
      const bf = out.querySelector(".bf");
      if (bf) bf.style.width = s.progress + "%";
      if (s.status === "done") {
        out.innerHTML = `<video src="/api/clips/${id}/file" controls></video>
          <div><a href="/api/clips/${id}/file?download=true"><button class="primary">⬇ Download</button></a>${noteHtml(s)}</div>`;
        btn.disabled = false; resolve();
      } else if (s.status === "error") {
        out.innerHTML = `<span class="err">${esc(s.message || "gagal")}</span>`; btn.disabled = false; resolve();
      } else {
        const h = out.querySelector(".hint"); if (h) h.textContent = statusHint(s.status);
        setTimeout(loop, 700);
      }
    };
    loop();
  });
}

$("ai-render").onclick = async () => {
  const idx = [...document.querySelectorAll("#ai-list .sel")].map((b, i) => b.checked ? i : -1).filter((i) => i >= 0);
  if (!idx.length) return alert("Pilih minimal satu klip");
  $("ai-render").disabled = true;
  await Promise.all(idx.map(renderAiClip));  // server renders them one at a time
  $("ai-render").disabled = false;
};

// ---------- multi-segment stitching (manual combine) ----------
let segments = [];   // [{start, end}] in playback order

function renderSegList() {
  const box = $("seg-list"); box.innerHTML = "";
  let total = 0;
  segments.forEach((s, i) => {
    total += s.end - s.start;
    const row = document.createElement("div"); row.className = "segrow";
    row.innerHTML = `<b>#${i + 1}</b><span>${fmt(s.start)} → ${fmt(s.end)}</span><span class="hint">${(s.end - s.start).toFixed(1)} dtk</span>
      <span class="segbtns">
        <button data-act="pv">▶ Preview</button>
        <button data-act="up" ${i === 0 ? "disabled" : ""}>↑</button>
        <button data-act="down" ${i === segments.length - 1 ? "disabled" : ""}>↓</button>
        <button data-act="del">✕ Hapus</button>
      </span>`;
    row.querySelectorAll("button").forEach((b) => b.onclick = () => {
      const act = b.dataset.act;
      if (act === "del") segments.splice(i, 1);
      else if (act === "up") [segments[i - 1], segments[i]] = [segments[i], segments[i - 1]];
      else if (act === "down") [segments[i + 1], segments[i]] = [segments[i], segments[i + 1]];
      else if (act === "pv") {
        $("start").value = s.start.toFixed(2); $("end").value = s.end.toFixed(2); updateInfo();
        $("video").currentTime = s.start; $("play-clip").click();
        $("phone").scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }
      renderSegList();
    });
    box.appendChild(row);
  });
  $("seg-total").textContent = segments.length
    ? `${segments.length} segmen · Total durasi gabungan: ${total.toFixed(1)} dtk ${total >= 20 && total <= 60 ? "✅ (pas untuk Shorts)" : total > 90 ? "⚠️ agak panjang untuk Shorts" : ""}`
    : "Belum ada segmen. Total: 0 dtk";
}

$("seg-add-current").onclick = () => {
  const a = +$("start").value, b = +$("end").value;
  if (!(b - a >= 0.5)) return alert("Rentang Mulai–Selesai belum valid (minimal 0,5 detik)");
  if (segments.length >= 20) return alert("Maksimal 20 segmen");
  segments.push({ start: a, end: b });
  renderSegList();
};
$("seg-clear").onclick = () => { segments = []; renderSegList(); };

$("seg-add-ai").onclick = async () => {
  let picks = aiClips;
  if (!picks.length) {
    $("seg-add-ai").disabled = true; $("seg-add-ai").textContent = "✨ Menganalisis…";
    try {
      const r = await fetch(`/api/projects/${project.id}/suggest`, { method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count: 5, min_len: 8, max_len: 35, api_key: $("ai-key").value.trim(),
          provider: $("ai-provider").value, model: $("ai-model").value, base_url: $("ai-base").value,
          zai_endpoint: $("ai-zep").value, target_language: $("ai-target").value }) });
      if (!r.ok) throw new Error((await r.json()).detail);
      picks = (await r.json()).clips;
    } catch (e) { alert(e.message); }
    $("seg-add-ai").disabled = false; $("seg-add-ai").textContent = "✨ Isi otomatis: momen terbaik dari AI (urut waktu)";
  }
  if (!picks.length) return alert("AI belum menemukan momen. Coba atur rentang manual saja.");
  // hook first (highest score first in playback feels wrong) -> chronological order keeps the story coherent;
  // keep at most 4 segments / ~60s total so the stitched clip stays punchy
  const sorted = [...picks].sort((x, y) => x.start - y.start);
  segments = []; let total = 0;
  for (const c of sorted) {
    if (segments.length >= 4 || total + (c.end - c.start) > 65) break;
    segments.push({ start: c.start, end: c.end }); total += c.end - c.start;
  }
  if (!$("seg-title").value && picks[0]) $("seg-title").value = picks[0].title || "";
  renderSegList();
};

$("seg-render").onclick = async () => {
  if (!segments.length) return alert("Tambah minimal satu segmen dulu");
  const body = { segments, style: getStyle(), crop: $("crop").value, crop_x: +$("crop-x").value,
    subtitles: $("s-enabled").checked, resolution: $("res").value, title: $("seg-title").value.trim(),
    ...getIntro($("seg-title").value.trim()) };
  const label = segments.map((s) => `${fmt(s.start)}–${fmt(s.end)}`).join(" + ");
  const r = await fetch(`/api/projects/${project.id}/render-multi`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) return alert((await r.json()).detail);
  const { id } = await r.json();
  const row = document.createElement("div"); row.className = "clip";
  row.innerHTML = `<div class="info"><b>🎬 Gabungan: ${label}</b><div class="bar"><div class="bf" style="height:100%;width:0;background:var(--acc)"></div></div><p class="hint">Rendering…</p></div>`;
  $("clips").prepend(row);
  $("clips").scrollIntoView({ behavior: "smooth" });
  const loop = async () => {
    const c = await (await fetch(`/api/clips/${id}`)).json();
    row.querySelector(".bf").style.width = c.progress + "%";
    const hint = row.querySelector(".hint"); if (hint) hint.textContent = statusHint(c.status);
    if (c.status === "done") {
      row.innerHTML = `<video src="/api/clips/${id}/file" controls></video><div class="info"><b>🎬 Gabungan: ${label}</b>${noteHtml(c)}<p><a href="/api/clips/${id}/file?download=true"><button class="primary">⬇ Download</button></a></p></div>`;
    } else if (c.status === "error") {
      row.querySelector(".hint").innerHTML = `<span class="err">${c.message}</span>`;
    } else setTimeout(loop, 700);
  };
  loop();
};
