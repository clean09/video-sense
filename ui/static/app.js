// video-sense web interface. Talks only to this local server.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { file: null, since: 0, timer: null, shown: {}, run: null, busy: false, opening: 0 };

const STEPS = [
  [/^Lade Video/, "Downloading the video …"],
  [/^Messe Schnitte/, "Measuring cuts, motion, colour and sound …"],
  [/^Anker fertig/, "Measurements done. Drawing the overview …"],
  [/^Suche nach versteckten/, "Hidden-shape search done. Writing the report …"],
  [/^Fertig nach/, "Report written."],
];

function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  return fetch(path, opts).then(async (r) => {
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `Request failed (${r.status})`);
    return data;
  });
}

function say(text, error) {
  const m = $("message");
  m.textContent = text || "";
  m.classList.toggle("error", !!error);
}

function fileUrl(run, name, stamp) {
  const parts = [run, ...name.split("/")].map(encodeURIComponent).join("/");
  return `/files/${parts}${stamp ? `?v=${stamp}` : ""}`;
}

function clock(s) {
  s = Math.max(0, Math.round(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function size(b) {
  if (b > 1e9) return `${(b / 1e9).toFixed(1)} GB`;
  if (b > 1e6) return `${Math.round(b / 1e6)} MB`;
  return `${Math.max(1, Math.round(b / 1e3))} kB`;
}

// ------------------------------------------------------------ key figures (from anker.json)

const RHYTHM = { ruhig: "calm", mittel: "medium", schnell: "fast", "sehr schnell": "very fast" };
const CAMERA = { stand: "still", schwenk: "pan", zoom: "zoom", wackeln: "shake", drehung: "rotating", uncertain: "unclear" };

// The camera state that covers the most time.
function mainCamera(sections) {
  const total = {};
  for (const k of sections || []) total[k.art] = (total[k.art] || 0) + (k.ende - k.start);
  const best = Object.keys(total).sort((a, b) => total[b] - total[a])[0];
  return best && (CAMERA[best] || best);
}

function showStats(a) {
  const video = (a && a.video) || {};
  const ton = (a && a.ton) || {};
  const rhythm = a && a.schnittrhythmus && a.schnittrhythmus.einschaetzung;
  const onBeat = ton.schnitte_auf_beat && ton.schnitte_auf_beat.anteil;
  const values = {
    length: typeof video.dauer === "number" ? clock(video.dauer) : null,
    cuts: a && a.schnitte ? a.schnitte.length : null,
    rhythm: rhythm ? RHYTHM[rhythm] || rhythm : null,
    bpm: typeof ton.tempo_bpm === "number" ? Math.round(ton.tempo_bpm) : null,
    onbeat: typeof onBeat === "number" ? `${Math.round(onBeat * 100)} %` : null,
    camera: a && a.bewegung ? mainCamera(a.bewegung.kamera) : null,
  };
  for (const [id, v] of Object.entries(values)) $(`st-${id}`).textContent = v === null || v === undefined ? "–" : v;
}

// ------------------------------------------------------------ views

const TABS = ["overview", "strips", "report", "files"];

function selectTab(name, focus) {
  for (const t of TABS) {
    const tab = $(`tab-${t}`);
    const on = t === name;
    tab.setAttribute("aria-selected", on);
    tab.tabIndex = on ? 0 : -1;
    $(`panel-${t}`).hidden = !on;
    if (on && focus) tab.focus();
  }
}

function updateEmpty() {
  $("empty").hidden = !$("live").hidden || !$("result").hidden;
}

function markRun() {
  for (const b of document.querySelectorAll("#runs .open")) {
    b.setAttribute("aria-current", !!state.run && b.dataset.run === state.run.run);
  }
}

function closeResult() {
  state.opening += 1;
  state.run = null;
  $("result").hidden = true;
  showStats(null);
  markRun();
  updateEmpty();
  history.replaceState(null, "", "#");
}

// ------------------------------------------------------------ start

function chooseFile(f) {
  state.file = f || null;
  $("file-name").textContent = f ? `${f.name} (${size(f.size)})` : "";
  if (f) $("url").value = "";
}

function upload(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/upload?name=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    $("upload").hidden = false;
    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const p = Math.round((e.loaded / e.total) * 100);
      $("upload-bar").value = p;
      $("upload-text").textContent = `Uploading … ${p} %`;
    };
    xhr.onload = () => {
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch (_) { /* keep empty */ }
      if (xhr.status === 200) resolve(data); else reject(new Error(data.error || `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Upload failed. Is the server still running?"));
    xhr.send(file);
  }).finally(() => { $("upload").hidden = true; $("upload-bar").value = 0; });
}

async function start() {
  if (state.busy) return;
  if ($("go").disabled) { say("Wait until the current analysis is finished.", true); return; }
  const url = $("url").value.trim();
  if (!url && !state.file) { say("Paste a link or choose a video file.", true); $("url").focus(); return; }
  if (url && !/^https?:\/\/\S+$/i.test(url)) { say("Only links that start with http:// or https:// work.", true); return; }
  const body = {
    mode: document.querySelector("input[name=mode]:checked").value,
    speech: $("speech").checked,
    music: $("music").checked,
  };
  state.busy = true;
  $("go").disabled = true;
  say("");
  try {
    if (url) body.url = url;
    else body.upload = (await upload(state.file)).upload;
    await api("/api/run", body);
    chooseFile(null);
    $("file").value = "";
    $("url").value = "";
    state.since = 0;
    state.shown = {};
    $("log").textContent = "";
    $("fig-timeline").hidden = true;
    $("fig-overview").hidden = true;
    closeResult();
    state.watching = true;
    poll();
  } catch (e) {
    say(e.message, true);
    $("go").disabled = false;
  } finally {
    state.busy = false;
  }
}

// ------------------------------------------------------------ live

function showPlate(fig, img, run, name, stamp) {
  if (!stamp || state.shown[name] === stamp) return;
  state.shown[name] = stamp;
  img.src = fileUrl(run, name, stamp);
  fig.hidden = false;
}

async function poll() {
  clearTimeout(state.timer);
  let s;
  try {
    s = await api(`/api/status?since=${state.since}`);
  } catch (e) {
    $("live-step").textContent = "Lost contact with the server. Retrying …";
    state.timer = setTimeout(poll, 2000);
    return;
  }
  if (!s.run) { $("go").disabled = false; return; }
  if (!s.active && s.ended && state.since === 0 && !state.watching) {
    // Page opened after a run had already finished: nothing live to show.
    $("go").disabled = false;
    return;
  }
  state.watching = true;
  // While a run is active the live view appears, unless the reader has opened an earlier run.
  if (!state.run) $("live").hidden = false;
  $("progress").hidden = false;
  $("bar").classList.toggle("still", !s.active);
  updateEmpty();
  $("live-source").textContent = s.label || "";
  const log = $("log");
  if (s.lines.length) {
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent += s.lines.join("\n") + "\n";
    if (atEnd) log.scrollTop = log.scrollHeight;
    for (const line of s.lines) {
      const hit = STEPS.find(([re]) => re.test(line));
      if (hit) $("live-step").textContent = hit[1];
    }
  }
  state.since = s.next;
  $("live-time").textContent = clock(s.elapsed);
  const files = s.files || {};
  showPlate($("fig-timeline"), $("img-timeline"), s.run, "zeitachse.png", files["zeitachse.png"]);
  showPlate($("fig-overview"), $("img-overview"), s.run, "gesamtbild.png", files["gesamtbild.png"]);
  if (s.active) {
    $("cancel").hidden = false;
    $("go").disabled = true;
    state.timer = setTimeout(poll, 700);
    return;
  }
  state.watching = false;
  $("cancel").hidden = true;
  $("go").disabled = false;
  loadRuns();
  if (s.cancelled) {
    $("live-step").textContent = "Cancelled.";
  } else if (s.code === 0 && files["bericht.md"]) {
    $("progress").hidden = true;
    openRun(s.run, true);
  } else {
    const last = s.lines.length ? s.lines[s.lines.length - 1] : "";
    $("live-step").textContent = `Stopped with an error after ${clock(s.elapsed)}.`;
    say(last || "The analysis stopped. See Output.", true);
    if (state.run) closeResult();
    $("live").hidden = false;
    log.parentElement.open = true;
    updateEmpty();
  }
}

// ------------------------------------------------------------ result

async function openRun(run, scroll) {
  const ticket = ++state.opening;
  let d, anchor = null;
  try { d = await api(`/api/runs/${encodeURIComponent(run)}`); } catch (e) { say(e.message, true); return; }
  try { anchor = await api(fileUrl(d.run, "anker.json")); } catch (_) { /* figures stay empty */ }
  if (ticket !== state.opening) return;  // a later choice wins
  const other = !state.run || state.run.run !== d.run;
  state.run = d;
  $("live").hidden = true;
  $("result").hidden = false;
  updateEmpty();
  showStats(anchor);
  markRun();
  if (other) { selectTab("overview"); $("copy-message").textContent = ""; }
  $("result-title").textContent = d.title || d.run;
  $("report-path").textContent = d.report_path || "No bericht.md in this folder yet.";
  $("copy").disabled = !d.report_path;
  $("raw").hidden = !d.report_path;
  if (d.report_path) $("raw").href = fileUrl(d.run, "bericht.md", d.files["bericht.md"]);
  for (const [id, name] of [["res-timeline", "zeitachse.png"], ["res-overview", "gesamtbild.png"]]) {
    const fig = $(id);
    const stamp = d.files[name];
    fig.hidden = !stamp;
    if (stamp) fig.querySelector("img").src = fileUrl(d.run, name, stamp);
  }
  $("overview-empty").hidden = !!(d.files["zeitachse.png"] || d.files["gesamtbild.png"]);
  // Server escapes all text before adding its few tags; see markdown_to_html in server.py.
  $("report").innerHTML = d.html || "";
  $("report-empty").hidden = !!d.html;
  const pics = [];
  if (d.files["zeitscheibe.png"]) pics.push(["zeitscheibe.png", "Time slice", d.files["zeitscheibe.png"]]);
  for (const s of d.strips) pics.push([`streifen/${s}`, s.replace(/\.jpg$/i, "").replace(/_/g, " "), 0]);
  const g = $("gallery");
  g.textContent = "";
  for (const [name, label, stamp] of pics) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = label;
    img.src = fileUrl(d.run, name, stamp);
    const cap = document.createElement("span");
    cap.textContent = label;
    b.append(img, cap);
    b.addEventListener("click", () => enlarge(img.src, label));
    li.append(b);
    g.append(li);
  }
  $("strips-hint").hidden = pics.length === 0;
  $("strips-empty").hidden = pics.length > 0;
  history.replaceState(null, "", `#run=${encodeURIComponent(d.run)}`);
  if (scroll) $("main").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function enlarge(src, label) {
  $("viewer-img").src = src;
  $("viewer-img").alt = label;
  $("viewer-caption").textContent = label;
  $("viewer").showModal();
}

async function copyPath() {
  const text = state.run && state.run.report_path;
  if (!text) return;
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch (_) {
    const t = document.createElement("textarea");
    t.value = text;
    document.body.append(t);
    t.select();
    try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    t.remove();
  }
  $("copy-message").textContent = ok ? "Copied. Paste it into Claude." : "Could not copy. Select the path above.";
}

// ------------------------------------------------------------ history

async function loadRuns() {
  let d;
  try { d = await api("/api/runs"); } catch (_) { return; }
  $("history-root").textContent = d.root;
  const ul = $("runs");
  ul.textContent = "";
  $("runs-empty").hidden = d.runs.length > 0;
  for (const r of d.runs) {
    const li = document.createElement("li");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "open";
    open.dataset.run = r.run;
    const t = document.createElement("span");
    t.className = "title";
    t.textContent = r.title;
    const m = document.createElement("span");
    m.className = "meta";
    const when = new Date(r.modified * 1000).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" });
    m.textContent = `${r.running ? "running · " : ""}${when} · ${size(r.size)}`;
    open.title = `${r.title}\n${r.run}`;
    open.append(t, m);
    open.addEventListener("click", () => openRun(r.run, true));
    const del = document.createElement("button");
    del.type = "button";
    del.className = "delete";
    del.textContent = "Delete";
    del.setAttribute("aria-label", `Delete ${r.title}`);
    del.disabled = r.running;
    del.addEventListener("click", () => askDelete(r));
    li.append(open, del);
    ul.append(li);
  }
  markRun();
}

function askDelete(r) {
  const dlg = $("confirm");
  $("confirm-text").textContent = `“${r.title}” (${size(r.size)}). Pictures and report in ${r.run} are removed; files video-sense did not write stay.`;
  dlg.returnValue = "";
  dlg.onclose = async () => {
    if (dlg.returnValue !== "delete") return;
    try {
      await api("/api/delete", { run: r.run });
      if (state.run && state.run.run === r.run) closeResult();
    } catch (e) { say(e.message, true); }
    loadRuns();
  };
  dlg.showModal();
}

// ------------------------------------------------------------ drop anywhere

function setupDrop() {
  const overlay = $("drop");
  let depth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  const hide = () => { depth = 0; overlay.classList.remove("on"); setTimeout(() => { if (!depth) overlay.hidden = true; }, 160); };
  window.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth += 1;
    overlay.hidden = false;
    requestAnimationFrame(() => overlay.classList.add("on"));
  });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } });
  window.addEventListener("dragleave", () => { depth -= 1; if (depth <= 0) hide(); });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    hide();
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if ($("go").disabled) { say("Wait until the current analysis is finished.", true); return; }
    chooseFile(f);
    start();
  });
}

// ------------------------------------------------------------ wire up

document.addEventListener("DOMContentLoaded", () => {
  $("form").addEventListener("submit", (e) => { e.preventDefault(); start(); });
  $("file").addEventListener("change", (e) => chooseFile(e.target.files[0]));
  $("url").addEventListener("input", () => { if ($("url").value) { chooseFile(null); $("file").value = ""; } });
  $("cancel").addEventListener("click", () => api("/api/cancel", {}).catch((e) => say(e.message, true)));
  $("copy").addEventListener("click", copyPath);
  $("close-result").addEventListener("click", () => {
    closeResult();
    if (!$("progress").hidden) { $("live").hidden = false; updateEmpty(); }
  });
  for (const t of TABS) {
    $(`tab-${t}`).addEventListener("click", () => selectTab(t));
    $(`tab-${t}`).addEventListener("keydown", (e) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!step) return;
      e.preventDefault();
      selectTab(TABS[(TABS.indexOf(t) + step + TABS.length) % TABS.length], true);
    });
  }
  selectTab("overview");
  $("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) $("viewer").close(); });
  setupDrop();
  loadRuns();
  poll();
  const m = location.hash.match(/^#run=(.+)$/);
  if (m) openRun(decodeURIComponent(m[1]), false);
});
