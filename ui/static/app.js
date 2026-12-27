// video-sense web interface. Talks only to this local server.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { file: null, since: 0, timer: null, shown: {}, run: null, busy: false };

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
    $("result").hidden = true;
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
  $("live").hidden = false;
  $("start").hidden = true;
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
    state.timer = setTimeout(poll, 700);
    return;
  }
  state.watching = false;
  $("cancel").hidden = true;
  $("go").disabled = false;
  $("start").hidden = false;
  loadRuns();
  if (s.cancelled) {
    $("live-step").textContent = "Cancelled.";
  } else if (s.code === 0 && files["bericht.md"]) {
    $("live").hidden = true;
    openRun(s.run, true);
  } else {
    const last = s.lines.length ? s.lines[s.lines.length - 1] : "";
    $("live-step").textContent = `Stopped with an error after ${clock(s.elapsed)}.`;
    say(last || "The analysis stopped. See Output below.", true);
    log.parentElement.open = true;
  }
}

// ------------------------------------------------------------ result

async function openRun(run, scroll) {
  let d;
  try { d = await api(`/api/runs/${encodeURIComponent(run)}`); } catch (e) { say(e.message, true); return; }
  state.run = d;
  $("result").hidden = false;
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
  // Server escapes all text before adding its few tags; see markdown_to_html in server.py.
  $("report").innerHTML = d.html || "";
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
  $("gallery-wrap").hidden = pics.length === 0;
  history.replaceState(null, "", `#run=${encodeURIComponent(d.run)}`);
  if (scroll) $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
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
  $("copy-message").textContent = ok ? "Copied. Paste it into Claude." : "Could not copy. Select the path below.";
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
    const t = document.createElement("span");
    t.className = "title";
    t.textContent = r.title;
    const m = document.createElement("span");
    m.className = "meta";
    const when = new Date(r.modified * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
    m.textContent = `${when} · ${size(r.size)} · ${r.run}${r.running ? " · running" : ""}`;
    const b = document.createElement("span");
    b.className = "buttons";
    const open = document.createElement("button");
    open.type = "button";
    open.className = "quiet";
    open.textContent = "Open";
    open.addEventListener("click", () => openRun(r.run, true));
    const del = document.createElement("button");
    del.type = "button";
    del.className = "quiet";
    del.textContent = "Delete";
    del.disabled = r.running;
    del.addEventListener("click", () => askDelete(r));
    b.append(open, del);
    li.append(t, m, b);
    ul.append(li);
  }
}

function askDelete(r) {
  const dlg = $("confirm");
  $("confirm-text").textContent = `“${r.title}” (${size(r.size)}). Pictures and report in ${r.run} are removed; files video-sense did not write stay.`;
  dlg.returnValue = "";
  dlg.onclose = async () => {
    if (dlg.returnValue !== "delete") return;
    try {
      await api("/api/delete", { run: r.run });
      if (state.run && state.run.run === r.run) { $("result").hidden = true; state.run = null; history.replaceState(null, "", "#"); }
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
    if ($("start").hidden) { say("Wait until the current analysis is finished.", true); return; }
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
  $("close-result").addEventListener("click", () => { $("result").hidden = true; state.run = null; history.replaceState(null, "", "#"); });
  $("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) $("viewer").close(); });
  setupDrop();
  loadRuns();
  poll();
  const m = location.hash.match(/^#run=(.+)$/);
  if (m) openRun(decodeURIComponent(m[1]), false);
});
