"use strict";

const state = { videos: [], readyKey: "", loading: false };

const el = (id) => document.getElementById(id);
const videoList = el("video-list");
const queueBox = el("upload-queue");
const fileInput = el("file-input");
const dropzone = el("dropzone");
const videoFilter = el("video-filter");
const results = el("results");
const askStatus = el("ask-status");
const toastBox = el("toast");

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(message) {
  toastBox.textContent = message;
  toastBox.classList.add("show");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toastBox.classList.remove("show"), 4000);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body?.error?.message) message = body.error.message;
    } catch (_) {
      /* non-JSON error */
    }
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

function fmtClock(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(value / 60);
  const rest = value % 60;
  return `${String(minutes).padStart(2, "0")}:${rest.toFixed(1).padStart(4, "0")}`;
}

function fmtDuration(seconds) {
  const value = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(value / 60);
  const rest = value % 60;
  return minutes ? `${minutes}m ${rest}s` : `${rest}s`;
}

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    el(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});

/* ------------------------------------------------------------- library */
async function loadVideos() {
  if (state.loading) return;
  state.loading = true;
  try {
    state.videos = await api("/videos");
    renderVideos();
    renderFilter();
  } catch (err) {
    toast(err.message);
  } finally {
    state.loading = false;
  }
}

const ACTIVE = new Set(["queued", "processing", "reindexing"]);

function renderVideos() {
  if (!state.videos.length) {
    videoList.innerHTML = '<p class="muted">No videos yet. Upload one above.</p>';
    return;
  }
  videoList.innerHTML = state.videos
    .map((video) => {
      const total = video.segments_total || 0;
      const done = video.segments_done || 0;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      const showBar = ACTIVE.has(video.status) && total > 0;
      return `
        <div class="video-card">
          <div class="video-row">
            <span class="video-name" title="${esc(video.filename)}">${esc(video.filename)}</span>
            <span class="badge ${esc(video.status)}">${esc(video.status)}</span>
            <button class="danger" data-delete="${esc(video.id)}" title="Delete">✕</button>
          </div>
          ${showBar ? `<div class="progress"><span style="width:${pct}%"></span></div>` : ""}
          <div class="video-meta">
            <span>${fmtDuration(video.duration_s)}</span>
            <span>${video.width}×${video.height}</span>
            ${
              total
                ? `<span>${done}/${total} segments</span>`
                : ""
            }
            ${video.index_version ? `<span>${esc(video.index_version)}</span>` : ""}
          </div>
          ${video.error ? `<div class="error-text">${esc(video.error)}</div>` : ""}
        </div>`;
    })
    .join("");
}

function renderFilter() {
  const ready = state.videos.filter((video) => video.status === "ready");
  const key = ready.map((video) => video.id).join(",");
  if (key === state.readyKey) return;
  state.readyKey = key;
  const current = videoFilter.value;
  videoFilter.innerHTML =
    '<option value="">All videos</option>' +
    ready
      .map((video) => `<option value="${esc(video.id)}">${esc(video.filename)}</option>`)
      .join("");
  if ([...videoFilter.options].some((option) => option.value === current)) {
    videoFilter.value = current;
  }
}

videoList.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-delete]");
  if (!button) return;
  const id = button.dataset.delete;
  if (!confirm("Delete this video, its vectors, and cached clips?")) return;
  try {
    await api(`/videos/${encodeURIComponent(id)}`, { method: "DELETE" });
    toast("Video deleted");
    await loadVideos();
  } catch (err) {
    toast(err.message);
  }
});

el("refresh").addEventListener("click", () => loadVideos());

/* -------------------------------------------------------------- upload */
const uploadQueue = [];
let uploading = false;

function queueRow(nameValue) {
  const row = document.createElement("div");
  row.className = "queue-item";
  row.innerHTML = `<span class="name">${esc(nameValue)}</span><span class="badge queued">waiting</span>`;
  queueBox.appendChild(row);
  return row;
}

function setRowStatus(row, status, label) {
  const badge = row.querySelector(".badge");
  badge.className = `badge ${status}`;
  badge.textContent = label;
}

function enqueueFiles(files) {
  for (const file of files) {
    if (!file || !/\.(mp4|mov|mkv|webm|avi)$/i.test(file.name)) {
      toast(`Unsupported file: ${file?.name ?? "unknown"}`);
      continue;
    }
    uploadQueue.push({ file, row: queueRow(file.name) });
  }
  pump();
}

async function pump() {
  if (uploading) return;
  const item = uploadQueue.shift();
  if (!item) return;
  uploading = true;
  try {
    setRowStatus(item.row, "processing", "uploading");
    const form = new FormData();
    form.append("file", item.file, item.file.name);
    const created = await api("/videos", { method: "POST", body: form });
    setRowStatus(item.row, "queued", "indexing");
    toast(`Queued ${item.file.name}`);
    await loadVideos();
    setTimeout(() => item.row.remove(), 1500);
  } catch (err) {
    setRowStatus(item.row, "failed", "failed");
    toast(`${item.file.name}: ${err.message}`);
  } finally {
    uploading = false;
    pump();
  }
}

el("browse").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  enqueueFiles(fileInput.files);
  fileInput.value = "";
});

["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragover");
  }),
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
  }),
);
dropzone.addEventListener("drop", (event) => {
  if (event.dataTransfer?.files?.length) enqueueFiles(event.dataTransfer.files);
});
dropzone.addEventListener("click", (event) => {
  if (event.target === dropzone) fileInput.click();
});

/* ----------------------------------------------------------------- ask */
function clipUrl(hit) {
  const id = encodeURIComponent(hit.video_id);
  return `/clips/${id}?start=${hit.start_s}&end=${hit.end_s}`;
}

function renderResults(hits) {
  if (!hits.length) {
    results.innerHTML = '<p class="muted">No matching clips.</p>';
    return;
  }
  results.innerHTML = hits
    .map((hit) => {
      const caption = hit.caption || {};
      const url = clipUrl(hit);
      const chips = (hit.matched_by || [])
        .map((tag) => `<span class="chip">${esc(tag)}</span>`)
        .join("");
      const tags = (caption.tags || [])
        .map((tag) => `<span class="chip dim">${esc(tag)}</span>`)
        .join("");
      const people = (caption.people || [])
        .map((person) =>
          person.emotion ? `${person.description} (${person.emotion})` : person.description,
        )
        .join("; ");
      const meta = [
        caption.mood ? `Mood: ${esc(caption.mood)}` : "",
        people ? `People: ${esc(people)}` : "",
      ]
        .filter(Boolean)
        .join(" · ");
      const transcript = hit.transcript
        ? `<blockquote class="transcript">🔊 "${esc(hit.transcript)}"</blockquote>`
        : "";
      const spoken = (hit.matched_words || [])
        .map((word) => `<span class="chip speech">${esc(word)}</span>`)
        .join("");
      const summary = caption.summary
        ? `<p class="summary">${esc(caption.summary)}</p>`
        : transcript
          ? `<p class="summary muted">Spoken moment (visual caption unavailable)</p>`
          : `<p class="summary">${esc("(no caption)")}</p>`;
      return `
        <article class="result-card">
          <video controls preload="none" src="${url}"></video>
          <div>
            <div class="result-title">
              <span class="time-range">${fmtClock(hit.start_s)} – ${fmtClock(hit.end_s)}</span>
              <span class="score">score ${Number(hit.score).toFixed(3)}</span>
              <div class="chips">${chips}</div>
            </div>
            ${summary}
            ${transcript}
            ${spoken ? `<div class="chips">${spoken}</div>` : ""}
            ${tags ? `<div class="chips">${tags}</div>` : ""}
            ${meta ? `<div class="caption-meta">${meta}</div>` : ""}
            <div class="actions">
              <a href="${url}" download>Download clip</a>
              <a href="${url}" target="_blank" rel="noreferrer">Open clip</a>
            </div>
          </div>
        </article>`;
    })
    .join("");
}

el("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = el("query").value.trim();
  if (!query) return;

  const payload = {
    query,
    top_k: Number(el("top-k").value),
    rerank: el("rerank").checked,
  };
  if (videoFilter.value) payload.video_id = videoFilter.value;

  const button = el("ask-button");
  button.disabled = true;
  askStatus.textContent = "Searching…";
  results.innerHTML = "";
  const started = performance.now();
  try {
    const data = await api("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const elapsed = Math.round(performance.now() - started);
    askStatus.textContent = `${data.results.length} result(s) in ${elapsed} ms`;
    renderResults(data.results);
  } catch (err) {
    askStatus.textContent = "";
    toast(err.message);
  } finally {
    button.disabled = false;
  }
});

/* -------------------------------------------------------------- startup */
loadVideos();
setInterval(loadVideos, 2500);
