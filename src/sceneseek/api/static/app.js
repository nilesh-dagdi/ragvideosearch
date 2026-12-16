"use strict";

const MODE_LABELS = {
  visual: "Visual",
  speech: "Speech",
  both: "Both",
};

const state = {
  videos: [],
  mode: "both",
  videoId: "",
  videoQuery: "",
  readyKey: "",
  loading: false,
  hasSearched: false,
  searching: false,
  pendingRerun: false,
};

const el = (id) => document.getElementById(id);
const videoList = el("video-list");
const queueBox = el("upload-queue");
const fileInput = el("file-input");
const dropzone = el("dropzone");
const results = el("results");
const askStatus = el("ask-status");
const toastBox = el("toast");
const scopeSummary = el("scope-summary");
const videoPicker = el("video-picker");
const videoTrigger = el("video-trigger");
const videoPopover = el("video-popover");
const videoOptions = el("video-options-list");
const clearVideo = el("clear-video");
const readyCount = el("ready-video-count");
const videoSearch = el("video-search");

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

function selectedVideo() {
  if (!state.videoId) return null;
  return state.videos.find((video) => video.id === state.videoId && video.status === "ready") ?? null;
}

function videoLabel() {
  return selectedVideo()?.filename ?? "All videos";
}

function videoMeta() {
  const video = selectedVideo();
  return video ? fmtDuration(video.duration_s) : "Library-wide";
}

function videoNameFor(id) {
  if (!id) return "";
  const video = state.videos.find((entry) => entry.id === id);
  return video ? video.filename : "";
}

function channelsForMode(mode) {
  if (mode === "visual") return ["visual"];
  if (mode === "speech") return ["speech"];
  return ["visual", "speech"];
}

function modeDescription(mode) {
  if (mode === "visual") return "visual results";
  if (mode === "speech") return "spoken results";
  return "visual and speech results";
}

function scopeText() {
  const scope = state.videoId ? `“${videoLabel()}”` : "all videos";
  return `Searching ${scope} for ${modeDescription(state.mode)}.`;
}

function updateScopeUI() {
  document.querySelectorAll(".segment").forEach((button) => {
    const active = button.dataset.mode === state.mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });

  el("video-value").textContent = videoLabel();
  el("video-meta").textContent = videoMeta();
  videoTrigger.setAttribute("aria-label", `Choose video scope: ${videoLabel()}`);
  clearVideo.hidden = !state.videoId;
  scopeSummary.textContent = scopeText();

  if (!videoPopover.hidden) renderVideoOptions();
}

function currentSearchSnapshot() {
  return {
    query: el("query").value.trim(),
    mode: state.mode,
    videoId: state.videoId,
    topK: Number(el("top-k").value),
    rerank: el("rerank").checked,
  };
}

function snapshotsEqual(left, right) {
  return (
    left.query === right.query &&
    left.mode === right.mode &&
    left.videoId === right.videoId &&
    left.topK === right.topK &&
    left.rerank === right.rerank
  );
}

function maybeRerunSearch() {
  if (!state.hasSearched || !el("query").value.trim()) return;
  if (state.searching) {
    state.pendingRerun = true;
    return;
  }
  runSearch();
}

function closeVideoPopover() {
  videoPopover.hidden = true;
  videoTrigger.setAttribute("aria-expanded", "false");
  videoTrigger.classList.remove("open");
}

function openVideoPopover() {
  state.videoQuery = "";
  videoSearch.value = "";
  videoPopover.hidden = false;
  videoTrigger.setAttribute("aria-expanded", "true");
  videoTrigger.classList.add("open");
  renderVideoOptions();
  requestAnimationFrame(() => videoSearch.focus());
}

function toggleVideoPopover() {
  if (videoPopover.hidden) openVideoPopover();
  else closeVideoPopover();
}

function renderVideoOptions() {
  const ready = state.videos.filter((video) => video.status === "ready");
  readyCount.textContent = `${ready.length} ready`;

  const query = state.videoQuery.trim().toLowerCase();
  const matches = ready.filter((video) => video.filename.toLowerCase().includes(query));
  const allSelected = !state.videoId;

  let html = `
    <button
      type="button"
      class="video-option${allSelected ? " selected" : ""}"
      data-video-option=""
      aria-pressed="${allSelected}"
    >
      <span class="option-copy">
        <strong>All videos</strong>
        <small>Search the whole library</small>
      </span>
      <span class="check">✓</span>
    </button>`;

  html += matches
    .map(
      (video) => `
        <button
          type="button"
          class="video-option${state.videoId === video.id ? " selected" : ""}"
          data-video-option="${esc(video.id)}"
          aria-pressed="${state.videoId === video.id}"
        >
          <span class="option-copy">
            <strong>${esc(video.filename)}</strong>
            <small>${fmtDuration(video.duration_s)} · ${video.segments_total || 0} segments</small>
          </span>
          <span class="check">✓</span>
        </button>`,
    )
    .join("");

  if (!matches.length && query) {
    html += `<div class="popover-empty">No ready video matches “${esc(state.videoQuery.trim())}”.</div>`;
  }

  videoOptions.innerHTML = html;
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
    syncVideoSelection();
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
            ${total ? `<span>${done}/${total} segments</span>` : ""}
            ${video.index_version ? `<span>${esc(video.index_version)}</span>` : ""}
          </div>
          ${video.error ? `<div class="error-text">${esc(video.error)}</div>` : ""}
        </div>`;
    })
    .join("");
}

function syncVideoSelection() {
  const ready = state.videos.filter((video) => video.status === "ready");
  const key = ready.map((video) => `${video.id}:${video.filename}`).join(",");
  const invalid = state.videoId && !ready.some((video) => video.id === state.videoId);
  if (invalid) state.videoId = "";
  if (key !== state.readyKey) {
    state.readyKey = key;
    updateScopeUI();
  }
  if (invalid) maybeRerunSearch();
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

/* ------------------------------------------------------- scope events */
document.querySelectorAll(".segment").forEach((button) => {
  button.addEventListener("click", () => {
    if (!button.dataset.mode || button.dataset.mode === state.mode) return;
    state.mode = button.dataset.mode;
    updateScopeUI();
    maybeRerunSearch();
  });
});

videoTrigger.addEventListener("click", toggleVideoPopover);
clearVideo.addEventListener("click", () => {
  if (!state.videoId) return;
  state.videoId = "";
  closeVideoPopover();
  updateScopeUI();
  maybeRerunSearch();
});

videoOptions.addEventListener("click", (event) => {
  const button = event.target.closest("[data-video-option]");
  if (!button) return;
  state.videoId = button.dataset.videoOption ?? "";
  closeVideoPopover();
  updateScopeUI();
  maybeRerunSearch();
});

videoSearch.addEventListener("input", (event) => {
  state.videoQuery = event.target.value;
  renderVideoOptions();
});

videoSearch.addEventListener("keydown", (event) => {
  if (event.key === "Enter") event.preventDefault();
});

document.addEventListener("click", (event) => {
  if (!videoPopover.hidden && !videoPicker.contains(event.target)) {
    closeVideoPopover();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !videoPopover.hidden) closeVideoPopover();
});

el("top-k").addEventListener("change", maybeRerunSearch);
el("rerank").addEventListener("change", maybeRerunSearch);

/* -------------------------------------------------------------- search */
function buildSearchPayload() {
  const payload = {
    query: el("query").value.trim(),
    top_k: Number(el("top-k").value),
    rerank: el("rerank").checked,
    channels: channelsForMode(state.mode),
  };
  if (state.videoId) payload.video_id = state.videoId;
  return payload;
}

function clipUrl(hit) {
  const id = encodeURIComponent(hit.video_id);
  return `/clips/${id}?start=${hit.start_s}&end=${hit.end_s}`;
}

function fmtScore(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(4) : "—";
}

function fmtInputs(inputs) {
  const entries = Object.entries(inputs || {});
  if (!entries.length) return "";
  return entries.map(([key, value]) => `${esc(key)}=${esc(fmtScore(value))}`).join(" · ");
}

function renderBreakdown(hit) {
  const steps = Array.isArray(hit.breakdown) ? hit.breakdown : [];
  let rows;
  if (steps.length) {
    rows = steps
      .map((step) => {
        const status = step.status || "info";
        const inputs = fmtInputs(step.inputs);
        return `
          <li class="score-step">
            <div class="score-step-head">
              <span class="score-step-name">${esc(step.step)}</span>
              <span class="score-step-value">${esc(fmtScore(step.value))}</span>
              <span class="gate ${esc(status)}">${esc(status)}</span>
            </div>
            <div class="score-step-formula">${esc(step.formula)}</div>
            ${inputs ? `<div class="score-inputs">${inputs}</div>` : ""}
          </li>`;
      })
      .join("");
  } else {
    const entries = Object.entries(hit.explain || {});
    rows = entries.length
      ? entries
          .map(
            ([key, value]) => `
              <li class="score-step">
                <div class="score-step-head">
                  <span class="score-step-name">${esc(key)}</span>
                  <span class="score-step-value">${esc(fmtScore(value))}</span>
                </div>
              </li>`,
          )
          .join("")
      : '<li class="score-step"><span class="score-step-name">No scoring details available.</span></li>';
  }
  const matched = (hit.matched_by || []).join(", ");
  return `
    <details class="score-log">
      <summary>
        <span>Why this clip?</span>
        <span class="score-summary-value">score ${esc(fmtScore(hit.score))}</span>
      </summary>
      <ol class="score-steps">${rows}</ol>
      <div class="score-final">
        Final score <strong>${esc(fmtScore(hit.score))}</strong>
        ${matched ? ` · matched by ${esc(matched)}` : ""}
      </div>
    </details>`;
}

function renderResults(hits) {
  if (!hits.length) {
    const alternateMode = state.mode === "speech" ? "Both" : state.mode === "both" ? "Speech" : "Both";
    results.innerHTML = `
      <div class="empty-state">
        <strong>No matching moments</strong>
        Try a broader phrase, remove the video scope, or switch to ${alternateMode}.
      </div>`;
    return;
  }

  results.innerHTML = hits
    .map((hit) => {
      const caption = hit.caption || {};
      const url = clipUrl(hit);
      const sourceName = videoNameFor(hit.video_id);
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
        ? `<blockquote class="transcript">"${esc(hit.transcript)}"</blockquote>`
        : "";
      const spoken = (hit.matched_words || [])
        .map((word) => `<span class="chip speech">${esc(word)}</span>`)
        .join("");
      const summary = caption.summary
        ? `<p class="summary">${esc(caption.summary)}</p>`
        : transcript
          ? `<p class="summary muted">Spoken moment (visual caption unavailable)</p>`
          : `<p class="summary">(no caption)</p>`;

      return `
        <article class="result-card">
          <video controls preload="none" src="${url}"></video>
          <div>
            <h3 class="result-source" title="${esc(sourceName || "Unknown source")}">${esc(sourceName || "Unknown source")}</h3>
            <div class="result-title">
              <span class="time-range">${fmtClock(hit.start_s)} → ${fmtClock(hit.end_s)}</span>
              <span class="score">score ${Number(hit.score).toFixed(3)}</span>
              <div class="chips">${chips}</div>
            </div>
            ${summary}
            ${transcript}
            ${spoken ? `<div class="chips">${spoken}</div>` : ""}
            ${tags ? `<div class="chips">${tags}</div>` : ""}
            ${meta ? `<div class="caption-meta">${meta}</div>` : ""}
            ${renderBreakdown(hit)}
            <div class="actions">
              <a href="${url}" download>Download clip</a>
              <a href="${url}" target="_blank" rel="noreferrer">Open clip</a>
            </div>
          </div>
        </article>`;
    })
    .join("");
}

async function runSearch() {
  const query = el("query").value.trim();
  if (!query) {
    el("query").focus();
    return;
  }
  if (state.searching) return;

  const payload = buildSearchPayload();
  const snapshot = currentSearchSnapshot();
  const button = el("ask-button");
  state.searching = true;
  state.hasSearched = true;
  state.pendingRerun = false;
  button.disabled = true;
  askStatus.textContent = "Searching…";
  results.innerHTML = '<div class="empty-state">Searching the library…</div>';
  const started = performance.now();

  try {
    const data = await api("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!snapshotsEqual(snapshot, currentSearchSnapshot())) {
      state.pendingRerun = true;
    } else {
      const elapsed = Math.round(performance.now() - started);
      askStatus.textContent = `${data.results.length} result(s) in ${elapsed} ms`;
      renderResults(data.results);
    }
  } catch (err) {
    if (snapshotsEqual(snapshot, currentSearchSnapshot())) {
      askStatus.textContent = "";
      results.innerHTML = `
        <div class="empty-state">
          <strong>Search failed</strong>
          ${esc(err.message)}
        </div>`;
      toast(err.message);
    }
  } finally {
    state.searching = false;
    button.disabled = false;
    if (state.pendingRerun) {
      state.pendingRerun = false;
      if (el("query").value.trim()) {
        runSearch();
      } else {
        askStatus.textContent = "";
        showInitialHint();
      }
    }
  }
}

el("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  closeVideoPopover();
  runSearch();
});

function showInitialHint() {
  results.innerHTML = `
    <div class="empty-state">
      <strong>Search video moments</strong>
      Describe what happens on screen, or ask for spoken words.
    </div>`;
}

/* -------------------------------------------------------------- startup */
updateScopeUI();
showInitialHint();
loadVideos();
setInterval(loadVideos, 2500);
