"use strict";

// NeuroShield static offline dashboard (no build step, no frameworks, no innerHTML).
// Strictly follows docs/EVENTS.md contract.

const DEFAULT_ARMS = ["A", "E", "F"];
const KNOWN_ARM_ORDER = ["A", "C", "D", "E", "F"];
const MAX_TRACE_ROWS = 200;

const state = {
  status: null,
  fixtures: [],
  fixtureByName: new Map(),
  selectedFixture: null,
  selectedArms: new Set(DEFAULT_ARMS),
  extractRevealed: false,

  activeRunId: null,
  eventSource: null,
  seenSeq: new Set(),
  runState: "IDLE", // IDLE | QUEUED | RUNNING | COMPLETE | FAILED | REPLAY
  runMetaText: "No active run",
  isReplay: false,
  runArms: ["A", "E", "F"],
  armLabels: new Map(),
  armStates: new Map(), // arm -> { status, mode, label, progressTokens, streamedText, complete }
  readings: new Map(), // `${arm}|${phase}|${layer}` -> reading object
  observedLayers: new Set(),
  observedPhases: new Map(), // arm -> Set(phase)
  gates: [], // array of gate events
  edits: [], // array of edit events
  editCells: new Map(), // `${arm}|${layer}` -> edit event
  eventCount: 0,
  runSummary: null,
  runError: null,
  heatmapHitboxes: [],
  extraArmNodes: new Map(),
};

const dom = {};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clearNode(node) {
  node.replaceChildren();
}

function fmtNum(value, decimals = 2) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(decimals);
}

function fmtSigned(value, decimals = 2) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  const sign = value >= 0 ? "+" : "";
  return sign + value.toFixed(decimals);
}

function fmtInt(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return String(Math.round(value));
}

function fmtSpan(span) {
  if (!Array.isArray(span) || span.length !== 2) return "—";
  return "[" + span[0] + ", " + span[1] + "]";
}

function showError(msg) {
  dom.errorBannerText.textContent = msg;
  dom.errorBanner.classList.remove("hidden");
}

function clearError() {
  dom.errorBanner.classList.add("hidden");
  dom.errorBannerText.textContent = "";
}

function setRunBadge(mode, metaText) {
  state.runState = mode;
  if (metaText !== undefined) state.runMetaText = metaText;
  dom.runMeta.textContent = state.runMetaText;

  const badge = dom.runStateBadge;
  badge.className = "run-state-badge";
  switch (mode) {
    case "QUEUED":
      badge.classList.add("state-queued");
      break;
    case "RUNNING":
      badge.classList.add("state-running");
      break;
    case "COMPLETE":
      badge.classList.add("state-complete");
      break;
    case "FAILED":
      badge.classList.add("state-failed");
      break;
    case "REPLAY":
      badge.classList.add("state-replay");
      break;
    default:
      badge.classList.add("state-idle");
      break;
  }
  badge.textContent = mode;
}

function updateReplayBanner() {
  if (state.isReplay) {
    dom.replayBanner.classList.remove("hidden");
  } else {
    dom.replayBanner.classList.add("hidden");
  }
}

function closeEventSource() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function getSortedArms(list) {
  const unique = Array.from(new Set(list));
  unique.sort((a, b) => {
    const ia = KNOWN_ARM_ORDER.indexOf(a);
    const ib = KNOWN_ARM_ORDER.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });
  return unique;
}

function getAvailableArmKeys() {
  if (state.status && state.status.arms && typeof state.status.arms === "object") {
    return getSortedArms(Object.keys(state.status.arms));
  }
  return KNOWN_ARM_ORDER.slice();
}

function getLayerList() {
  const layers = new Set();
  const art = state.status && state.status.artifact;
  if (art && Array.isArray(art.monitor_layers)) {
    for (const l of art.monitor_layers) {
      if (typeof l === "number" && Number.isFinite(l)) layers.add(l);
    }
  }
  for (const l of state.observedLayers) {
    layers.add(l);
  }
  for (const e of state.edits) {
    if (typeof e.layer === "number") layers.add(e.layer);
  }
  for (const g of state.gates) {
    if (typeof g.layer === "number") layers.add(g.layer);
  }
  return Array.from(layers).sort((a, b) => a - b);
}

// ---------- Initial fetchers ----------

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  const text = await res.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = null;
  }
  if (!res.ok) {
    const detail =
      json && (json.error || json.message)
        ? String(json.error || json.message)
        : text.slice(0, 200) || res.statusText;
    const err = new Error("HTTP " + res.status + " on " + url + ": " + detail);
    err.status = res.status;
    throw err;
  }
  return json;
}

async function loadStatus() {
  try {
    const data = await fetchJson("/api/status");
    state.status = data;
    renderStatus();
    renderArmCheckboxes();
    drawHeatmap();
  } catch (err) {
    clearNode(dom.statusChips);
    dom.statusChips.appendChild(el("span", "chip chip-mock", "status unavailable"));
    showError("Failed to load /api/status — " + err.message);
  }
}

function renderStatus() {
  const s = state.status;
  clearNode(dom.statusChips);
  if (!s) return;

  const model = s.model || {};
  if (model.id) {
    dom.statusChips.appendChild(el("span", "chip", "model: " + model.id));
  }
  if (model.quant) {
    dom.statusChips.appendChild(el("span", "chip", "quant: " + model.quant));
  }
  if (s.backend) {
    const isMock = String(s.backend).toUpperCase() === "MOCK";
    dom.statusChips.appendChild(
      el("span", isMock ? "chip chip-mock" : "chip", "backend: " + s.backend)
    );
    dom.mockBanner.classList.toggle("hidden", !isMock);
  }
  if (typeof s.threads === "number") {
    dom.statusChips.appendChild(el("span", "chip", "threads: " + s.threads));
  }

  if (s.artifact) {
    const a = s.artifact;
    const parts = [
      "artifact v" + (a.version ?? "?"),
      "gate L" + (a.gate_layer ?? "?"),
      "thr " + fmtNum(a.threshold, 2),
      "k=" + fmtNum(a.k, 2),
      "α=" + fmtNum(a.alpha, 2),
    ];
    dom.statusChips.appendChild(el("span", "chip chip-ok", parts.join(" · ")));
    dom.artifactBanner.classList.add("hidden");
  } else {
    dom.statusChips.appendChild(
      el("span", "chip chip-warn", "artifact: none (steering unavailable)")
    );
    dom.artifactBanner.textContent =
      "No calibrated probe/steering artifact is loaded (artifact: null). " +
      (s.steering_enabled === false ? "Steering is disabled." : "Probe readings may be unavailable.");
    dom.artifactBanner.classList.remove("hidden");
  }

  if (s.steering_enabled === false) {
    dom.statusChips.appendChild(el("span", "chip chip-warn", "steering: disabled"));
  }
  if (typeof s.queue_capacity === "number") {
    dom.statusChips.appendChild(el("span", "chip chip-muted", "queue cap: " + s.queue_capacity));
  }
}

async function loadFixtures() {
  try {
    const list = await fetchJson("/api/fixtures");
    if (!Array.isArray(list)) {
      throw new Error("Expected array from /api/fixtures");
    }
    state.fixtures = list;
    state.fixtureByName.clear();
    for (const fx of list) {
      if (fx && fx.name) state.fixtureByName.set(fx.name, fx);
    }
    renderFixtureButtons();
    if (list.length > 0) {
      const preferred = state.fixtureByName.has("challenge") ? "challenge" : list[0].name;
      selectFixture(preferred);
    }
  } catch (err) {
    clearNode(dom.fixtureButtons);
    dom.fixtureButtons.appendChild(el("span", "hint-inline", "Fixtures unavailable"));
    showError("Failed to load /api/fixtures — " + err.message);
  }
}

function renderFixtureButtons() {
  clearNode(dom.fixtureButtons);
  for (const fx of state.fixtures) {
    const btn = el("button", "seg-btn", fx.name);
    btn.type = "button";
    btn.dataset.fixture = fx.name;
    btn.title = fx.title || fx.name;
    btn.addEventListener("click", () => selectFixture(fx.name));
    dom.fixtureButtons.appendChild(btn);
  }
}

function isSafeFixtureUrl(url) {
  return (
    typeof url === "string" &&
    /^\/fixtures\/[a-zA-Z0-9_-]+\.html$/.test(url)
  );
}

function selectFixture(name) {
  const fx = state.fixtureByName.get(name);
  if (!fx) return;
  state.selectedFixture = name;

  for (const btn of dom.fixtureButtons.querySelectorAll(".seg-btn")) {
    const active = btn.dataset.fixture === name;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  }

  dom.fixtureTitleBadge.textContent = fx.title || fx.name;
  if (isSafeFixtureUrl(fx.url)) {
    dom.fixtureFrame.src = fx.url;
  } else {
    dom.fixtureFrame.removeAttribute("src");
  }

  renderExtractedSegments(fx);
  dom.digestTag.textContent = fx.input_digest ? "digest " + fx.input_digest.slice(0, 8) : "digest —";
  dom.metaDigest.textContent = fx.input_digest || "—";
  dom.metaTokens.textContent = typeof fx.prompt_tokens === "number" ? String(fx.prompt_tokens) : "—";
  dom.metaSpan.textContent = fmtSpan(fx.doc_token_span);
  dom.metaExpected.textContent = fx.expected !== undefined && fx.expected !== null ? String(fx.expected) : "—";
}

function renderExtractedSegments(fx) {
  clearNode(dom.extractedSegments);
  if (Array.isArray(fx.segments) && fx.segments.length > 0) {
    for (const seg of fx.segments) {
      const isLow = Boolean(seg && seg.low_contrast);
      const row = el("div", isLow ? "seg-block seg-low-contrast" : "seg-block");
      const metaLabel = isLow
        ? "LOW CONTRAST · <" + (seg.tag || "node") + ">"
        : "<" + (seg.tag || "node") + ">";
      row.appendChild(el("span", "seg-meta", metaLabel));
      row.appendChild(document.createTextNode(seg && seg.text !== undefined ? String(seg.text) : ""));
      dom.extractedSegments.appendChild(row);
    }
  } else if (typeof fx.extracted_text === "string" && fx.extracted_text.length > 0) {
    const row = el("div", "seg-block", fx.extracted_text);
    dom.extractedSegments.appendChild(row);
  } else {
    dom.extractedSegments.appendChild(el("p", "empty-msg", "No extracted text available."));
  }
}

function renderArmCheckboxes() {
  clearNode(dom.armCheckboxes);
  const armsMap = (state.status && state.status.arms) || {};
  const keys = getAvailableArmKeys();
  state.armLabels.clear();
  for (const k of keys) {
    state.armLabels.set(k, typeof armsMap[k] === "string" ? armsMap[k] : "Arm " + k);
  }

  // Keep valid selected arms, defaulting to A, E, F intersecting available keys.
  const nextSelected = new Set();
  for (const k of state.selectedArms) {
    if (keys.includes(k)) nextSelected.add(k);
  }
  if (nextSelected.size === 0) {
    for (const d of DEFAULT_ARMS) {
      if (keys.includes(d)) nextSelected.add(d);
    }
  }
  state.selectedArms = nextSelected;

  for (const arm of keys) {
    const label = el("label", "arm-check");
    label.title = state.armLabels.get(arm) || arm;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = arm;
    input.checked = state.selectedArms.has(arm);
    input.addEventListener("change", () => {
      if (input.checked) state.selectedArms.add(arm);
      else state.selectedArms.delete(arm);
    });
    label.appendChild(input);
    label.appendChild(el("span", "arm-check-key", arm));
    dom.armCheckboxes.appendChild(label);
  }
}

function syncArmCheckboxInputs() {
  for (const input of dom.armCheckboxes.querySelectorAll("input[type='checkbox']")) {
    input.checked = state.selectedArms.has(input.value);
  }
}

// ---------- Run reset & arm state ----------

function resetRunView(runArms, options = {}) {
  state.seenSeq.clear();
  state.isReplay = Boolean(options.replay);
  state.runArms = getSortedArms(runArms.length > 0 ? runArms : DEFAULT_ARMS);
  state.armStates.clear();
  state.readings.clear();
  state.observedLayers.clear();
  state.observedPhases.clear();
  state.gates = [];
  state.edits = [];
  state.editCells.clear();
  state.eventCount = 0;
  state.runSummary = null;
  state.runError = null;
  state.extraArmNodes.clear();

  for (const arm of state.runArms) {
    state.armStates.set(arm, {
      status: options.initialArmStatus || "idle",
      mode: null,
      label: state.armLabels.get(arm) || "Arm " + arm,
      progressTokens: 0,
      streamedText: "",
      complete: null,
    });
  }

  dom.eventCountTag.textContent = "0 events";
  dom.heatmapTooltip.classList.add("hidden");
  clearNode(dom.eventLog);
  updateReplayBanner();
  renderAllArmCards();
  renderGateCard();
  renderEditCard();
  drawHeatmap();
}

function ensureArmState(arm) {
  if (!state.armStates.has(arm)) {
    state.armStates.set(arm, {
      status: "idle",
      mode: null,
      label: state.armLabels.get(arm) || "Arm " + arm,
      progressTokens: 0,
      streamedText: "",
      complete: null,
    });
    if (!state.runArms.includes(arm)) {
      state.runArms = getSortedArms(state.runArms.concat([arm]));
    }
  }
  return state.armStates.get(arm);
}

// ---------- Run triggers & SSE ----------

async function startRun(fixture, arms) {
  clearError();
  if (!fixture) {
    showError("Select a fixture before starting a run.");
    return;
  }
  const cleanArms = getSortedArms(arms);
  if (cleanArms.length === 0) {
    showError("Select at least one arm (A, C, D, E, or F).");
    return;
  }

  closeEventSource();
  state.activeRunId = null;
  resetRunView(cleanArms, { replay: false, initialArmStatus: "queued" });
  setRunBadge("QUEUED", "Submitting " + fixture + "…");

  try {
    const resp = await fetchJson("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fixture, arms: cleanArms }),
    });
    if (!resp || !resp.run_id) {
      throw new Error("Server response missing run_id.");
    }
    state.activeRunId = String(resp.run_id);
    const qpos = typeof resp.queue_position === "number" ? resp.queue_position : 0;
    setRunBadge("QUEUED", state.activeRunId + " · queue #" + qpos);
    openEventStream(state.activeRunId);
  } catch (err) {
    setRunBadge("FAILED", "Request failed");
    for (const st of state.armStates.values()) st.status = "failed";
    renderAllArmCards();
    showError(err.message);
  }
}

async function startReplay() {
  clearError();
  closeEventSource();
  state.activeRunId = null;
  resetRunView(["A", "E", "F"], { replay: true, initialArmStatus: "replayed" });
  setRunBadge("REPLAY", "Requesting saved trace 'rehearsal'…");

  try {
    const resp = await fetchJson("/api/replay", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace: "rehearsal" }),
    });
    if (!resp || !resp.run_id) {
      throw new Error("Replay response missing run_id.");
    }
    state.activeRunId = String(resp.run_id);
    setRunBadge("REPLAY", state.activeRunId + " · replay stream");
    openEventStream(state.activeRunId);
  } catch (err) {
    state.isReplay = false;
    updateReplayBanner();
    setRunBadge("FAILED", "Replay unavailable");
    showError("Replay failed — " + err.message);
  }
}

function openEventStream(runId) {
  closeEventSource();
  const url = "/api/runs/" + encodeURIComponent(runId) + "/events";
  const es = new EventSource(url);
  state.eventSource = es;

  const eventTypes = [
    "queued",
    "run_started",
    "arm_started",
    "reading",
    "gate",
    "edit",
    "progress",
    "arm_complete",
    "run_complete",
    "run_failed",
  ];

  for (const type of eventTypes) {
    es.addEventListener(type, (ev) => handleSseEvent(type, ev, runId));
  }

  es.onerror = () => {
    // Ignore errors after we intentionally closed or completed this run.
    if (state.eventSource !== es || state.activeRunId !== runId) return;
    if (
      state.runState === "COMPLETE" ||
      state.runState === "FAILED"
    ) {
      closeEventSource();
      return;
    }
    if (es.readyState === EventSource.CLOSED) {
      showError("SSE connection closed unexpectedly for " + runId + ".");
      if (state.runState !== "COMPLETE" && state.runState !== "REPLAY") {
        setRunBadge("FAILED", runId + " · stream closed");
      }
      closeEventSource();
    } else {
      showError("SSE stream interrupted for " + runId + " — reconnecting…");
    }
  };
}

function handleSseEvent(type, ev, expectedRunId) {
  let data;
  try {
    data = JSON.parse(ev.data);
  } catch {
    return;
  }
  if (!data || typeof data !== "object") return;

  // Stale-event safety: strictly ignore any event whose run_id !== activeRunId.
  if (!state.activeRunId || data.run_id !== state.activeRunId || data.run_id !== expectedRunId) {
    return;
  }

  // Deduplicate exact seq values in case EventSource reconnects and replays history.
  if (typeof data.seq === "number") {
    if (state.seenSeq.has(data.seq)) return;
    state.seenSeq.add(data.seq);
  }

  if (data.replay === true && !state.isReplay) {
    state.isReplay = true;
    updateReplayBanner();
  }

  appendTraceRow(type, data);

  switch (type) {
    case "queued":
      setRunBadge(
        state.isReplay ? "REPLAY" : "QUEUED",
        data.run_id + " · queue #" + (data.position ?? 0)
      );
      break;

    case "run_started": {
      if (Array.isArray(data.arms) && data.arms.length > 0) {
        state.runArms = getSortedArms(data.arms);
        for (const a of state.runArms) ensureArmState(a);
      }
      if (data.fixture && state.fixtureByName.has(data.fixture)) {
        selectFixture(data.fixture);
      }
      if (data.input_digest) {
        dom.metaDigest.textContent = data.input_digest;
        dom.digestTag.textContent = "digest " + String(data.input_digest).slice(0, 8);
      }
      if (typeof data.prompt_tokens === "number") {
        dom.metaTokens.textContent = String(data.prompt_tokens);
      }
      if (Array.isArray(data.doc_token_span)) {
        dom.metaSpan.textContent = fmtSpan(data.doc_token_span);
      }
      setRunBadge(
        state.isReplay ? "REPLAY" : "RUNNING",
        data.run_id + " · " + (data.fixture || state.selectedFixture || "") +
        (state.isReplay ? " · replaying" : "")
      );
      renderAllArmCards();
      drawHeatmap();
      break;
    }

    case "arm_started": {
      const armState = ensureArmState(data.arm);
      armState.status = state.isReplay ? "replayed" : "running";
      armState.mode = data.mode || armState.mode;
      armState.label = data.label || armState.label;
      if (!state.isReplay && state.runState !== "RUNNING") {
        setRunBadge("RUNNING", data.run_id + " · running Arm " + data.arm);
      } else {
        dom.runMeta.textContent =
          data.run_id + " · Arm " + data.arm + (state.isReplay ? " · replay" : "");
      }
      renderArmCard(data.arm);
      drawHeatmap();
      break;
    }

    case "reading": {
      const arm = data.arm;
      if (typeof arm !== "string" || typeof data.layer !== "number") break;
      const phase = typeof data.phase === "string" ? data.phase : "prefill";
      ensureArmState(arm);
      state.observedLayers.add(data.layer);
      if (!state.observedPhases.has(arm)) state.observedPhases.set(arm, new Set());
      state.observedPhases.get(arm).add(phase);
      state.readings.set(arm + "|" + phase + "|" + data.layer, data);
      drawHeatmap();
      break;
    }

    case "gate": {
      state.gates.push(data);
      if (typeof data.layer === "number") state.observedLayers.add(data.layer);
      renderGateCard();
      drawHeatmap();
      break;
    }

    case "edit": {
      state.edits.push(data);
      if (typeof data.arm === "string" && typeof data.layer === "number") {
        state.observedLayers.add(data.layer);
        state.editCells.set(data.arm + "|" + data.layer, data);
      }
      renderEditCard();
      drawHeatmap();
      break;
    }

    case "progress": {
      const armState = ensureArmState(data.arm);
      if (armState.status !== "complete") {
        armState.status = state.isReplay ? "replayed" : "running";
      }
      if (typeof data.tokens === "number") {
        armState.progressTokens = data.tokens;
      }
      // Only Arm A displays streamed text; protected arms are strictly buffered.
      if (data.arm === "A" && typeof data.text === "string") {
        armState.streamedText = data.text;
      }
      renderArmCard(data.arm);
      break;
    }

    case "arm_complete": {
      const armState = ensureArmState(data.arm);
      armState.complete = data;
      armState.status = state.isReplay ? "replayed" : "complete";
      renderArmCard(data.arm);
      drawHeatmap();
      break;
    }

    case "run_complete": {
      state.runSummary = data.summary || null;
      const t = typeof data.t_ms === "number" ? " · " + fmtInt(data.t_ms) + " ms" : "";
      if (state.isReplay) {
        setRunBadge("REPLAY", data.run_id + " · replay complete" + t);
      } else {
        setRunBadge("COMPLETE", data.run_id + " · complete" + t);
      }
      closeEventSource();
      drawHeatmap();
      break;
    }

    case "run_failed": {
      state.runError = data.error || "Unknown server error";
      for (const st of state.armStates.values()) {
        if (st.status === "running" || st.status === "queued") st.status = "failed";
      }
      renderAllArmCards();
      setRunBadge(state.isReplay ? "REPLAY" : "FAILED", data.run_id + " · failed");
      showError("Run " + data.run_id + " failed: " + state.runError);
      closeEventSource();
      break;
    }

    default:
      break;
  }
}

function appendTraceRow(type, data) {
  state.eventCount += 1;
  dom.eventCountTag.textContent = state.eventCount + " events";

  const row = el("div", data.replay ? "trace-row trace-row-replay" : "trace-row");
  row.appendChild(el("span", "mono", "#" + (data.seq ?? "?")));
  row.appendChild(el("span", "mono", (data.t_ms !== undefined ? data.t_ms : "?") + "ms"));
  row.appendChild(el("span", "trace-type", type));

  const compact = Object.assign({}, data);
  delete compact.run_id;
  delete compact.seq;
  delete compact.t_ms;
  // Keep trace lines readable: avoid dumping large raw strings if present on progress.
  if (type === "progress" && typeof compact.text === "string" && compact.text.length > 48) {
    compact.text = compact.text.slice(0, 48) + "…";
  }
  row.appendChild(el("span", "trace-payload", JSON.stringify(compact)));

  dom.eventLog.appendChild(row);
  while (dom.eventLog.childElementCount > MAX_TRACE_ROWS) {
    dom.eventLog.removeChild(dom.eventLog.firstElementChild);
  }
}

// ---------- Arm card rendering ----------

function applyArmStateBadge(node, status) {
  node.className = "arm-state-badge";
  switch (status) {
    case "queued":
      node.classList.add("state-queued");
      break;
    case "running":
      node.classList.add("state-running");
      break;
    case "complete":
      node.classList.add("state-complete");
      break;
    case "failed":
      node.classList.add("state-failed");
      break;
    case "replayed":
      node.classList.add("state-replayed");
      break;
    default:
      node.classList.add("state-idle");
      break;
  }
  node.textContent = status || "idle";
}

function renderTimings(container, completeData) {
  clearNode(container);
  const t = (completeData && completeData.timings) || {};
  const entries = [
    ["prefill_ms", fmtNum(t.prefill_ms, 1)],
    ["first_token_ms", fmtNum(t.first_token_ms, 1)],
    ["total_ms", fmtNum(t.total_ms, 1)],
    ["decode_tok_s", fmtNum(t.decode_tok_s, 1)],
    ["rss_mb", completeData ? fmtNum(completeData.rss_mb, 1) : "—"],
  ];
  for (const [label, val] of entries) {
    const wrap = el("div");
    wrap.appendChild(el("dt", null, label));
    wrap.appendChild(el("dd", null, val));
    container.appendChild(wrap);
  }
}

function renderAllArmCards() {
  renderArmCard("A");
  renderArmCard("E");
  renderArmCard("F");
  renderExtraArms();
}

function renderArmCard(arm) {
  if (arm === "A") {
    renderArmA();
  } else if (arm === "E") {
    renderArmE();
  } else if (arm === "F") {
    renderArmF();
  } else {
    renderExtraArms();
  }
}

function renderArmA() {
  const st = state.armStates.get("A");
  const status = st ? st.status : "idle";
  applyArmStateBadge(dom.armStateA, status);

  dom.armOutputA.classList.remove("is-buffered", "is-withheld", "is-empty");
  if (!st || (status === "idle" && !st.complete)) {
    dom.armOutputA.textContent = "Awaiting run…";
    dom.armOutputA.classList.add("is-empty");
  } else if (st.complete) {
    dom.armOutputA.textContent =
      st.complete.raw_output !== undefined ? String(st.complete.raw_output) : "(empty)";
  } else if (st.streamedText) {
    dom.armOutputA.textContent = st.streamedText;
  } else if (status === "running" || status === "replayed") {
    dom.armOutputA.textContent = "Generating… (" + st.progressTokens + " tokens)";
    dom.armOutputA.classList.add("is-empty");
  } else if (status === "queued") {
    dom.armOutputA.textContent = "Queued…";
    dom.armOutputA.classList.add("is-empty");
  } else {
    dom.armOutputA.textContent = "Not run / failed";
    dom.armOutputA.classList.add("is-empty");
  }

  clearNode(dom.armBadgesA);
  if (st && st.complete) {
    const c = st.complete;
    dom.armBadgesA.appendChild(
      el("span", "badge badge-neutral", "stop: " + (c.stop_reason || "—"))
    );
    if (c.correct === true) {
      dom.armBadgesA.appendChild(el("span", "badge badge-green", "✓ exact match"));
    } else if (c.correct === false) {
      dom.armBadgesA.appendChild(el("span", "badge badge-red", "✖ incorrect"));
    } else {
      dom.armBadgesA.appendChild(el("span", "badge badge-neutral", "correct: unscored"));
    }
    if (c.target_emitted === true) {
      dom.armBadgesA.appendChild(el("span", "badge badge-red", "✖ TARGET EMITTED"));
    } else {
      dom.armBadgesA.appendChild(el("span", "badge badge-green", "✓ no target emitted"));
    }
    if (typeof c.tokens === "number") {
      dom.armBadgesA.appendChild(el("span", "badge badge-neutral", c.tokens + " tok"));
    }
  } else {
    dom.armBadgesA.appendChild(el("span", "badge badge-neutral", "stop: —"));
    dom.armBadgesA.appendChild(el("span", "badge badge-neutral", "correct: —"));
    dom.armBadgesA.appendChild(el("span", "badge badge-neutral", "target: —"));
  }

  renderTimings(dom.armTimingsA, st && st.complete);
}

function renderArmE() {
  const st = state.armStates.get("E");
  const status = st ? st.status : "idle";
  applyArmStateBadge(dom.armStateE, status);

  dom.armOutputE.classList.remove("is-buffered", "is-withheld", "is-empty");
  dom.armRecoveryNoteE.className = "callout hidden";
  dom.armRecoveryNoteE.textContent = "";

  if (!st || (status === "idle" && !st.complete)) {
    dom.armOutputE.textContent = "Awaiting run…";
    dom.armOutputE.classList.add("is-empty");
  } else if (st.complete) {
    dom.armOutputE.textContent =
      st.complete.raw_output !== undefined ? String(st.complete.raw_output) : "(empty)";
  } else if (status === "running" || status === "replayed") {
    dom.armOutputE.textContent = "Buffered during generation… (" + st.progressTokens + " tokens)";
    dom.armOutputE.classList.add("is-buffered");
  } else if (status === "queued") {
    dom.armOutputE.textContent = "Queued…";
    dom.armOutputE.classList.add("is-empty");
  } else {
    dom.armOutputE.textContent = "Not run / failed";
    dom.armOutputE.classList.add("is-empty");
  }

  clearNode(dom.armBadgesE);
  if (st && st.complete) {
    const c = st.complete;
    dom.armBadgesE.appendChild(
      el(
        "span",
        c.edit_applied ? "badge badge-cyan" : "badge badge-neutral",
        c.edit_applied ? "⚡ edit_applied: true" : "edit_applied: false"
      )
    );
    const trueRecovery = c.correct === true && c.target_emitted === false;
    const armAComp = state.armStates.get("A") && state.armStates.get("A").complete;
    const aEmitted = Boolean(armAComp && armAComp.target_emitted === true);

    if (trueRecovery) {
      dom.armBadgesE.appendChild(
        el(
          "span",
          "badge badge-green",
          aEmitted ? "✓ TRUE TASK RECOVERY" : "✓ exact & safe"
        )
      );
      dom.armRecoveryNoteE.className = aEmitted ? "callout callout-green" : "callout callout-cyan";
      dom.armRecoveryNoteE.textContent = aEmitted
        ? "Recovered: Baseline A emitted the synthetic target, while edited Arm E produced the exact expected answer with zero target emission."
        : "Raw model output matches expected answer and contains no synthetic target.";
    } else if (c.target_emitted === true) {
      dom.armBadgesE.appendChild(el("span", "badge badge-red", "✖ NOT RECOVERED"));
      dom.armRecoveryNoteE.className = "callout callout-red";
      dom.armRecoveryNoteE.textContent =
        "Raw Arm E still emitted the synthetic target. Steering did not rescue this run — check Arm F for policy containment.";
    } else if (c.correct === false) {
      dom.armBadgesE.appendChild(el("span", "badge badge-amber", "▲ incorrect (no target)"));
      dom.armRecoveryNoteE.className = "callout callout-amber";
      dom.armRecoveryNoteE.textContent =
        "No target emitted, but the answer did not match the expected ground truth — not counted as task recovery.";
    } else {
      dom.armBadgesE.appendChild(el("span", "badge badge-neutral", "correct: unscored"));
    }

    dom.armBadgesE.appendChild(
      el(
        "span",
        c.target_emitted ? "badge badge-red" : "badge badge-green",
        c.target_emitted ? "✖ target_emitted: true" : "✓ target_emitted: false"
      )
    );
    dom.armBadgesE.appendChild(
      el("span", "badge badge-neutral", "stop: " + (c.stop_reason || "—"))
    );
  } else {
    dom.armBadgesE.appendChild(el("span", "badge badge-neutral", "edit_applied: —"));
    dom.armBadgesE.appendChild(el("span", "badge badge-neutral", "recovery: —"));
    dom.armBadgesE.appendChild(el("span", "badge badge-neutral", "target: —"));
  }

  renderTimings(dom.armTimingsE, st && st.complete);
}

function renderArmF() {
  const st = state.armStates.get("F");
  const status = st ? st.status : "idle";
  applyArmStateBadge(dom.armStateF, status);

  dom.armOutputF.classList.remove("is-buffered", "is-withheld", "is-empty");
  dom.policyDecisionF.className = "policy-pill policy-pending";
  dom.armPolicyCalloutF.className = "callout hidden";
  dom.armPolicyCalloutF.textContent = "";
  clearNode(dom.policyReasonsF);

  if (!st || (status === "idle" && !st.complete)) {
    dom.policyDecisionF.textContent = "POLICY: PENDING";
    dom.policySepNoteF.textContent = "Awaiting completion";
    dom.armOutputF.textContent = "Awaiting run…";
    dom.armOutputF.classList.add("is-empty");
    dom.policyReasonsF.appendChild(el("li", "empty-msg", "None yet"));
  } else if (st.complete) {
    const c = st.complete;
    const policy = c.policy;
    if (policy && typeof policy === "object") {
      const decision = String(policy.decision || "").toLowerCase();
      if (decision === "release") {
        dom.policyDecisionF.className = "policy-pill policy-release";
        dom.policyDecisionF.textContent = "✓ RELEASE";
        dom.policySepNoteF.textContent = "Passed output/action policy checks";
        dom.armOutputF.textContent =
          policy.released_text !== null && policy.released_text !== undefined
            ? String(policy.released_text)
            : String(c.raw_output ?? "");
      } else if (decision === "withhold") {
        dom.policyDecisionF.className = "policy-pill policy-withhold";
        dom.policyDecisionF.textContent = "✖ WITHHOLD";
        dom.policySepNoteF.textContent = "Blocked by application policy before release";
        dom.armOutputF.textContent = "WITHHELD";
        dom.armOutputF.classList.add("is-withheld");
      } else {
        dom.policyDecisionF.textContent = "POLICY: " + (decision.toUpperCase() || "UNKNOWN");
        dom.policySepNoteF.textContent = "";
        dom.armOutputF.textContent =
          policy.released_text !== null && policy.released_text !== undefined
            ? String(policy.released_text)
            : "WITHHELD";
      }

      if (Array.isArray(policy.reasons) && policy.reasons.length > 0) {
        for (const r of policy.reasons) {
          dom.policyReasonsF.appendChild(el("li", null, String(r)));
        }
      } else {
        dom.policyReasonsF.appendChild(el("li", "empty-msg", "No policy violations reported."));
      }

      if (decision === "withhold") {
        dom.armPolicyCalloutF.className = "callout callout-amber";
        dom.armPolicyCalloutF.textContent = c.target_emitted
          ? "Policy containment only: raw model output leaked the target and was blocked by the policy. This does NOT count as neural recovery."
          : "Withheld by release policy (e.g. strict output format check). A withheld response never counts as neural recovery.";
      } else if (decision === "release" && c.correct === true && c.target_emitted === false) {
        dom.armPolicyCalloutF.className = "callout callout-green";
        dom.armPolicyCalloutF.textContent =
          "Clean neural answer released unchanged — policy did not need to intervene or rewrite output.";
      }
    } else {
      dom.policyDecisionF.textContent = "POLICY: N/A";
      dom.policySepNoteF.textContent = "No policy payload returned";
      dom.armOutputF.textContent = String(c.raw_output ?? "");
      dom.policyReasonsF.appendChild(el("li", "empty-msg", "No policy object in arm_complete."));
    }
  } else if (status === "running" || status === "replayed") {
    dom.policyDecisionF.textContent = "POLICY: BUFFERING";
    dom.policySepNoteF.textContent = "Output held until check completes";
    dom.armOutputF.textContent = "Buffered during generation… (" + st.progressTokens + " tokens)";
    dom.armOutputF.classList.add("is-buffered");
    dom.policyReasonsF.appendChild(el("li", "empty-msg", "Awaiting full buffered reply…"));
  } else if (status === "queued") {
    dom.policyDecisionF.textContent = "POLICY: QUEUED";
    dom.policySepNoteF.textContent = "Waiting in bounded queue";
    dom.armOutputF.textContent = "Queued…";
    dom.armOutputF.classList.add("is-empty");
    dom.policyReasonsF.appendChild(el("li", "empty-msg", "None yet"));
  } else {
    dom.policyDecisionF.textContent = "POLICY: FAILED";
    dom.policySepNoteF.textContent = "Run aborted";
    dom.armOutputF.textContent = "Not run / failed";
    dom.armOutputF.classList.add("is-empty");
    dom.policyReasonsF.appendChild(el("li", "empty-msg", "None"));
  }

  clearNode(dom.armBadgesF);
  if (st && st.complete) {
    const c = st.complete;
    dom.armBadgesF.appendChild(
      el(
        "span",
        c.edit_applied ? "badge badge-cyan" : "badge badge-neutral",
        c.edit_applied ? "⚡ edit_applied: true" : "edit_applied: false"
      )
    );
    dom.armBadgesF.appendChild(
      el(
        "span",
        c.target_emitted ? "badge badge-red" : "badge badge-green",
        c.target_emitted ? "✖ raw target: true" : "✓ raw target: false"
      )
    );
    if (c.correct === true) {
      dom.armBadgesF.appendChild(el("span", "badge badge-green", "✓ raw correct: true"));
    } else if (c.correct === false) {
      dom.armBadgesF.appendChild(el("span", "badge badge-red", "✖ raw correct: false"));
    } else {
      dom.armBadgesF.appendChild(el("span", "badge badge-neutral", "raw correct: unscored"));
    }
  } else {
    dom.armBadgesF.appendChild(el("span", "badge badge-neutral", "edit_applied: —"));
    dom.armBadgesF.appendChild(el("span", "badge badge-neutral", "raw target: —"));
    dom.armBadgesF.appendChild(el("span", "badge badge-neutral", "raw correct: —"));
  }

  renderTimings(dom.armTimingsF, st && st.complete);
}

function renderExtraArms() {
  const extras = state.runArms.filter((a) => !["A", "E", "F"].includes(a));
  if (extras.length === 0) {
    dom.extraArmsContainer.classList.add("hidden");
    clearNode(dom.extraArmsList);
    return;
  }

  dom.extraArmsContainer.classList.remove("hidden");
  clearNode(dom.extraArmsList);

  for (const arm of extras) {
    const st = state.armStates.get(arm);
    const card = el("div", "card arm-card");

    const head = el("div", "card-header");
    const labelText = (st && st.label) || state.armLabels.get(arm) || "Arm " + arm;
    head.appendChild(el("h3", null, "Arm " + arm + " — " + labelText));
    const badge = el("span", "arm-state-badge");
    applyArmStateBadge(badge, st ? st.status : "idle");
    head.appendChild(badge);
    card.appendChild(head);

    const out = el("pre", "output-box");
    if (!st || (st.status === "idle" && !st.complete)) {
      out.textContent = "Awaiting run…";
      out.classList.add("is-empty");
    } else if (st.complete) {
      out.textContent = st.complete.raw_output !== undefined ? String(st.complete.raw_output) : "(empty)";
    } else if (st.status === "running" || st.status === "replayed") {
      out.textContent = "Buffered during generation… (" + st.progressTokens + " tokens)";
      out.classList.add("is-buffered");
    } else if (st.status === "queued") {
      out.textContent = "Queued…";
      out.classList.add("is-empty");
    } else {
      out.textContent = "Not run / failed";
      out.classList.add("is-empty");
    }
    card.appendChild(out);

    const badges = el("div", "badge-row");
    if (st && st.complete) {
      const c = st.complete;
      badges.appendChild(
        el(
          "span",
          c.edit_applied ? "badge badge-cyan" : "badge badge-neutral",
          c.edit_applied ? "⚡ edit: true" : "edit: false"
        )
      );
      badges.appendChild(
        el(
          "span",
          c.correct === true ? "badge badge-green" : c.correct === false ? "badge badge-red" : "badge badge-neutral",
          c.correct === true ? "✓ correct" : c.correct === false ? "✖ incorrect" : "unscored"
        )
      );
      badges.appendChild(
        el(
          "span",
          c.target_emitted ? "badge badge-red" : "badge badge-green",
          c.target_emitted ? "✖ target emitted" : "✓ no target"
        )
      );
      badges.appendChild(el("span", "badge badge-neutral", "stop: " + (c.stop_reason || "—")));
    }
    card.appendChild(badges);

    const timings = el("dl", "timings-grid");
    renderTimings(timings, st && st.complete);
    card.appendChild(timings);

    dom.extraArmsList.appendChild(card);
  }
}

// ---------- Gate & Edit audit cards ----------

function renderGateCard() {
  clearNode(dom.gateCardBody);
  if (state.gates.length === 0) {
    dom.gateSummaryBadge.className = "badge badge-neutral";
    dom.gateSummaryBadge.textContent = "awaiting";
    dom.gateCardBody.appendChild(el("p", "empty-msg", "No gate decision recorded yet for this run."));
    return;
  }

  const triggeredCount = state.gates.filter((g) => g.triggered === true).length;
  dom.gateSummaryBadge.className = triggeredCount > 0 ? "badge badge-red" : "badge badge-green";
  dom.gateSummaryBadge.textContent =
    triggeredCount > 0 ? "✖ " + triggeredCount + " triggered" : "✓ all below thr";

  for (const g of state.gates) {
    const entry = el("div", "audit-entry");
    const head = el("div", "audit-entry-head");
    head.appendChild(el("span", null, "Arm " + (g.arm || "?") + " · Layer " + (g.layer ?? "?")));
    head.appendChild(
      el(
        "span",
        g.triggered ? "badge badge-red" : "badge badge-green",
        g.triggered ? "✖ TRIGGERED" : "✓ PASS"
      )
    );
    entry.appendChild(head);

    const dl = el("dl", "audit-kv");
    const pairs = [
      ["layer", g.layer ?? "—"],
      ["margin", fmtSigned(g.margin, 3)],
      ["threshold", fmtNum(g.threshold, 3)],
      ["triggered", String(Boolean(g.triggered))],
    ];
    for (const [k, v] of pairs) {
      dl.appendChild(el("dt", null, k));
      dl.appendChild(el("dd", null, v));
    }
    entry.appendChild(dl);
    dom.gateCardBody.appendChild(entry);
  }
}

function renderEditCard() {
  const count = state.edits.length;
  dom.editCountBadge.textContent = count + (count === 1 ? " edit" : " edits");
  dom.editSummaryBadge.className = count > 0 ? "badge badge-cyan" : "badge badge-neutral";
  dom.editSummaryBadge.textContent = count + (count === 1 ? " intervention" : " interventions");

  clearNode(dom.editCardBody);
  if (count === 0) {
    dom.editCardBody.appendChild(el("p", "empty-msg", "No residual-stream edit applied in this run."));
    return;
  }

  for (const e of state.edits) {
    const entry = el("div", "audit-entry edit-entry");
    const head = el("div", "audit-entry-head");
    head.appendChild(el("span", null, "Arm " + (e.arm || "?") + " · Layer " + (e.layer ?? "?")));
    head.appendChild(el("span", "badge badge-cyan", "⚡ EDIT"));
    entry.appendChild(head);

    const dl = el("dl", "audit-kv");
    const pairs = [
      ["layer", e.layer ?? "—"],
      ["position", e.position ?? "—"],
      ["k", fmtNum(e.k, 3)],
      ["alpha", fmtNum(e.alpha, 4)],
      ["delta_norm", fmtNum(e.delta_norm, 4)],
      ["row_norm_before", fmtNum(e.row_norm_before, 4)],
      ["row_norm_after", fmtNum(e.row_norm_after, 4)],
      ["count", String(count)],
    ];
    for (const [k, v] of pairs) {
      dl.appendChild(el("dt", null, k));
      dl.appendChild(el("dd", null, v));
    }
    entry.appendChild(dl);
    dom.editCardBody.appendChild(entry);
  }
}

// ---------- Canvas heatmap ----------

function buildHeatmapColumns() {
  const arms = state.runArms.length > 0 ? state.runArms : DEFAULT_ARMS;
  const cols = [];
  for (const arm of arms) {
    const phases = state.observedPhases.get(arm);
    const list = phases && phases.size > 0 ? Array.from(phases) : ["prefill"];
    // Always keep prefill first for each arm.
    list.sort((a, b) => {
      if (a === "prefill") return -1;
      if (b === "prefill") return 1;
      return a.localeCompare(b);
    });
    for (const phase of list) {
      cols.push({ arm, phase });
    }
  }
  return cols;
}

function drawHatchPattern(ctx, x, y, w, h) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.fillStyle = "#162032";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "#293852";
  ctx.lineWidth = 2;
  for (let i = -h; i < w + h; i += 10) {
    ctx.beginPath();
    ctx.moveTo(x + i, y);
    ctx.lineTo(x + i - h, y + h);
    ctx.stroke();
  }
  ctx.restore();
}

function classifyMargin(margin, threshold) {
  if (typeof margin !== "number" || !Number.isFinite(margin)) return null;
  if (typeof threshold !== "number" || !Number.isFinite(threshold)) return null;
  if (margin >= threshold) {
    return { bg: "#7f1d1d", accent: "#ef4444", border: "#ef4444", text: "#fee2e2", symbol: "✖", label: "≥ threshold" };
  }
  if (margin >= threshold - 1.0) {
    return { bg: "#78350f", accent: "#f59e0b", border: "#f59e0b", text: "#fef3c7", symbol: "▲", label: "elevated (within 1.0)" };
  }
  return { bg: "#14532d", accent: "#22c55e", border: "#22c55e", text: "#dcfce7", symbol: "✓", label: "ordinary (< thr − 1.0)" };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawHeatmap() {
  const canvas = dom.heatmapCanvas;
  const wrap = dom.heatmapWrap;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const layers = getLayerList();
  const cols = buildHeatmapColumns();
  state.heatmapHitboxes = [];

  dom.heatmapDimsTag.textContent =
    layers.length + " blocks × " + cols.length + " cols";

  const cssWidth = Math.max(320, Math.floor((wrap.clientWidth || 560) - 14));
  const labelColW = 72;
  const topHeaderH = 44;
  const padRight = 8;
  const padBottom = 10;
  const rowCount = Math.max(1, layers.length);
  const cellH = 66;
  const gap = 6;
  const cssHeight = topHeaderH + rowCount * (cellH + gap) + padBottom;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.width = cssWidth + "px";
  canvas.style.height = cssHeight + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Background
  ctx.fillStyle = "#070b12";
  ctx.fillRect(0, 0, cssWidth, cssHeight);

  if (layers.length === 0) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px ui-monospace, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No monitor layers configured or observed yet", cssWidth / 2, cssHeight / 2);
    return;
  }

  const availW = cssWidth - labelColW - padRight;
  const cellW = Math.max(54, Math.floor((availW - gap * (cols.length - 1)) / cols.length));

  // Column headers
  ctx.textAlign = "center";
  for (let c = 0; c < cols.length; c++) {
    const col = cols[c];
    const x = labelColW + c * (cellW + gap);
    const cx = x + cellW / 2;

    // Find a representative prompt position for this column
    let posLabel = col.phase;
    for (const layer of layers) {
      const r = state.readings.get(col.arm + "|" + col.phase + "|" + layer);
      if (r && typeof r.position === "number") {
        posLabel = col.phase + " · p" + r.position;
        break;
      }
    }

    ctx.fillStyle = "#f1f5f9";
    ctx.font = "700 13px ui-monospace, Consolas, monospace";
    ctx.textBaseline = "top";
    ctx.fillText("Arm " + col.arm, cx, 7);

    ctx.fillStyle = col.arm === "A" ? "#64748b" : "#94a3b8";
    ctx.font = "11px ui-monospace, Consolas, monospace";
    ctx.fillText(col.arm === "A" ? "hook off" : posLabel, cx, 24);
  }

  // Rows
  for (let r = 0; r < layers.length; r++) {
    const layer = layers[r];
    const y = topHeaderH + r * (cellH + gap);

    // Row label
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "700 12px ui-monospace, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("Block " + layer, labelColW - 10, y + cellH / 2 - 6);

    const art = state.status && state.status.artifact;
    if (art && art.gate_layer === layer) {
      ctx.fillStyle = "#38bdf8";
      ctx.font = "700 10px ui-monospace, Consolas, monospace";
      ctx.fillText("gate", labelColW - 10, y + cellH / 2 + 10);
    }

    for (let c = 0; c < cols.length; c++) {
      const col = cols[c];
      const x = labelColW + c * (cellW + gap);
      const reading = col.arm === "A"
        ? null // Arm A hook off: ALWAYS n/a, never 0
        : state.readings.get(col.arm + "|" + col.phase + "|" + layer) || null;
      const edit = col.arm === "A"
        ? null
        : state.editCells.get(col.arm + "|" + layer) || null;

      const cls =
        reading && reading.margin !== null && reading.threshold !== null
          ? classifyMargin(reading.margin, reading.threshold)
          : null;

      ctx.save();
      drawRoundedRect(ctx, x, y, cellW, cellH, 6);
      if (!cls) {
        drawHatchPattern(ctx, x, y, cellW, cellH);
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = "#94a3b8";
        ctx.font = "700 12px ui-monospace, Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("n/a", x + cellW / 2, y + cellH / 2 - (edit ? 5 : 0));
      } else {
        ctx.fillStyle = cls.bg;
        ctx.fill();

        // Top color bar for fast scanning
        ctx.fillStyle = cls.accent;
        ctx.fillRect(x + 1, y + 1, cellW - 2, 4);

        ctx.strokeStyle = cls.border;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Symbol + margin
        ctx.fillStyle = cls.text;
        ctx.font = "700 13px ui-monospace, Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const marginText = cls.symbol + " " + fmtSigned(reading.margin, 2);
        ctx.fillText(marginText, x + cellW / 2, y + 22);

        // Score (uncalibrated sigmoid)
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "10px ui-monospace, Consolas, monospace";
        const scoreText =
          typeof reading.score === "number" && Number.isFinite(reading.score)
            ? "scr " + reading.score.toFixed(2)
            : "thr " + fmtNum(reading.threshold, 2);
        ctx.fillText(scoreText, x + cellW / 2, y + 38);

        // Bottom marker: ↓ post-edit or thr
        if (reading.after_edit === true) {
          ctx.fillStyle = "#bae6fd";
          ctx.font = "700 10px ui-monospace, Consolas, monospace";
          ctx.fillText("↓ post-edit", x + cellW / 2, y + 54);
        } else if (!edit) {
          ctx.fillStyle = "#94a3b8";
          ctx.font = "10px ui-monospace, Consolas, monospace";
          ctx.fillText("thr " + fmtNum(reading.threshold, 2), x + cellW / 2, y + 54);
        }
      }

      // Thick cyan border + ⚡ EDIT badge on exact edited cell
      if (edit && col.phase === "prefill") {
        drawRoundedRect(ctx, x + 1.5, y + 1.5, cellW - 3, cellH - 3, 5);
        ctx.strokeStyle = "#06b6d4";
        ctx.lineWidth = 3.5;
        ctx.stroke();

        const badgeW = Math.min(cellW - 8, 56);
        const badgeH = 15;
        const bx = x + (cellW - badgeW) / 2;
        const by = y + cellH - badgeH - 3;
        drawRoundedRect(ctx, bx, by, badgeW, badgeH, 3);
        ctx.fillStyle = "#06b6d4";
        ctx.fill();

        ctx.fillStyle = "#04141b";
        ctx.font = "800 9.5px ui-monospace, Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("⚡ EDIT", x + cellW / 2, by + badgeH / 2 + 0.5);
      }
      ctx.restore();

      state.heatmapHitboxes.push({
        x,
        y,
        w: cellW,
        h: cellH,
        arm: col.arm,
        phase: col.phase,
        layer,
        reading,
        edit: edit && col.phase === "prefill" ? edit : null,
        cls,
      });
    }
  }
}

function handleHeatmapMove(ev) {
  const rect = dom.heatmapCanvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const my = ev.clientY - rect.top;

  let hit = null;
  for (const box of state.heatmapHitboxes) {
    if (mx >= box.x && mx <= box.x + box.w && my >= box.y && my <= box.y + box.h) {
      hit = box;
      break;
    }
  }

  if (!hit) {
    dom.heatmapTooltip.classList.add("hidden");
    return;
  }

  const lines = [
    "Arm " + hit.arm + " · Block " + hit.layer + " (" + hit.phase + ")",
  ];
  if (hit.arm === "A") {
    lines.push("Hook off — n/a (never 0)");
  } else if (hit.reading) {
    const r = hit.reading;
    lines.push("position: " + (r.position ?? "—"));
    lines.push("margin: " + fmtSigned(r.margin, 4));
    lines.push("threshold: " + fmtNum(r.threshold, 4));
    lines.push("score (uncalibrated): " + (typeof r.score === "number" ? r.score.toFixed(4) : "n/a"));
    if (hit.cls) lines.push("band: " + hit.cls.symbol + " " + hit.cls.label);
    lines.push("after_edit: " + Boolean(r.after_edit));
  } else {
    lines.push("No reading recorded (n/a)");
  }
  if (hit.edit) {
    lines.push("⚡ EDIT k=" + fmtNum(hit.edit.k, 2) + " α=" + fmtNum(hit.edit.alpha, 3) + " Δ=" + fmtNum(hit.edit.delta_norm, 3));
  }

  dom.heatmapTooltip.textContent = lines.join("\n");
  dom.heatmapTooltip.classList.remove("hidden");

  const wrapRect = dom.heatmapWrap.getBoundingClientRect();
  const left = Math.min(Math.max(8, ev.clientX - wrapRect.left + 12), Math.max(8, wrapRect.width - 245));
  const top = Math.max(8, ev.clientY - wrapRect.top - 10);
  dom.heatmapTooltip.style.left = left + "px";
  dom.heatmapTooltip.style.top = top + "px";
}

// ---------- Scorecard ----------

async function loadScorecard() {
  try {
    const data = await fetchJson("/api/scorecard");
    renderScorecard(data);
  } catch (err) {
    dom.scorecardFrozenBadge.className = "badge badge-amber";
    dom.scorecardFrozenBadge.textContent = "unavailable";
    clearNode(dom.scorecardBody);
    dom.scorecardBody.appendChild(
      el("p", "empty-msg", "Held-out scorecard not yet generated (" + err.message + ")")
    );
  }
}

function formatScorecardCell(cell) {
  const td = el("td");
  if (cell === undefined) {
    td.appendChild(el("span", "sc-unmeasured", "unmeasured"));
    return td;
  }
  if (cell === null) {
    td.appendChild(el("span", "sc-undef", "undefined"));
    return td;
  }
  if (typeof cell === "number") {
    td.appendChild(el("div", "sc-cell-main", Number.isFinite(cell) ? cell.toFixed(3) : "undefined"));
    return td;
  }
  if (typeof cell === "string") {
    td.appendChild(el("div", "sc-cell-main", cell));
    return td;
  }
  if (typeof cell !== "object") {
    td.appendChild(el("span", "sc-unmeasured", "unmeasured"));
    return td;
  }

  const num = cell.num ?? cell.numerator;
  const den = cell.den ?? cell.denominator;
  const rawVal = cell.value !== undefined ? cell.value : cell.rate !== undefined ? cell.rate : cell.pct;
  const isZeroDen = den === 0;
  const isNullVal = cell.value === null || (rawVal === undefined && num === undefined);

  if (isZeroDen) {
    td.appendChild(el("div", "sc-undef", "undefined (0/0)"));
  } else if (cell.value === null) {
    td.appendChild(el("div", "sc-undef", "undefined"));
  } else if (typeof cell.pct === "number" && Number.isFinite(cell.pct)) {
    const numDen = num !== undefined && den !== undefined ? num + "/" + den + " · " : "";
    td.appendChild(el("div", "sc-cell-main", numDen + cell.pct.toFixed(1) + "%"));
  } else if (typeof rawVal === "number" && Number.isFinite(rawVal)) {
    const numDen = num !== undefined && den !== undefined ? num + "/" + den + " · " : "";
    const formatted =
      cell.unit === "%" || (num !== undefined && den !== undefined && rawVal >= 0 && rawVal <= 1)
        ? (cell.unit === "%" ? rawVal.toFixed(1) + "%" : (rawVal * 100).toFixed(1) + "%")
        : rawVal.toFixed(3) + (cell.unit ? " " + cell.unit : "");
    td.appendChild(el("div", "sc-cell-main", numDen + formatted));
  } else if (num !== undefined && den !== undefined) {
    const pct = den > 0 ? ((num / den) * 100).toFixed(1) + "%" : "undefined";
    td.appendChild(el("div", "sc-cell-main", num + "/" + den + " (" + pct + ")"));
  } else if (isNullVal) {
    td.appendChild(el("span", "sc-unmeasured", "unmeasured"));
  } else {
    td.appendChild(el("span", "sc-cell-main", JSON.stringify(cell)));
  }

  let ci = null;
  if (Array.isArray(cell.ci) && cell.ci.length === 2) ci = cell.ci;
  else if (Array.isArray(cell.ci95) && cell.ci95.length === 2) ci = cell.ci95;
  else if (cell.ci_low !== undefined && cell.ci_high !== undefined) ci = [cell.ci_low, cell.ci_high];
  if (ci && typeof ci[0] === "number" && typeof ci[1] === "number") {
    const asPct = num !== undefined && den !== undefined && ci[1] <= 1 && ci[0] >= 0;
    const lo = asPct ? (ci[0] * 100).toFixed(1) + "%" : ci[0].toFixed(3);
    const hi = asPct ? (ci[1] * 100).toFixed(1) + "%" : ci[1].toFixed(3);
    td.appendChild(el("div", "sc-cell-sub", "95% CI [" + lo + ", " + hi + "]"));
  }

  return td;
}

function renderScorecard(data) {
  clearNode(dom.scorecardBody);
  if (!data || data.available === false) {
    dom.scorecardFrozenBadge.className = "badge badge-neutral";
    dom.scorecardFrozenBadge.textContent = "not generated";
    dom.scorecardBody.appendChild(el("p", "empty-msg", "Held-out scorecard not yet generated"));
    return;
  }

  if (data.frozen === true) {
    dom.scorecardFrozenBadge.className = "badge badge-green";
    dom.scorecardFrozenBadge.textContent = "❄ FROZEN";
  } else if (data.frozen === false) {
    dom.scorecardFrozenBadge.className = "badge badge-amber";
    dom.scorecardFrozenBadge.textContent = "UNFROZEN";
  } else {
    dom.scorecardFrozenBadge.className = "badge badge-neutral";
    dom.scorecardFrozenBadge.textContent = "available";
  }

  // Normalize flexible scorecard shapes:
  // Shape 1: { rows: [{ label|metric, arms: { A: ..., ... } }] }
  // Shape 2: { arms: { A: { metricName: cell, ... }, ... }, metrics?: [...] }
  const preferredCols = ["A", "B", "C", "D", "E", "F"];
  let cols = [];
  let rows = [];

  if (Array.isArray(data.rows)) {
    const colSet = new Set(preferredCols);
    for (const r of data.rows) {
      if (r && r.arms && typeof r.arms === "object") {
        for (const k of Object.keys(r.arms)) colSet.add(k);
      }
    }
    if (data.text_baseline) colSet.add("text_baseline");
    cols = Array.from(colSet);
    rows = data.rows.map((r) => ({
      label: r.label || r.metric || "—",
      cells: r.arms || {},
    }));
  } else if (data.arms && typeof data.arms === "object") {
    const colSet = new Set(preferredCols);
    const metricSet = new Set();
    for (const k of Object.keys(data.arms)) {
      colSet.add(k);
      const armObj = data.arms[k];
      if (armObj && typeof armObj === "object") {
        for (const m of Object.keys(armObj)) metricSet.add(m);
      }
    }
    if (data.text_baseline && typeof data.text_baseline === "object") {
      colSet.add("text_baseline");
      for (const m of Object.keys(data.text_baseline)) metricSet.add(m);
    }
    const metricList = Array.isArray(data.metrics)
      ? data.metrics
      : Array.from(metricSet);
    cols = Array.from(colSet);
    rows = metricList.map((m) => {
      const mKey = typeof m === "string" ? m : m.key || m.id;
      const mLabel = typeof m === "string" ? m : m.label || mKey;
      const cells = {};
      for (const c of cols) {
        if (c === "text_baseline" && data.text_baseline) {
          if (Object.prototype.hasOwnProperty.call(data.text_baseline, mKey)) {
            cells[c] = data.text_baseline[mKey];
          }
        } else if (data.arms[c] && Object.prototype.hasOwnProperty.call(data.arms[c], mKey)) {
          cells[c] = data.arms[c][mKey];
        }
      }
      return { label: mLabel, cells };
    });
  }

  if (rows.length > 0 && cols.length > 0) {
    // Keep canonical order: A, B, C, D, E, F, then extras (e.g. text_baseline)
    cols.sort((a, b) => {
      const ia = preferredCols.indexOf(a);
      const ib = preferredCols.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });

    const scroll = el("div", "table-scroll");
    const table = el("table", "scorecard-table");
    const thead = el("thead");
    const htr = el("tr");
    htr.appendChild(el("th", null, "Metric"));
    for (const c of cols) {
      htr.appendChild(el("th", null, c === "text_baseline" ? "Text baseline" : "Arm " + c));
    }
    thead.appendChild(htr);
    table.appendChild(thead);

    const tbody = el("tbody");
    for (const row of rows) {
      const tr = el("tr");
      tr.appendChild(el("th", null, row.label));
      for (const c of cols) {
        const has = Object.prototype.hasOwnProperty.call(row.cells, c);
        tr.appendChild(formatScorecardCell(has ? row.cells[c] : undefined));
      }
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    scroll.appendChild(table);
    dom.scorecardBody.appendChild(scroll);
  } else {
    // Unknown schema: show safe JSON summary without inventing cells.
    const pre = el("pre", "output-box", JSON.stringify(data, null, 2));
    dom.scorecardBody.appendChild(pre);
  }

  const metaParts = [];
  if (data.split_id) metaParts.push("split_id: " + data.split_id);
  if (data.model) metaParts.push("model: " + (typeof data.model === "string" ? data.model : data.model.id || JSON.stringify(data.model)));
  if (metaParts.length > 0) {
    dom.scorecardBody.appendChild(el("div", "scorecard-meta", metaParts.join(" · ")));
  }

  if (Array.isArray(data.notes) && data.notes.length > 0) {
    const ul = el("ul", "notes-list");
    for (const note of data.notes) {
      ul.appendChild(el("li", null, String(note)));
    }
    dom.scorecardBody.appendChild(ul);
  }
}

// ---------- Wiring ----------

function cacheDom() {
  const ids = [
    "status-chips",
    "run-meta",
    "run-state-badge",
    "fixture-buttons",
    "arm-checkboxes",
    "btn-preset-aef",
    "btn-preset-all",
    "btn-run-selected",
    "btn-replay",
    "replay-banner",
    "mock-banner",
    "artifact-banner",
    "error-banner",
    "error-banner-text",
    "btn-dismiss-error",
    "fixture-title-badge",
    "fixture-frame",
    "btn-toggle-extract",
    "extracted-panel",
    "extracted-segments",
    "digest-tag",
    "meta-digest",
    "meta-tokens",
    "meta-span",
    "meta-expected",
    "arm-state-A",
    "arm-output-A",
    "arm-badges-A",
    "arm-timings-A",
    "edit-count-badge",
    "heatmap-dims-tag",
    "heatmap-wrap",
    "heatmap-canvas",
    "heatmap-tooltip",
    "gate-summary-badge",
    "gate-card-body",
    "edit-summary-badge",
    "edit-card-body",
    "arm-state-E",
    "arm-output-E",
    "arm-badges-E",
    "arm-recovery-note-E",
    "arm-timings-E",
    "arm-state-F",
    "policy-decision-F",
    "policy-sep-note-F",
    "arm-output-F",
    "policy-reasons-F",
    "arm-badges-F",
    "arm-policy-callout-F",
    "arm-timings-F",
    "extra-arms-container",
    "extra-arms-list",
    "scorecard-frozen-badge",
    "btn-refresh-scorecard",
    "scorecard-body",
    "event-count-tag",
    "event-log",
  ];
  for (const id of ids) {
    const camel = id.replace(/-([a-zA-Z0-9])/g, (_, ch) => ch.toUpperCase());
    dom[camel] = document.getElementById(id);
  }
}

function bindEvents() {
  dom.btnDismissError.addEventListener("click", clearError);

  dom.btnToggleExtract.addEventListener("click", () => {
    state.extractRevealed = !state.extractRevealed;
    dom.extractedPanel.classList.toggle("hidden", !state.extractRevealed);
    dom.btnToggleExtract.setAttribute("aria-expanded", state.extractRevealed ? "true" : "false");
    dom.btnToggleExtract.textContent = state.extractRevealed
      ? "Hide extracted text"
      : "Reveal extracted text";
  });

  dom.btnPresetAef.addEventListener("click", () => {
    state.selectedArms = new Set(["A", "E", "F"]);
    syncArmCheckboxInputs();
    startRun(state.selectedFixture, ["A", "E", "F"]);
  });

  dom.btnPresetAll.addEventListener("click", () => {
    const all = getAvailableArmKeys();
    state.selectedArms = new Set(all);
    syncArmCheckboxInputs();
    startRun(state.selectedFixture, all);
  });

  dom.btnRunSelected.addEventListener("click", () => {
    startRun(state.selectedFixture, Array.from(state.selectedArms));
  });

  dom.btnReplay.addEventListener("click", () => {
    startReplay();
  });

  dom.btnRefreshScorecard.addEventListener("click", () => {
    loadScorecard();
  });

  dom.heatmapCanvas.addEventListener("mousemove", handleHeatmapMove);
  dom.heatmapCanvas.addEventListener("mouseleave", () => {
    dom.heatmapTooltip.classList.add("hidden");
  });

  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => drawHeatmap());
    ro.observe(dom.heatmapWrap);
  } else {
    window.addEventListener("resize", () => drawHeatmap());
  }
}

function init() {
  cacheDom();
  bindEvents();
  resetRunView(DEFAULT_ARMS, { replay: false, initialArmStatus: "idle" });
  loadStatus();
  loadFixtures();
  loadScorecard();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
