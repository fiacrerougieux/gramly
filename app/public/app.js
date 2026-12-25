import { apiFetch } from "./api.js";
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

const state = {
  chatId: crypto.randomUUID(),
  selectedTraceId: null,
  chatCo2Mid: 0,
  chatTokens: 0,
  lastScanCount: 0,
};

const fmtNum = (n) => Number(n || 0).toLocaleString();
const fmtUsd = (n) => `$${Number(n || 0).toFixed(4)}`;
const fmtBand = (lo, mid, hi) =>
  `≈ ${Number(mid || 0).toFixed(3)} g CO2e (${Number(lo || 0).toFixed(3)}–${Number(hi || 0).toFixed(3)})`;
const fmtGrams = (n) => {
  const v = Number(n || 0);
  if (v >= 1e6) return (v / 1e6).toLocaleString("en", { maximumSignificantDigits: 3 }) + " t";
  if (v >= 1000) return (v / 1000).toLocaleString("en", { maximumSignificantDigits: 3 }) + " kg";
  if (v > 0 && v < 1) return (v * 1000).toLocaleString("en", { maximumSignificantDigits: 3 }) + " mg";
  return v.toLocaleString("en", { maximumSignificantDigits: 3 }) + " g";
};
const fmtParam = (b) => (b >= 1000 ? (b % 1000 === 0 ? `${b / 1000}T` : `${(b / 1000).toFixed(1)}T`) : `${b}B`);
const fmtPair = (p) => (Array.isArray(p) && p.length === 2 ? `${fmtParam(p[0])}/${fmtParam(p[1])}` : "—");
const fmtDelta = (val, base) => {
  if (!base) return "—";
  const pct = Math.round(((val - base) / base) * 100);
  return pct === 0 ? "0%" : `${pct > 0 ? "+" : "−"}${Math.abs(pct)}%`;
};
const evidenceClass = (ev) => {
  const s = String(ev || "").toLowerCase();
  if (s === "moderate") return "ev-mod";
  if (s.includes("speculative") || s.includes("unclassified")) return "ev-spec";
  return "ev-weak";
};

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;").replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

import { dashboard, datePicker } from "./dashboard.js";
const ui = dashboard({esc, openSession, loadModels, loadTraces, loadRefinements});
document.addEventListener("click", event => {
  if (event.target.id === "method") openExplain({});
});

// ---- Explain modal ----
function openExplain(payload) {
  $("#explain-body").innerHTML = `<p>Gramly estimates the energy needed to process tokens using model size and hardware benchmarks. Session logs show your token counts. They lack whole-server throughput and wall power, so the experimental server profiles do not apply. Grid intensity and cooling vary by location.</p>
    <p>For unpinned regional or global pools, the midpoint weights candidate grids by open operating-capacity priors while low and high values keep the full min-max candidate envelope and serving uncertainty. The dashboard adds the corresponding estimates across sessions.</p>
    ${Object.entries(payload || {}).map(([k,v]) => `<p><strong>${esc(k.replaceAll("_"," "))}</strong><br>${esc(Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : v)}</p>`).join("")}`;
  $("#modal-explain").showModal();
}
$("#btn-close-explain").addEventListener("click", () => $("#modal-explain").close());

// ---- Health & initial load ----
async function loadHealth() {
  const res = await apiFetch("/api/health").then((r) => r.json());
  if (res.workspaceDefault && !$("#chat-workspace").value) {
    $("#chat-workspace").value = res.workspaceDefault;
  }
  const bits = [];
  if (res.emissions?.ok) bits.push("emissions ready");
  if (res.ollamaAvailable) bits.push("Ollama ready (no key)");
  else bits.push("local · no key needed");
  $("#status-pill").textContent = bits.join(" · ");
}

// ---- First-run Scan & Import ----
const importPeriod = $("#import-period");
const importPicker = datePicker("import",importPeriod,updateImportSummary);
function updateImportSummary() {
  const {label,error} = importPicker.read();
  $("#import-summary").textContent = error || label+" · Imports whole sessions with activity in this range. Totals use only calls on selected dates.";
  $("#btn-import").disabled = !!error || !state.lastScanCount;
}
$("#btn-scan").addEventListener("click", async () => {
  $("#btn-scan").disabled = true;
  $("#btn-scan").textContent = "Scanning...";
  try {
    const data = await apiFetch("/api/scan").then((r) => r.json());
    state.lastScanCount = data.totalFiles || 0;
    $("#limit-label").classList.toggle("hidden", !state.lastScanCount);
    $("#btn-import").classList.toggle("hidden", !state.lastScanCount);
    $("#btn-import").textContent = "Import selected sessions";
    updateImportSummary();
    $("#scan-results").innerHTML = (data.agents || [])
      .map(
        (a) => `
        <div class="scan-item">
          <label><input type="checkbox" value="${esc(a.agent)}" ${a.fileCount ? "checked" : "disabled"}> ${esc(a.label)}</label>
          <div class="small muted">${fmtNum(a.fileCount)} usage file(s)</div>
          <div class="small muted">Edited ${a.earliest ? new Date(a.earliest).toLocaleDateString() : "—"} → ${a.latest ? new Date(a.latest).toLocaleDateString() : "—"}</div>
        </div>`,
      )
      .join("");
  } catch { $("#notice").textContent="Scan failed. Try again."; } finally {
    $("#btn-scan").disabled = false;
    $("#btn-scan").textContent = "Scan transcripts";
  }
});

$("#btn-import").addEventListener("click", async () => {
  const {range,error} = importPicker.read();
  if (error) return updateImportSummary();
  const periodValue = importPeriod.value;
  const agents = $$("#scan-results :checked").map(el=>el.value);
  if (!agents.length) { $("#notice").textContent="Select a source to import."; return; }
  $("#btn-import").disabled = true;
  $("#btn-import").textContent = "Importing...";
  try {
    const res = await apiFetch("/api/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agents, range, maxFiles: $("#import-limit").checked ? 100 : undefined, saveText: $("#import-text").checked }),
    }).then((r) => r.json());
    if (!res.ok) throw Error("Import failed");
    $("#notice").textContent = `Imported ${res.imported} (${res.skippedUnchanged} unchanged, ${res.errors} failed). ${res.skipped} skipped records, ${res.duplicates} duplicates. ` + (res.errors ? "Check the estimator and retry import." : "");
    await Promise.all([ui.reload(), loadSavedText()]);
    ui.showImport(periodValue,range);
    $("#btn-import").textContent="Import selected sessions";
  } catch (err) {
    $("#btn-import").textContent = "Import failed";
    console.error(err);
  } finally {
    updateImportSummary();
  }
});

$("#load-export").onclick = async () => {
  const file = $("#usage-file").files[0], source = $("#export-type").value;
  if (!file || !file.size || file.size>32*1024*1024) {
    $("#notice").textContent="Choose a nonempty usage export of up to 32 MiB.";
    return;
  }
  $("#load-export").disabled=true;
  try {
    const response=await apiFetch("/api/import-export/"+source,{method:"POST",body:file});
    if (!response.ok) throw Error();
    const result=await response.json();
    $("#notice").textContent=`Imported ${result.imported} usage groups. ${result.skipped} skipped records, ${result.duplicates} duplicates, ${result.errors} failed.`;
    if (result.imported) {
      $("#usage-file").value="";
      await ui.reload();
      ui.showImport("0");
    }
  } catch {
    $("#notice").textContent="Could not import this file. Check the format and file size.";
  } finally { $("#load-export").disabled=false; }
};

// ---- Sessions & Search ----
async function openSession(id) {
  const data = await apiFetch(`/api/sessions/${encodeURIComponent(id)}`).then((r) => r.json());
  if (!data.session) return;
  const s = data.session;
  $("#session-detail-title").textContent = s.title || s.project;
  const explain = s.explain_json ? JSON.parse(s.explain_json) : {};
  const assumptions = Array.isArray(explain.size_assumptions) ? explain.size_assumptions : [];
  const hasSizeBand = s.size_kind === "estimated" && assumptions.length > 0;
  const sizeLow = typeof explain.size_co2e_g_low === "number" ? explain.size_co2e_g_low : s.co2e_g_mid;
  const sizeHigh = typeof explain.size_co2e_g_high === "number" ? explain.size_co2e_g_high : s.co2e_g_mid;
  const estShare = typeof explain.estimated_co2e_share === "number" ? Math.round(explain.estimated_co2e_share * 100) : 100;

  let sessionTier = "mid";
  const renderSessionMeta = () => {
    const shownMid = sessionTier === "low" ? sizeLow : sessionTier === "high" ? sizeHigh : s.co2e_g_mid;
    const tierPanel = hasSizeBand
      ? `<div class="session-assumption-box">
          <div class="row gap" style="justify-content:space-between">
            <strong>Assumed closed-model size · ${estShare}% of session CO₂e</strong>
            <span class="small muted">No maker publishes parameter counts</span>
          </div>
          <div class="tier-switch" role="group" aria-label="Session size tier sensitivity">
            ${[
              ["low", "Low tier", sizeLow, fmtDelta(sizeLow, s.co2e_g_mid)],
              ["mid", "Mid (default)", s.co2e_g_mid, "baseline"],
              ["high", "High tier", sizeHigh, fmtDelta(sizeHigh, s.co2e_g_mid)],
            ]
              .map(
                ([mode, label, val, delta]) =>
                  `<button type="button" class="tier-btn" data-session-tier="${mode}" aria-pressed="${sessionTier === mode}">
                    <span>${label}</span><strong>${fmtGrams(val)}</strong><small>${delta}</small>
                  </button>`,
              )
              .join("")}
          </div>
          <div class="assumption-rows">
            ${assumptions
              .map(
                (a) => `<div class="assumption-row">
                  <div class="row gap">
                    <strong>${esc(a.tier)}</strong>
                    <span class="badge ${evidenceClass(a.evidence)}">${esc(a.evidence)}</span>
                    <span class="small muted">${esc((a.models || []).join(", "))} · ${a.calls || 0} ${a.calls === 1 ? "call" : "calls"}</span>
                  </div>
                  <div class="small mono">
                    ${a.pairs ? `Low ${fmtPair(a.pairs.low)} · Mid ${fmtPair(a.pairs.mid)} · High ${fmtPair(a.pairs.high)}` : ""}
                    ${a.floor ? ` · floor ${fmtParam(a.floor)}` : ""}
                  </div>
                  <div class="small muted">
                    Row total: Low ${fmtGrams(a.co2e_g_low_tier)} (${fmtDelta(a.co2e_g_low_tier, a.co2e_g_mid_tier)}) · Mid ${fmtGrams(a.co2e_g_mid_tier)} · High ${fmtGrams(a.co2e_g_high_tier)} (${fmtDelta(a.co2e_g_high_tier, a.co2e_g_mid_tier)})
                  </div>
                  ${a.basis ? `<div class="small muted">${esc(a.basis)}</div>` : ""}
                </div>`,
              )
              .join("")}
          </div>
        </div>`
      : s.size_kind === "estimated"
        ? `<div class="session-assumption-box"><span class="badge est">Assumed size: ${esc((explain.size_tiers || []).join(", ") || "estimated")}</span> <span class="small muted">Re-import this session to see exact low/high tier totals.</span></div>`
        : "";

    $("#session-detail-meta").innerHTML = `
      <p>Full session · ${esc(s.project)} · ${esc(s.agent)} · ${fmtUsd(s.cost_usd)}</p>
      <p>${fmtNum(s.input_tokens)} in · ${fmtNum(s.output_tokens)} out · ${fmtNum(s.cache_read_tokens)} cache read · ${fmtNum(s.cache_write_tokens)} cache write</p>
      <p><strong>${fmtGrams(shownMid)} CO₂e</strong>${sessionTier !== "mid" ? ` <span class="small muted">(${esc(sessionTier)} tier · ${fmtDelta(shownMid, s.co2e_g_mid)} vs mid)</span>` : ""} · <span class="small muted">full quadrature range ${fmtBand(s.co2e_g_low, s.co2e_g_mid, s.co2e_g_high)}</span>
      <button class="btn secondary small" id="btn-explain-session">Explain</button></p>
      ${tierPanel}
    `;
    $("#btn-explain-session").addEventListener("click", () => openExplain(explain));
    for (const btn of $$("[data-session-tier]")) {
      btn.addEventListener("click", () => {
        sessionTier = btn.dataset.sessionTier;
        renderSessionMeta();
      });
    }
  };
  renderSessionMeta();

  $("#btn-delete-session").onclick = async () => {
    if (!confirm("Delete this session from Gramly? The original log stays on this computer, so importing it again brings the session back.")) return;
    try {
      const response = await apiFetch(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!response.ok) throw Error();
      $("#notice").textContent = "Session deleted.";
      await Promise.all([ui.reload(), loadSavedText()]);
    } catch { $("#notice").textContent = "Could not delete this session. Try again."; }
    $("#inspector").close();
  };
  $("#inspector").showModal();
  $("#inspector").scrollTop=0;
  $("#session-messages").innerHTML = (data.messages || [])
    .map(
      (m) => `
      <div class="msg ${esc(m.role)}">
        <div class="role">${esc(m.role)} ${m.model ? `· ${esc(m.model)}` : ""}</div>
        <div>${esc(m.text)}</div>
      </div>`,
    )
    .join("") || '<p class="small muted">No message text saved for this session.</p>';
}

async function loadSavedText() {
  const { sessions, traces } = await apiFetch("/api/saved-text").then((r) => r.json());
  $("#saved-text").classList.toggle("hidden", !sessions && !traces);
  $("#saved-text-count").textContent = `Text saved for ${fmtNum(sessions)} session(s) and ${fmtNum(traces)} trace(s).`;
}
$("#btn-delete-text").addEventListener("click", async () => {
  if (!confirm("Delete all saved message text, the titles taken from it, and the prompts and replies in traces? Your usage totals stay. Chat transcripts saved by pi are separate files and stay too.")) return;
  try {
    const response = await apiFetch("/api/saved-text", { method: "DELETE" });
    if (!response.ok) throw Error();
    const { sessions, traces } = await response.json();
    $("#notice").textContent = `Deleted the text of ${fmtNum(sessions)} session(s) and ${fmtNum(traces)} trace(s).`;
    await Promise.all([ui.reload(), loadSavedText()]);
  } catch { $("#notice").textContent = "Could not delete the text. Try again."; }
});

// ---- Chat & Models ----
async function loadModels() {
  const data = await apiFetch("/api/models").then((r) => r.json());
  const select = $("#chat-model");
  const prev = select.value;
  const groups = new Map();
  for (const m of data.models || []) {
    const arr = groups.get(m.provider) || [];
    arr.push(m);
    groups.set(m.provider, arr);
  }
  if (groups.size === 0) {
    select.innerHTML = `<option value="">No models yet — start Ollama or add a key in Settings</option>`;
    return;
  }
  select.innerHTML = [...groups.entries()]
    .map(
      ([prov, list]) =>
        `<optgroup label="${esc(prov)}">${list
          .map((m) => `<option value="${esc(m.provider)}::${esc(m.id)}">${esc(m.name)}</option>`)
          .join("")}</optgroup>`,
    )
    .join("");
  if (prev) select.value = prev;
}

function appendChatEl(el) {
  const stream = $("#chat-stream");
  stream.appendChild(el);
  stream.scrollTop = stream.scrollHeight;
}

function showApprovalBar(approval) {
  const bar = $("#approval-bar");
  bar.classList.remove("hidden");
  bar.innerHTML = `
    <div class="approval-body">
      <strong>Approval required (${esc(approval.toolName)})</strong>
      <pre tabindex="0" aria-label="What will run">${esc(approval.summary)}</pre>
    </div>
    <div class="row gap">
      <button class="btn primary small" id="btn-approve-allow">Allow</button>
      <button class="btn danger small" id="btn-approve-deny">Deny</button>
    </div>
  `;
  const sendDecision = async (allowed) => {
    bar.classList.add("hidden");
    await apiFetch("/api/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: approval.id, allowed }),
    });
  };
  $("#btn-approve-allow").addEventListener("click", () => sendDecision(true));
  $("#btn-approve-deny").addEventListener("click", () => sendDecision(false));
}

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#chat-input").value.trim();
  if (!text) return;
  $("#chat-input").value = "";

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.innerHTML = `<div class="role">user</div><div>${esc(text)}</div>`;
  appendChatEl(userDiv);

  const asstDiv = document.createElement("div");
  asstDiv.className = "msg assistant";
  asstDiv.innerHTML = `<div class="role">assistant</div><div class="body"></div>`;
  appendChatEl(asstDiv);
  const bodyEl = asstDiv.querySelector(".body");

  const [provider, modelId] = ($("#chat-model").value || "::").split("::");
  const res = await apiFetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chatId: state.chatId,
      text,
      workspaceDir: $("#chat-workspace").value,
      provider: provider || undefined,
      modelId: modelId || undefined,
    }),
  });

  if (!res.ok || !res.body) {
    const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    bodyEl.textContent = `Error: ${err.error || "request failed"}`;
    return;
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  const toolCards = new Map();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const chunks = buf.split("\n\n");
    buf = chunks.pop() || "";

    for (const chunk of chunks) {
      const dataLine = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (!dataLine) continue;
      let ev;
      try {
        ev = JSON.parse(dataLine.slice(5).trim());
      } catch {
        continue;
      }

      if (ev.type === "text_delta") {
        bodyEl.textContent += ev.delta;
        $("#chat-stream").scrollTop = $("#chat-stream").scrollHeight;
      } else if (ev.type === "tool_start") {
        const card = document.createElement("details");
        card.className = "tool-card";
        card.innerHTML = `<summary>tool: ${esc(ev.toolName)}</summary><pre>${esc(JSON.stringify(ev.args, null, 2))}</pre>`;
        appendChatEl(card);
        toolCards.set(ev.toolCallId, card);
      } else if (ev.type === "tool_end") {
        const card = toolCards.get(ev.toolCallId);
        if (card) {
          const pre = document.createElement("pre");
          pre.textContent = JSON.stringify(ev.result, null, 2).slice(0, 1200);
          card.appendChild(pre);
        }
      } else if (ev.type === "approval_required") {
        showApprovalBar(ev.approval);
      } else if (ev.type === "security_blocked") {
        const blk = document.createElement("div");
        blk.className = "tool-card";
        blk.innerHTML = `<span class="badge blk">BLOCKED (${esc(ev.toolName)})</span> ${esc(ev.reason)}`;
        appendChatEl(blk);
      } else if (ev.type === "emissions" && ev.estimate) {
        const est = ev.estimate;
        state.chatCo2Mid += Number(est.co2e_g_mid || 0);
        state.chatTokens += Number(ev.inputTokens || 0) + Number(ev.outputTokens || 0);
        $("#chat-co2-total").textContent = `${state.chatCo2Mid.toFixed(3)} g CO2e`;
        $("#chat-tok-total").textContent = `${fmtNum(state.chatTokens)} tokens`;

        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "co2-chip";
        const sizeNote = est.size_kind === "estimated"
          ? ` · ${est.size_tier || "est. size"}${est.size_evidence ? ` (${est.size_evidence})` : ""}`
          : "";
        chip.textContent = `${fmtBand(est.co2e_g_low, est.co2e_g_mid, est.co2e_g_high)}${sizeNote}`;
        chip.addEventListener("click", () => openExplain(est));
        asstDiv.appendChild(chip);
      } else if (ev.type === "refine_proposal" && ev.refinement) {
        bodyEl.textContent = `Proposed refinement #${ev.refinement.id}: ${ev.refinement.summary}\n${ev.refinement.rationale}\nOpen the Traces tab to approve or roll back.`;
      } else if (ev.type === "error") {
        bodyEl.textContent += `\n[Error] ${ev.error}`;
      }
    }
  }
});

// ---- Traces ----
async function loadTraces() {
  const data = await apiFetch("/api/traces").then((r) => r.json());
  $("#traces-list").innerHTML =
    (data.traces || [])
      .map(
        (t) => `
      <button type="button" class="list-item" data-trace-id="${esc(t.trace_id)}">
        <div class="title">${esc(t.root_name)} <span class="badge">${esc(t.service)}</span></div>
        <div class="meta">
          <span>${Number(t.duration_ms || 0).toFixed(0)} ms</span>
          <span>${fmtNum(t.input_tokens + t.output_tokens)} tok</span>
          <span>${fmtUsd(t.cost_usd)}</span>
          <span>${fmtBand(t.co2e_g_low, t.co2e_g_mid, t.co2e_g_high)}</span>
          ${t.has_error ? `<span class="badge err">error</span>` : ""}
          ${t.has_blocked ? `<span class="badge blk">blocked</span>` : ""}
        </div>
      </button>`,
      )
      .join("") || `<p class="muted small">No traces yet. Chat with pi or POST OTLP JSON to /v1/traces.</p>`;

  for (const el of $$("#traces-list .list-item")) {
    el.addEventListener("click", () => openTrace(el.dataset.traceId));
  }
}

async function openTrace(traceId) {
  state.selectedTraceId = traceId;
  $("#btn-refine-trace").classList.remove("hidden");
  const data = await apiFetch(`/api/traces/${encodeURIComponent(traceId)}`).then((r) => r.json());
  const spans = data.spans || [];
  if (!spans.length) return;

  const minStart = Math.min(...spans.map((s) => s.start_ns));
  const maxEnd = Math.max(...spans.map((s) => s.end_ns));
  const totalNs = Math.max(1, maxEnd - minStart);

  // Compute depth
  const byId = new Map(spans.map((s) => [s.span_id, s]));
  const depthOf = (s) => {
    let d = 0;
    let cur = s;
    while (cur.parent_id && byId.has(cur.parent_id) && d < 8) {
      d += 1;
      cur = byId.get(cur.parent_id);
    }
    return d;
  };

  $("#trace-tree").innerHTML = spans
    .map((s, idx) => {
      const left = ((s.start_ns - minStart) / totalNs) * 100;
      const width = Math.max(2, ((s.end_ns - s.start_ns) / totalNs) * 100);
      const durMs = ((s.end_ns - s.start_ns) / 1e6).toFixed(1);
      return `
        <button type="button" class="span-row" data-idx="${idx}" style="margin-left:${depthOf(s) * 14}px">
          <div>
            <span class="badge ${s.status === "blocked" ? "blk" : s.status === "error" ? "err" : ""}">${esc(s.kind)}</span>
            <strong>${esc(s.name)}</strong>
            ${s.model ? `<span class="muted small">(${esc(s.model)})</span>` : ""}
          </div>
          <div class="bar-track" aria-hidden="true"><div class="bar-fill ${esc(s.kind)}" style="left:${left}%;width:${width}%"></div></div>
          <div class="small muted">${durMs} ms</div>
        </button>`;
    })
    .join("");

  for (const row of $$("#trace-tree .span-row")) {
    row.addEventListener("click", () => {
      const s = spans[Number(row.dataset.idx)];
      $("#span-detail").classList.remove("hidden");
      $("#span-detail").innerHTML = `
        <h4>${esc(s.name)} (${esc(s.kind)})</h4>
        <div class="small muted">Tokens: ${fmtNum(s.input_tokens)} in / ${fmtNum(s.output_tokens)} out · Cost: ${fmtUsd(s.cost_usd)} · ${fmtBand(s.co2e_g_low, s.co2e_g_mid, s.co2e_g_high)}</div>
        <pre class="code-box">${esc(JSON.stringify({ input: s.input, output: s.output, notes: s.notes ? JSON.parse(s.notes) : null, attrs: s.attrs ? JSON.parse(s.attrs) : null }, null, 2))}</pre>
      `;
    });
  }
}

$("#btn-refresh-traces").addEventListener("click", loadTraces);

$("#btn-refine-trace").addEventListener("click", async () => {
  if (!state.selectedTraceId) return;
  await apiFetch("/api/refine", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      traceId: state.selectedTraceId,
      workspaceDir: $("#chat-workspace").value,
    }),
  });
  await loadRefinements();
});

async function loadRefinements() {
  const data = await apiFetch("/api/refinements").then((r) => r.json());
  $("#refinements-list").innerHTML =
    (data.refinements || [])
      .map(
        (r) => `
      <div class="list-item">
        <div class="title">#${r.id} · ${esc(r.summary)} <span class="badge">${esc(r.status)}</span></div>
        <div class="small muted">${esc(r.rationale)} · Target: <code>${esc(r.target)}</code></div>
        <pre class="code-box" style="margin-top:6px">${esc(r.after)}</pre>
        <div class="row gap" style="margin-top:8px">
          ${r.status === "proposed" ? `<button class="btn primary small" data-ref-act="apply" data-id="${r.id}">Approve &amp; Apply</button>` : ""}
          ${r.status === "proposed" ? `<button class="btn danger small" data-ref-act="reject" data-id="${r.id}">Reject</button>` : ""}
          ${r.status === "applied" ? `<button class="btn secondary small" data-ref-act="rollback" data-id="${r.id}">Rollback</button>` : ""}
        </div>
      </div>`,
      )
      .join("") || `<p class="muted small">No refinements yet. Select a trace and click "Suggest memory update".</p>`;

  for (const btn of $$("[data-ref-act]")) {
    btn.addEventListener("click", async () => {
      const { id, refAct } = btn.dataset;
      if (refAct !== "reject" && !confirm("Confirm " + refAct + " for refinement #" + id + "?")) return;
      const response = await apiFetch("/api/refinements/" + id + "/" + refAct, {
        method: "POST", headers: { "X-Gramly-Confirm": refAct + "-" + id },
      });
      if (!response.ok) alert((await response.json()).error);
      await loadRefinements();
    });
  }
}

// ---- Settings Modal ----
$("#btn-settings").addEventListener("click", async () => {
  $("#modal-settings").showModal();
  await refreshSettings();
});
$("#btn-close-settings").addEventListener("click", () => $("#modal-settings").close());

async function refreshSettings() {
  const [keys, sizes] = await Promise.all([
    apiFetch("/api/keys").then((r) => r.json()),
    apiFetch("/api/sizes").then((r) => r.json()).catch(() => ({ custom: {} })),
  ]);
  $("#providers-list").innerHTML = (keys.providers || [])
    .map(
      (p) =>
        `<span class="badge ${p.configured ? "pub" : ""}">${esc(p.provider)}: ${p.configured ? p.source : "not set"}</span>`,
    )
    .join("");
  const entries = Object.entries(sizes.custom || {});
  $("#sizes-list").textContent = entries.length
    ? `Active overrides: ${entries.map(([m, v]) => `${m} (${v.total_b}B/${v.active_b}B)`).join(", ")}`
    : "No custom size overrides set (using data/closed_model_sizes.json defaults).";
}

$("#btn-save-key").addEventListener("click", async () => {
  const provider = $("#key-provider").value;
  const apiKey = $("#key-value").value;
  const saved = await apiFetch("/api/keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, apiKey }),
  }).then((r) => r.json());
  if (!saved.ok) {
    $("#key-status").textContent = `Failed: ${saved.error}`;
    return;
  }
  $("#key-value").value = "";
  $("#key-status").textContent = `Saved key for ${provider} to ~/.pi/agent/auth.json`;
  await refreshSettings();
  await loadModels();
});

$("#btn-test-key").addEventListener("click", async () => {
  const provider = $("#key-provider").value;
  $("#key-status").textContent = `Testing ${provider}...`;
  const res = await apiFetch("/api/keys/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider }),
  }).then((r) => r.json());
  $("#key-status").textContent = res.ok ? `OK (${provider}): ${res.reply}` : `Failed: ${res.error}`;
});

$("#btn-save-size").addEventListener("click", async () => {
  const model = $("#size-model").value.trim();
  const total_b = Number($("#size-total").value);
  const active_b = Number($("#size-active").value);
  if (!model || !total_b || !active_b) return;
  await apiFetch("/api/sizes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, total_b, active_b }),
  });
  await refreshSettings();
});

// Boot
loadHealth().catch(()=>$("#status-pill").textContent="Offline");
ui.reload().catch(err=>$("#notice").textContent=err.message);
loadSavedText().catch(()=>{});
