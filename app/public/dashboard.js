import { apiFetch } from "./api.js";
const $ = selector => document.querySelector(selector);
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const metrics = { carbon: "Estimated emissions", tokens: "Tokens", cost: "Estimated cost" };
const agents = { "claude-code": "Claude Code", codex: "Codex CLI", pi: "pi", opencode: "OpenCode", "gemini-cli": "Gemini CLI", antigravity: "Antigravity CLI" };
const fmt = (key, n) => key === "tokens" ? compact.format(n)
  : key === "cost" ? "$" + n.toFixed(n && n < .01 ? 4 : 2)
  : n >= 1e6 ? rounded(n/1e6)+" t" : n >= 1000 ? rounded(n/1000)+" kg"
  : n > 0 && n < 1 ? rounded(n*1000)+" mg" : rounded(n)+" g";
const rounded = n => n.toLocaleString("en", {maximumSignificantDigits:3});
function drivingDistance(grams) {
  const km = grams / 393 * 1.609344;
  return km >= 1 ? rounded(km)+" km" : km > 0 && km < .001 ? "under 1 m" : rounded(km*1000)+" m";
}

const sum = (rows, key) => rows.reduce((total, row) => total + row[key], 0);
const dateLabel = date => date.toLocaleDateString(undefined, {month:"short", day:"numeric", year:"numeric"});
const day = date => new Date(date.getFullYear(),date.getMonth(),date.getDate());
const groups = (rows, key) => {
  const result = new Map();
  for (const row of rows) {
    const name = row[key] || "Unknown";
    if (!result.has(name)) result.set(name, []);
    result.get(name).push(row);
  }
  return [...result];
};

const localDate = d => [d.getFullYear(), String(d.getMonth()+1).padStart(2,"0"), String(d.getDate()).padStart(2,"0")].join("-");
const shift = (d, days) => new Date(d.getFullYear(), d.getMonth(), d.getDate()+days);
const calendarSpan = (start,end) => {
  const days = Math.round((end-start)/86400000)+1;
  return days===1 ? dateLabel(start) : dateLabel(start)+" – "+dateLabel(end)+" · "+days+" days";
};

export function datePicker(prefix, select, onChange) {
  const from = $("#"+prefix+"-from"), through = $("#"+prefix+"-through");
  const fields = $("#"+prefix+"-dates");
  function read() {
    if (select.value==="0") return {label:"All available dates"};
    const custom = select.value==="custom";
    const end = custom ? new Date(through.value+"T00:00") : day(new Date());
    const start = custom ? new Date(from.value+"T00:00") : shift(end,1-Number(select.value));
    if (!(start <= end)) return {error:"Choose a start date on or before the end date."};
    return {label:calendarSpan(start,end), range:{start:+start,endExclusive:+shift(end,1)}};
  }
  function sync() {
    fields.classList.toggle("hidden",select.value!=="custom");
    if (select.value!=="custom") {
      const today = day(new Date());
      from.value = localDate(shift(today,1-(Number(select.value)||30)));
      through.value = localDate(today);
    }
  }
  sync();
  select.onchange = () => { sync(); onChange(); };
  from.onchange = through.onchange = onChange;
  return {read, set(value,range) {
    select.value=value;
    sync();
    if (value==="custom") {
      from.value=localDate(new Date(range.start));
      through.value=localDate(shift(new Date(range.endExclusive),-1));
    }
  }};
}

export function dashboard({esc, openSession, loadModels, loadTraces, loadRefinements}) {
  let diagnostics = {}, sessions = [], page = "", metric = "carbon", sort = "started", direction = -1, limit = 100;
  let matches = null, timer, generation = 0;
  const period = $("#period"), agent = $("#filter-agent"), project = $("#project");
  const picker = datePicker("period",period,()=>{limit=100;render();});
  const search = $("#search-input");
  function navigate(next) {
    page = next;
    const tab = $('[data-tab="' + next + '"]');
    document.querySelectorAll("[data-tab]").forEach(el => {
      el.classList.toggle("active", el === tab);
      if (el === tab) el.setAttribute("aria-current","page");
      else el.removeAttribute("aria-current");
    });
    $("h1").textContent = tab.textContent;
    document.querySelectorAll(".panel").forEach(el => el.classList.remove("active"));
    const panel = $("#tab-" + next) || $("#dashboard");
    panel.classList.add("active");
    $("#period-dates").classList.toggle("hidden",period.value!=="custom" || (panel !== $("#dashboard") && next !== "sessions"));
    $("#filters").classList.toggle("hidden", panel !== $("#dashboard") && next !== "sessions");
    if (next === "chat") loadModels();
    if (next === "traces") { loadTraces(); loadRefinements(); }
    render();
    window.scrollTo(0,0);
  }

  async function reload() {
    const response = await apiFetch("/api/usage-days");
    if (!response.ok) throw Error("Could not load sessions");
    const data = await response.json();
    diagnostics=data.diagnostics;
    for(const [key,label] of Object.entries(data.labels)) {
      if (!agents[key]) agent.add(new Option(label,key));
      agents[key]=label;
    }
    sessions = data.sessions.map(row => ({
      ...row, started: row.started ? Date.parse(row.started) || 0 : 0,
      model: JSON.parse(row.models || "[]").join(" + ") || "Unknown"
    }));
    const selected = project.value;
    project.length = 1;
    for (const name of [...new Set(sessions.map(s => s.project).filter(Boolean))].sort())
      project.add(new Option(name,name));
    project.value = selected;
    if (project.selectedIndex < 0) project.selectedIndex = 0;
    if (!page) navigate(sessions.length ? "overview" : "import");
    else render();
  }

  function rank(rows, field, key, title, all = false) {
    const total = sum(rows,key);
    const data = groups(rows,field).map(([name,list]) => [name, sum(list,key),list.length])
      .sort((a,b) => b[1] - a[1]);
    return `<article class="card"><h3>${title}</h3>${data.slice(0,all ? data.length : 5).map(([name,value,count]) =>
      `<div class="rank"><span>${esc(field === "agent" ? agents[name] || name : name)} <small>· ${count} sessions</small></span>
      <b>${fmt(key,value)}</b><div><i style="width:${total ? 100*value/total : 0}%"></i></div></div>`).join("")}</article>`;
  }

  function chart(rows,key) {
    const dated = rows.filter(r => r.started);
    if (!dated.length) return '<p>No dated sessions in this selection.</p>';
    const start = day(new Date(dated.at(-1).started));
    let end = day(new Date(dated[0].started));
    const {range} = picker.read();
    if (range) {
      end = shift(new Date(range.endExclusive),-1);
      start.setTime(range.start);
    }
    const days = Math.round((end-start)/86400000)+1;
    const step = Math.ceil(days/45);
    const bins = Array.from({length:Math.ceil(days/step)}, (_,i) => {
      const date = new Date(start);
      date.setDate(date.getDate()+i*step);
      return {date,value:0, low:0, high:0};
    });
    for (const row of dated) {
      const bin = bins[Math.floor(Math.round((day(new Date(row.started))-start)/86400000)/step)];
      if (!bin) continue;
      bin.value += row[key]; bin.low += row.low; bin.high += row.high;
    }
    const max = Math.max(...bins.map(b => key === "carbon" ? b.high : b.value)) || 1;
    return `<div class="plot" role="region" aria-label="${esc(metrics[key])} over time"><small class="scale">${fmt(key,max)}</small>${bins.map(b => {
      const label = dateLabel(b.date) + " · " + fmt(key,b.value) + (key==="carbon" ? " ("+fmt(key,b.low)+" – "+fmt(key,b.high)+")" : "");
      return `<div tabindex="0" aria-label="${esc(label)}" data-label="${esc(label)}">
      <i style="height:${100*b.value/max}%"></i>${key === "carbon" ? `<em style="bottom:${100*b.low/max}%;height:${100*(b.high-b.low)/max}%"></em>` : ""}</div>`;
    }).join("")}</div><div class="axis"><span>${dateLabel(start)}</span><span>${step === 1 ? "Daily" : step+"-day totals"}${key==="carbon" ? " · shaded estimate range" : ""}</span><span>${dateLabel(end)}</span></div>
    ${rows.length !== dated.length ? '<small>Undated sessions excluded from chart</small>' : ''}`;
  }

  function table(rows, recent=false) {
    const headers = {title:"Session",agent:"Agent",started:"Date",tokens:"Tokens",cost:"Est. cost",carbon:"Est. CO₂e"};
    const sorted = recent ? rows.slice(0,5) : [...rows].sort((a,b) =>
      direction * (typeof a[sort] === "string" ? a[sort].localeCompare(b[sort]) : a[sort]-b[sort])).slice(0,limit);
    return `<div class="scroll"><table><thead><tr>${Object.entries(headers).map(([key,label]) =>
      `<th${!recent && key===sort ? ` aria-sort="${direction===1 ? "ascending" : "descending"}"` : ""}>${recent ? label : `<button data-sort="${key}">${label}${key===sort ? direction===1 ? " ↑" : " ↓" : ""}</button>`}</th>`).join("")}</tr></thead>
      <tbody>${sorted.map(r => `<tr data-session="${esc(r.id)}"><td><button>${esc(r.title || r.id)}</button><small>${esc(r.project)}</small></td>
      <td>${esc(agents[r.agent] || r.agent)}</td><td>${r.started ? dateLabel(new Date(r.started)) : "—"}</td>
      <td>${fmt("tokens",r.tokens)}</td><td>${fmt("cost",r.cost)}</td><td title="${fmt("carbon",r.low)} – ${fmt("carbon",r.high)}">${fmt("carbon",r.carbon)}</td></tr>`).join("")}</tbody></table></div>
      ${!recent && rows.length > limit ? '<button class="btn" id="more">Show more</button>' : ''}`;
  }

  function trend(filtered, since, mid, tokens) {
    const days = Number(period.value);
    if (!days) return "";
    const start = new Date(since);
    start.setDate(start.getDate()-days);
    const previous = filtered.filter(r => r.started >= +start && r.started < +since);
    const past = sum(previous,"carbon"), pastTokens = sum(previous,"tokens");
    if (!past) return "No previous emissions total available for comparison.";
    function change(ratio) {
      const percent = Math.round(100*Math.abs(ratio-1));
      return percent ? rounded(percent)+"% "+(ratio>1 ? "higher" : "lower") : "about the same";
    }
    const intensity = tokens && pastTokens ? " Emissions per million tokens were "+change((mid/tokens)/(past/pastTokens))+"." : "";
    return "Estimated emissions are "+change(mid/past)+" compared with the previous "+days+" days ("+fmt("carbon",past)+")."+intensity+" Includes today so far.";
  }

  function context(rows, mid, low, high, comparison, span) {
    const dated = rows.filter(r=>r.started);
    const active = new Set(dated.map(r=>+day(new Date(r.started)))).size;
    const coverage = span || (active ? calendarSpan(day(new Date(dated.at(-1).started)),day(new Date(dated[0].started))) : "Dates unavailable");
    const header = `<small>Your AI footprint</small>
      <div class="coverage"><svg aria-hidden="true" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M3 10h18M8 3v4m8-4v4"/></svg>
      ${coverage}</div>
      <div class="small muted">${groups(rows,"id").length} ${groups(rows,"id").length===1?"session":"sessions"} · ${active} active ${active===1?"day":"days"}${dated.length<rows.length?" · "+(rows.length-dated.length)+" undated":""}</div>`;
    if (!mid) return `<article class="card meaning">${header}No emissions estimated for these sessions.</article>`;
    const [name,total] = groups(rows,"project").map(([name,list])=>[name,sum(list,"carbon")])
      .sort((a,b)=>b[1]-a[1])[0];
    const tip = name !== "Unknown" && total < mid
      ? "<b>"+esc(name)+"</b> accounts for "+rounded(100*total/mid)+"% of this estimate. Start there."
      : "Start with your longest conversations.";
    return `<article class="card meaning">
      ${header}
      <h2>${fmt("carbon",mid)} CO₂e</h2>
      <div>Roughly the emissions from driving <strong>${drivingDistance(mid)}</strong> in an average US petrol vehicle.</div>
      <p>Estimated range of ${fmt("carbon",low)} to ${fmt("carbon",high)} CO₂e · about ${drivingDistance(low)} to ${drivingDistance(high)}</p>
      ${comparison ? `<p>${comparison}</p>` : ""}
      <details><summary>What does this mean?</summary>
        <p>CO₂e means carbon dioxide equivalent. It expresses the warming effect of different gases as the amount of CO₂ with the same effect.</p>
        <p>AI models use electricity to process tokens, the small pieces of text you send and receive. Model size, hardware and electricity sources can vary, so we show a range. Actual emissions can fall outside it.</p>
        <p>We divide the estimate by 393 grams per mile, using the <a href="https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator-calculations-and-references" target="_blank" rel="noopener noreferrer">US EPA petrol vehicle average</a>. The distance is a comparison of emissions only.</p>
      </details>
      <details><summary>How could I reduce it?</summary>
        <p>${tip} Open Sessions and sort by tokens. Look for repeated prompts or large files sent multiple times. Try sending only the relevant sections next time.</p>
        <button class="btn" data-go="sessions">Review sessions →</button>
      </details>
    </article>`;
  }

  function coverage(days) {
    if (!days.length) return "";
    const {last,matches}=diagnostics;
    const legacy=days.some(d=>d.legacy);
    const exportWarning=days.some(d=>["otel","cursor"].includes(d.agent)) && groups(days,"agent").length>1;
    const counts=groups(days,"agent").map(([name,list])=>{
      const missing=sum(list,"missing"), complete=sum(list,"complete");
      const totals=sum(list,"aggregate_tokens"), unresolved=sum(list,"unassigned");
      const dated=list.filter(r=>r.started);
      const dates=dated.length?calendarSpan(day(new Date(dated.at(-1).started)),day(new Date(dated[0].started))):"Dates unknown";
      return `<tr><td>${esc(agents[name]||name)}<small>${dates}</small></td><td>${complete.toLocaleString()}</td>
        <td>${missing.toLocaleString()}</td><td>${totals.toLocaleString()}</td><td>${unresolved.toLocaleString()}</td></tr>`;
    }).join("");
    return `<article class="card"><h3>Usage coverage</h3>
      <div class="scroll"><table><thead><tr><th>Source</th><th>Calls with cache data</th><th>Calls missing cache</th><th>Aggregate tokens</th><th>Unassigned tokens</th></tr></thead>
      <tbody>${counts}</tbody></table></div>
      <p class="small muted">Session totals and records without a usable model are excluded from estimates. Missing cache counts are treated as uncached.</p>
      ${last?`<p class="small muted">Last import · ${last.skipped} skipped records · ${last.duplicates} repeated records · ${last.errors} errors. Across all dates, ${matches.removed} matching requests counted once.</p>`:""}
      ${legacy?"<p>Reimport older sessions to see call counts and daily estimates.</p>":""}
      ${exportWarning?"<p>Exports without matching request IDs may overlap local logs. Check the source filter.</p>":""}</article>`;
  }

  function render() {
    if (["chat","import","traces"].includes(page)) return;
    const {range,error,label} = picker.read();
    if (error) {
      $(page==="sessions" ? "#sessions-list" : "#dashboard").textContent=error;
      return;
    }
    const filtered = sessions.filter(r => (!agent.value || agent.value===r.agent) && (!project.value || project.value===r.project));
    const selected = filtered.filter(r => !range || (!r.legacy && r.started && r.started >= range.start && r.started < range.endExclusive));
    const days = selected.filter(r=>r.legacy || r.complete+r.missing>0);
    const rows = groups(days,"id").map(([,parts])=>{
      const row={...parts[0]};
      for (const key of ["tokens","cost","carbon","low","high","energy"]) row[key]=sum(parts,key);
      return row;
    });
    const empty = sessions.length ? 'No sessions match these filters. <button class="btn" id="reset">Clear filters</button>' : '<button class="btn" data-go="import">Import sessions</button>';
    if (page === "sessions") {
      const found = matches ? rows.filter(r => matches.has(r.id)) : rows;
      $("#sessions-list").innerHTML = found.length ? `<h3>${found.length} sessions</h3>${table(found)}` : matches ? "No matching messages in this selection." : empty;
      return;
    }
    const view = $("#dashboard");
    if (!rows.length) {
      view.innerHTML = selected.length ? "<p>No call-level estimate available.</p>"+coverage(selected)
        : empty+(filtered.some(r=>r.legacy)?" Reimport older sessions to filter them by date.":"");
      return;
    }
    const footprint = page === "footprint", key = footprint ? "carbon" : metric;
    view.dataset.metric = key;
    const low = sum(rows,"low"), mid = sum(rows,"carbon"), high = sum(rows,"high"), energyWh = sum(rows,"energy");
    const estimateRange = fmt("carbon",low)+" – "+fmt("carbon",high);
    const tokens = sum(rows,"tokens");
    const racks = new Set(rows.filter(r => r.energy > 0).map(r => r.rack_profile));
    const rack = racks.size === 1 ? [...racks][0] : null;
    const archetype = {air_node:"dgx_h100_air", liquid_orv3:"gb200_nvl72_liquid", tpu_pod:"google_tpu_pod"}[rack];
    const powerMapCard = footprint
      ? `<article class="card dc-dash-card"><h3>Illustrative data centre power map (L0-L7)</h3><p class="small muted">Filtered sessions (${energyWh >= 1 ? energyWh.toFixed(2)+" Wh" : (energyWh*1000).toFixed(1)+" mWh"} · ${fmt("carbon",mid)} CO₂e). Component shares use the selected reference facility. ${archetype ? "The initial selection follows the estimated rack type." : "Mixed or unknown hardware. The air-cooled example is illustrative."} The external tour opens without your session totals.</p><div id="app-dc-power-map"></div></article>`
      : "";
    const stats = footprint ? `<article class="card footprint"><small>Estimate breakdown</small><div class="interval"><i style="left:${high>low ? 100*(mid-low)/(high-low) : 50}%"></i></div>
      <div class="axis"><span>Low · ${fmt(key,low)}</span><span>High · ${fmt(key,high)}</span></div>
      <p>${tokens ? fmt(key,mid*1e6/tokens)+" CO₂e per million tokens" : "No token counts"} · ${rows.filter(r=>r.size_kind==="estimated").length} sessions with estimated model sizes</p>
      <button class="btn" id="method">How estimates work</button></article>${powerMapCard}` :
      `<div class="stats-grid">${Object.entries(metrics).map(([k,label]) => `<button class="stat-card" data-metric="${k}" aria-pressed="${k===key}">
      <span>${label}</span><strong>${fmt(k,sum(rows,k))}</strong><small>${k==="carbon" ? estimateRange : k==="tokens" ? rows.length+" sessions" : fmt(k,sum(rows,k)/rows.length)+" per session"}</small></button>`).join("")}</div>`;
    const detail = page==="projects" || page==="models";
    const story = (page==="overview" && key==="carbon") || footprint
      ? context(days,mid,low,high,trend(filtered.filter(r=>!r.legacy),new Date(range?.start),mid,tokens),range && label) : "";
    view.innerHTML = story + stats + (page==="overview" || footprint ? coverage(selected) : "") + (detail ? rank(rows,page==="projects"?"project":"model",key, page==="models" ? "Models used together per session" : "Projects",true) :
      `<article class="card"><h3>${metrics[key]} over time</h3>${chart(days,key)}</article>
      <div class="split-2">${rank(rows,"project",key,"Top projects")}${rank(rows,"agent",key,"By agent")}</div>
      <article class="card"><div class="card-head"><h3>Recent sessions</h3><button class="btn" data-go="sessions">View all →</button></div>${table(rows,true)}</article>`);
    if (footprint && window.DCPowerViz && window.DC_POWER_DATA) {
      const host = $("#app-dc-power-map");
      if (host) {
        window.DCPowerViz.mountCompactSankey(host, {
          data: window.DC_POWER_DATA,
          archetypeId: archetype || "dgx_h100_air",
          unitMode: energyWh > 0 ? "call" : "watts",
          requestWh: energyWh > 0 ? energyWh : null,
          requestG: mid > 0 ? mid : null,
          callLabel: "Your sessions",
          deepLinkBase: "https://fiacrerougieux.github.io/gramly/datacenter.html",
          deepLinkExternal: true,
        });
      }
    }
  }

  document.addEventListener("click", e => {
    const target = e.target.closest("button,[data-session]");
    if (!target) return;
    const {tab,go,metric:key,sort:column} = target.dataset;
    if (tab || go) navigate(tab || go);
    if (key) { metric = key; render(); }
    if (column) { direction = sort===column ? -direction : -1; sort=column; render(); }
    if (target.id==="more") { limit+=100; render(); }
    if (target.id==="reset") { picker.set("0"); agent.value=project.value=""; render(); }
    const row = target.closest("[data-session]");
    if (row) openSession(row.dataset.session);
  });
  for (const el of [agent,project]) el.onchange = () => { limit=100; render(); };
  $("#refresh").onclick = () => reload().catch(err => $("#notice").textContent=err.message);
  search.oninput = () => {
    const q = search.value.trim(), request = ++generation;
    clearTimeout(timer);
    limit=100;
    if (!q) { matches=null; render(); return; }
    timer=setTimeout(async () => {
      const data = await apiFetch("/api/analytics/search?q="+encodeURIComponent(q)).then(r=>r.json());
      if (request!==generation) return;
      matches=new Set(data.ids);
      render();
    },180);
  };
  return {reload,navigate,showImport(value,range) {
    agent.value=project.value="";
    picker.set(value,range);
    navigate("overview");
  }};
}
