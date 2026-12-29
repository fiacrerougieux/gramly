/* Gramly Data Centre Power Hierarchy D3 Visualization Engine.
 * Renders:
 *   1. mountCompactSankey(el, opts)  - Embedded 4-stage interactive D3 Sankey for docs/index.html
 *   2. mountFullTour(rootEl, opts)   - Power map for docs/lab/datacenter.html
 * Depends on vendored docs/vendor/d3.v7.min.js, docs/vendor/d3-sankey.min.js, and docs/dc-power-data.js.
 */
(function (global) {
  "use strict";

  const REDUCED_MOTION =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function cssVar(name, fallback) {
    if (typeof window === "undefined" || !document.documentElement) return fallback;
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function themePalette() {
    const dark =
      (document.documentElement.getAttribute("data-theme") === "dark") ||
      (document.documentElement.getAttribute("data-theme") !== "light" &&
        window.matchMedia &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);
    return {
      dark,
      bg: cssVar("--bg", dark ? "#121417" : "#ffffff"),
      faint: cssVar("--faint", dark ? "#1a1d21" : "#f3f4f5"),
      ink: cssVar("--ink", dark ? "#eceae6" : "#111316"),
      ink2: cssVar("--ink2", dark ? "#c3c1bc" : "#3b3f45"),
      mute: cssVar("--mute", dark ? "#9a9893" : "#5d636b"),
      rule: cssVar("--rule", dark ? "#2c2f34" : "#dfe1e4"),
      loss: dark ? "#ff6a4a" : "#d9381e",
      lossSoft: dark ? "rgba(255,106,74,0.28)" : "rgba(217,56,30,0.20)",
      overhead: dark ? "#c9a46a" : "#9a6b2f",
      overheadSoft: dark ? "rgba(201,164,106,0.28)" : "rgba(154,107,47,0.20)",
      flow: dark ? "#7c8794" : "#525b66",
      flowSoft: dark ? "rgba(124,135,148,0.28)" : "rgba(82,91,102,0.18)",
      memory: dark ? "#4fb3bd" : "#0d7680",
      memorySoft: dark ? "rgba(79,179,189,0.34)" : "rgba(13,118,128,0.24)",
      compute: dark ? "#38d9a9" : "#0b7a5c",
      computeSoft: dark ? "rgba(56,217,169,0.38)" : "rgba(11,122,92,0.26)",
      idle: dark ? "#8c939e" : "#78808a",
    };
  }

  function kindColor(kind, pal) {
    if (kind === "loss") return pal.loss;
    if (kind === "overhead") return pal.overhead;
    if (kind === "memory") return pal.memory;
    if (kind === "compute") return pal.compute;
    if (kind === "idle") return pal.idle;
    return pal.flow;
  }

  function kindLinkColor(kind, pal) {
    if (kind === "loss") return pal.lossSoft;
    if (kind === "overhead") return pal.overheadSoft;
    if (kind === "memory") return pal.memorySoft;
    if (kind === "compute") return pal.computeSoft;
    return pal.flowSoft;
  }

  function formatVal(share, unitMode, opts) {
    const pct = share * 100;
    if (unitMode === "pct") return pct.toFixed(1) + "%";
    if (unitMode === "call" && opts && Number.isFinite(opts.requestWh) && opts.requestWh > 0) {
      const wh = share * opts.requestWh;
      const g = Number.isFinite(opts.requestG) ? share * opts.requestG : null;
      const eStr = wh >= 1 ? wh.toFixed(2) + " Wh" : (wh * 1000).toFixed(1) + " mWh";
      if (g !== null) {
        const gStr = g >= 1 ? g.toFixed(2) + " g" : (g * 1000).toFixed(1) + " mg";
        return eStr + " / " + gStr;
      }
      return eStr;
    }
    const w = share * 1000;
    return (w >= 100 ? Math.round(w) : w.toFixed(1)) + " W";
  }

  function formatShortVal(share, unitMode, opts) {
    if (unitMode === "pct") return (share * 100).toFixed(1) + "%";
    if (unitMode === "call" && opts && Number.isFinite(opts.requestWh) && opts.requestWh > 0) {
      const wh = share * opts.requestWh;
      return wh >= 1 ? wh.toFixed(2) + " Wh" : (wh * 1000).toFixed(0) + " mWh";
    }
    return Math.round(share * 1000) + " W";
  }

  function indexNodes(node, map) {
    map[node.id] = node;
    if (node.children) {
      for (const c of node.children) indexNodes(c, map);
    }
    return map;
  }

  function getArchetype(data, id) {
    return data.archetypes.find((a) => a.id === id) || data.archetypes[0];
  }

  function buildSankeyGraph(arch, opts) {
    const compact = Boolean(opts && opts.compact);
    const includeIdle = !compact && Boolean(opts && opts.includeIdle);
    const scale = includeIdle ? 0.90 : 1.0;
    const byId = indexNodes(arch.tree, {});
    const v = (id) => (byId[id] ? byId[id].share_of_facility_active * scale : 0);

    const nodes = [];
    const links = [];
    const idx = {};
    function addNode(id, label, kind, meta) {
      if (idx[id] === undefined) {
        idx[id] = nodes.length;
        nodes.push(Object.assign({ id, label, kind }, meta || {}));
      }
      return idx[id];
    }
    function addLink(s, t, val, kind) {
      if (val <= 0) return;
      links.push({ source: idx[s], target: idx[t], value: val, kind });
    }

    const nMeta = (id) => {
      const n = byId[id];
      return n
        ? { tier: n.tier, voltage: n.voltage, cooling: n.cooling, scale: n.scale, gramly: n.gramly_layer }
        : {};
    };

    if (compact) {
      // 4-stage crisp Sankey for main page
      addNode("utility", "Utility Meter", "flow", nMeta("utility_meter"));
      addNode("facility", "Facility Cooling & Electrical", "loss", nMeta("facility_overhead"));
      addNode("it", "IT Wall Input (Point D)", "flow", nMeta("it_equipment"));
      addNode("rack_host", "Fabric, PSU, Fans & Host", "overhead", {
        tier: "L3-L5",
        voltage: "415/240 V -> 48/12 V",
        cooling: arch.cooling,
        gramly: "Cluster fabric + node host overhead",
      });
      addNode("gpu", "Accelerator Modules (NVML)", "flow", nMeta("accelerator_modules"));
      addNode("vrm", "On-Board VRM Loss", "loss", nMeta("gpu_vrm_pdn"));
      addNode("tensor", "Tensor Cores (Compute)", "compute", nMeta("tensor_compute"));
      addNode("hbm", "HBM Memory", "memory", nMeta("hbm_memory"));
      addNode("sram_io", "SRAM, SerDes & Leakage", "overhead", {
        tier: "L7",
        voltage: "0.8 V die rail",
        cooling: "On-die",
        gramly: "On-die SRAM + NVLink/ICI I/O",
      });

      const rackHostVal =
        v("cluster_fabric") +
        v("rack_psu_conversion") +
        v("chassis_fans") +
        v("nvswitch_fabric") +
        v("host_subsystems");

      addLink("utility", "facility", v("facility_overhead"), "loss");
      addLink("utility", "it", v("it_equipment"), "flow");
      addLink("it", "rack_host", rackHostVal, "overhead");
      addLink("it", "gpu", v("accelerator_modules"), "flow");
      addLink("gpu", "vrm", v("gpu_vrm_pdn"), "loss");
      addLink("gpu", "tensor", v("tensor_compute"), "compute");
      addLink("gpu", "hbm", v("hbm_memory"), "memory");
      addLink("gpu", "sram_io", v("on_die_sram") + v("serdes_leakage"), "overhead");
    } else {
      // Full 5-stage Sankey for datacenter.html Beat 1
      addNode("utility", "Utility Meter (Point A)", "flow", nMeta("utility_meter"));
      if (includeIdle) {
        addNode("fleet_idle", "Provisioned Fleet Idle (10%)", "idle", {
          tier: "L3",
          voltage: "Warm standby capacity",
          cooling: arch.cooling,
          gramly: "IDLE_OVERHEAD_MID = 1.11x (Google Aug 2025)",
        });
      }
      addNode("cooling", "Facility Cooling Plant", "loss", nMeta("cooling_plant"));
      addNode("elec", "Facility Electrical & Misc", "loss", nMeta("electrical_losses"));
      addNode("it", "IT Input (Point D / PUE_3)", "flow", nMeta("it_equipment"));

      addNode("fabric", "Cluster Fabric & Storage", "overhead", nMeta("cluster_fabric"));
      addNode("psu_fans", "Rack PSU / Shelves & Fans", "loss", nMeta("rack_psu_conversion"));
      addNode("host_sw", "Host CPUs, DRAM & NVSwitch", "overhead", nMeta("host_subsystems"));
      addNode("gpu", "Accelerator Modules (NVML)", "flow", nMeta("accelerator_modules"));

      addNode("vrm", "On-Board VRM & PDN Loss", "loss", nMeta("gpu_vrm_pdn"));
      addNode("silicon", "Active Silicon Package", "compute", nMeta("active_silicon"));

      addNode("tensor", "Tensor Cores / MXUs", "compute", nMeta("tensor_compute"));
      addNode("hbm", "HBM Stacks & PHYs", "memory", nMeta("hbm_memory"));
      addNode("sram", "On-Die SRAM", "memory", nMeta("on_die_sram"));
      addNode("serdes", "SerDes & Static Leakage", "overhead", nMeta("serdes_leakage"));

      if (includeIdle) {
        addLink("utility", "fleet_idle", 0.10, "idle");
      }
      addLink("utility", "cooling", v("cooling_plant"), "loss");
      addLink("utility", "elec", v("electrical_losses") + v("building_misc"), "loss");
      addLink("utility", "it", v("it_equipment"), "flow");

      addLink("it", "fabric", v("cluster_fabric"), "overhead");
      addLink("it", "psu_fans", v("rack_psu_conversion") + v("chassis_fans"), "loss");
      addLink("it", "host_sw", v("host_subsystems") + v("nvswitch_fabric"), "overhead");
      addLink("it", "gpu", v("accelerator_modules"), "flow");

      addLink("gpu", "vrm", v("gpu_vrm_pdn"), "loss");
      addLink("gpu", "silicon", v("active_silicon"), "compute");

      addLink("silicon", "tensor", v("tensor_compute"), "compute");
      addLink("silicon", "hbm", v("hbm_memory"), "memory");
      addLink("silicon", "sram", v("on_die_sram"), "memory");
      addLink("silicon", "serdes", v("serdes_leakage"), "overhead");
    }

    return { nodes, links };
  }

  function makeTooltip(container) {
    let tip = container.querySelector(".dcp-tip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "dcp-tip";
      tip.setAttribute("role", "status");
      tip.setAttribute("aria-live", "polite");
      tip.hidden = true;
      container.appendChild(tip);
    }
    return {
      show(html, evt) {
        tip.innerHTML = html;
        tip.hidden = false;
        const rect = container.getBoundingClientRect();
        const x = evt.clientX - rect.left;
        const y = evt.clientY - rect.top;
        const tw = tip.offsetWidth || 220;
        const th = tip.offsetHeight || 72;
        const left = Math.max(8, Math.min(rect.width - tw - 8, x + 14));
        const top = Math.max(8, y - th - 12 < 8 ? y + 14 : y - th - 12);
        tip.style.left = left + "px";
        tip.style.top = top + "px";
      },
      hide() {
        tip.hidden = true;
      },
    };
  }

  function createSankeyCanvasRenderer(stageEl, opts) {
    const d3 = global.d3;
    const compact = Boolean(opts && opts.compact);
    const height = (opts && opts.height) || (compact ? 310 : 410);
    stageEl.innerHTML = "";
    stageEl.style.position = "relative";
    stageEl.style.minHeight = height + "px";

    const canvas = document.createElement("canvas");
    canvas.className = "dcp-canvas";
    canvas.setAttribute("aria-hidden", "true");
    stageEl.appendChild(canvas);

    const svgEl = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svgEl.classList.add("dcp-svg");
    svgEl.setAttribute("role", "img");
    svgEl.setAttribute("aria-label", "Data centre power flow Sankey diagram");
    stageEl.appendChild(svgEl);

    const tip = makeTooltip(stageEl);

    let rafId = null;
    let playing = !REDUCED_MOTION;
    let particles = [];
    let currentWidth = 0;
    let currentHeight = height;

    function stopAnim() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function drawFrame() {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, currentWidth, currentHeight);
      if (!particles.length) return;
      for (let i = 0; i < particles.length; i++) {
        const flow = particles[i];
        ctx.fillStyle = flow.color;
        for (let j = 0; j < flow.dots.length; j++) {
          const p = flow.dots[j];
          if (playing) {
            p.t += p.speed;
            if (p.t > 1) p.t -= 1;
          }
          const pt = flow.path.getPointAtLength(p.t * flow.len);
          const yOff = (p.lane - 0.5) * Math.max(2, flow.width * 0.72);
          ctx.globalAlpha = flow.dim ? 0.14 : 0.72;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y + yOff, p.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      if (playing) {
        rafId = requestAnimationFrame(drawFrame);
      } else {
        rafId = null;
      }
    }

    function render(state) {
      stopAnim();
      const pal = themePalette();
      const rect = stageEl.getBoundingClientRect();
      const width = Math.max(320, Math.floor(rect.width || 880));
      currentWidth = width;
      currentHeight = height;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const padL = width < 560 ? 8 : 14;
      const padR = width < 560 ? 120 : compact ? 186 : 196;
      const padT = compact ? 22 : 26;
      const padB = 18;

      const svg = d3.select(svgEl);
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`).attr("width", width).attr("height", height);

      const arch = getArchetype(state.data, state.archetypeId);
      const raw = buildSankeyGraph(arch, {
        compact,
        includeIdle: Boolean(state.includeIdle),
      });

      const sankeyGen = d3
        .sankey()
        .nodeAlign(d3.sankeyLeft)
        .nodeWidth(compact ? 11 : 13)
        .nodePadding(compact ? 14 : 13)
        .nodeSort(null)
        .extent([
          [padL, padT],
          [width - padR, height - padB],
        ]);

      const graph = sankeyGen({
        nodes: raw.nodes.map((d) => Object.assign({}, d)),
        links: raw.links.map((d) => Object.assign({}, d)),
      });

      const linkPath = d3.sankeyLinkHorizontal();
      const nvmlNode = graph.nodes.find((n) => n.id === "gpu");
      const showNvmlCut = Boolean(state.showNvmlCut && nvmlNode);
      const cutX = nvmlNode ? nvmlNode.x0 - 8 : 0;

      // Upstream dimming helper when NVML blind spot overlay is active
      const gpuIds = new Set(["gpu", "vrm", "silicon", "tensor", "hbm", "sram", "serdes", "sram_io"]);
      const isUpstreamNode = (n) => showNvmlCut && !gpuIds.has(n.id);
      const isUpstreamLink = (l) => showNvmlCut && !gpuIds.has(l.source.id);

      const linkSel = svg
        .append("g")
        .attr("class", "dcp-links")
        .selectAll("path")
        .data(graph.links)
        .join("path")
        .attr("d", linkPath)
        .attr("fill", "none")
        .attr("stroke", (d) => kindLinkColor(d.kind, pal))
        .attr("stroke-width", (d) => Math.max(1.5, d.width))
        .attr("opacity", (d) => (isUpstreamLink(d) ? 0.25 : 0.92))
        .style("cursor", "pointer");

      const nodeG = svg
        .append("g")
        .attr("class", "dcp-nodes")
        .selectAll("g")
        .data(graph.nodes)
        .join("g")
        .attr("tabindex", 0)
        .style("cursor", "pointer");

      nodeG
        .append("rect")
        .attr("x", (d) => d.x0)
        .attr("y", (d) => d.y0)
        .attr("width", (d) => Math.max(2, d.x1 - d.x0))
        .attr("height", (d) => Math.max(2, d.y1 - d.y0))
        .attr("fill", (d) => kindColor(d.kind, pal))
        .attr("opacity", (d) => (isUpstreamNode(d) ? 0.28 : 0.95));

      const labelG = svg
        .append("g")
        .attr("class", "dcp-labels")
        .attr("pointer-events", "none")
        .selectAll("g")
        .data(graph.nodes)
        .join("g");

      labelG
        .append("text")
        .attr("x", (d) => d.x1 + 7)
        .attr("y", (d) => (d.y0 + d.y1) / 2)
        .attr("dy", "-0.12em")
        .attr("text-anchor", "start")
        .attr("fill", pal.ink)
        .attr("opacity", (d) => (isUpstreamNode(d) ? 0.42 : 1))
        .attr("font-size", width < 560 ? "11px" : "12px")
        .attr("font-weight", (d) => (d.id === "tensor" || d.id === "gpu" || d.id === "utility" ? "600" : "500"))
        .attr("paint-order", "stroke")
        .attr("stroke", pal.bg)
        .attr("stroke-width", "3.5px")
        .attr("stroke-linejoin", "round")
        .text((d) => {
          if (width < 560 && d.label.length > 18) return d.label.slice(0, 17) + "...";
          return d.label;
        });

      labelG
        .append("text")
        .attr("x", (d) => d.x1 + 7)
        .attr("y", (d) => (d.y0 + d.y1) / 2)
        .attr("dy", "1.05em")
        .attr("text-anchor", "start")
        .attr("fill", (d) => (d.kind === "loss" ? pal.loss : d.kind === "compute" ? pal.compute : pal.mute))
        .attr("opacity", (d) => (isUpstreamNode(d) ? 0.42 : 1))
        .attr("font-size", width < 560 ? "10.5px" : "11.5px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .attr("paint-order", "stroke")
        .attr("stroke", pal.bg)
        .attr("stroke-width", "3px")
        .text((d) => formatShortVal(d.value, state.unitMode, state));

      // Optional NVML blind spot cutline
      if (showNvmlCut) {
        const gCut = svg.append("g").attr("class", "dcp-cutline");
        gCut
          .append("rect")
          .attr("x", 0)
          .attr("y", 0)
          .attr("width", Math.max(0, cutX))
          .attr("height", height)
          .attr("fill", pal.loss)
          .attr("opacity", 0.04)
          .attr("pointer-events", "none");

        gCut
          .append("line")
          .attr("x1", cutX)
          .attr("x2", cutX)
          .attr("y1", 6)
          .attr("y2", height - 6)
          .attr("stroke", pal.loss)
          .attr("stroke-width", 2)
          .attr("stroke-dasharray", "5 4");

        const seen = nvmlNode.value * 100;
        const missed = 100 - seen;
        const mult = 100 / Math.max(1, seen);
        gCut
          .append("text")
          .attr("x", cutX - 8)
          .attr("y", 14)
          .attr("text-anchor", "end")
          .attr("fill", pal.loss)
          .attr("font-size", "11.5px")
          .attr("font-weight", "600")
          .text(`Blind spot: ${missed.toFixed(1)}% missed (${mult.toFixed(2)}x)`);

        gCut
          .append("text")
          .attr("x", cutX + 8)
          .attr("y", 14)
          .attr("text-anchor", "start")
          .attr("fill", pal.ink)
          .attr("font-size", "11.5px")
          .attr("font-weight", "600")
          .text(`nvidia-smi sees ${seen.toFixed(1)}%`);
      }

      // Hover interaction on nodes & links
      function highlightNode(d) {
        const connected = new Set([d.index]);
        graph.links.forEach((l) => {
          if (l.source.index === d.index || l.target.index === d.index) {
            connected.add(l.source.index);
            connected.add(l.target.index);
          }
        });
        linkSel.attr("opacity", (l) =>
          l.source.index === d.index || l.target.index === d.index ? 0.98 : 0.14
        );
        nodeG.attr("opacity", (n) => (connected.has(n.index) ? 1 : 0.3));
      }

      function clearHighlight() {
        linkSel.attr("opacity", (l) => (isUpstreamLink(l) ? 0.25 : 0.92));
        nodeG.attr("opacity", 1);
      }

      nodeG
        .on("mouseenter", function (evt, d) {
          highlightNode(d);
          const rows = [
            `<b>${d.label}</b>`,
            `<div class="dcp-tip-val">${formatVal(d.value, state.unitMode, state)} (${(d.value * 100).toFixed(1)}%)</div>`,
          ];
          if (d.tier || d.voltage) {
            rows.push(`<div class="dcp-tip-meta">${[d.tier, d.voltage].filter(Boolean).join(" · ")}</div>`);
          }
          if (d.gramly) {
            rows.push(`<div class="dcp-tip-meta">${d.gramly}</div>`);
          }
          tip.show(rows.join(""), evt);
          if (opts && opts.onSelectNode) opts.onSelectNode(d);
        })
        .on("mousemove", function (evt, d) {
          if (!stageEl.querySelector(".dcp-tip").hidden) {
            const rows = [
              `<b>${d.label}</b>`,
              `<div class="dcp-tip-val">${formatVal(d.value, state.unitMode, state)} (${(d.value * 100).toFixed(1)}%)</div>`,
            ];
            if (d.tier || d.voltage) {
              rows.push(`<div class="dcp-tip-meta">${[d.tier, d.voltage].filter(Boolean).join(" · ")}</div>`);
            }
            if (d.gramly) rows.push(`<div class="dcp-tip-meta">${d.gramly}</div>`);
            tip.show(rows.join(""), evt);
          }
        })
        .on("mouseleave", function () {
          clearHighlight();
          tip.hide();
        })
        .on("click", function (_evt, d) {
          if (opts && opts.onSelectNode) opts.onSelectNode(d);
        });

      linkSel
        .on("mouseenter", function (evt, l) {
          linkSel.attr("opacity", (x) => (x === l ? 0.98 : 0.16));
          tip.show(
            `<b>${l.source.label} -> ${l.target.label}</b>` +
              `<div class="dcp-tip-val">${formatVal(l.value, state.unitMode, state)} (${(l.value * 100).toFixed(1)}%)</div>`,
            evt
          );
        })
        .on("mouseleave", function () {
          clearHighlight();
          tip.hide();
        });

      // Build Canvas particle paths synced to exact D3 Sankey geometry
      particles = graph.links.map((l) => {
        const temp = document.createElementNS("http://www.w3.org/2000/svg", "path");
        temp.setAttribute("d", linkPath(l));
        const len = Math.max(1, temp.getTotalLength());
        const count = Math.max(2, Math.min(28, Math.round(l.value * (compact ? 26 : 36))));
        const dots = [];
        for (let i = 0; i < count; i++) {
          dots.push({
            t: (i + Math.random() * 0.6) / count,
            lane: 0.15 + Math.random() * 0.7,
            speed: 0.0018 + Math.random() * 0.0012,
            r: l.width > 18 ? 2.1 : 1.6,
          });
        }
        return {
          path: temp,
          len,
          width: l.width,
          color: kindColor(l.kind, pal),
          dim: isUpstreamLink(l),
          dots,
        };
      });

      drawFrame();
    }

    return {
      render,
      setPlaying(next) {
        playing = Boolean(next);
        if (playing && rafId === null) {
          rafId = requestAnimationFrame(drawFrame);
        } else if (!playing) {
          stopAnim();
          drawFrame();
        }
      },
      isPlaying() {
        return playing;
      },
      destroy() {
        stopAnim();
      },
    };
  }

  /* =========================================================================
   * 1. COMPACT MAIN-PAGE SANKEY (docs/index.html #anatomy)
   * ========================================================================= */
  function tourLink(base, external, state) {
    // The external tour must never receive local session data.
    if (external) return base;
    const params = new URLSearchParams({arch: state.archetypeId});
    if (Number.isFinite(state.requestWh) && state.requestWh > 0) {
      params.set("wh", String(state.requestWh));
      if (Number.isFinite(state.requestG) && state.requestG >= 0) {
        params.set("g", String(state.requestG));
      }
    }
    return base + "?" + params;
  }

  function mountCompactSankey(rootEl, opts) {
    const data = (opts && opts.data) || global.DC_POWER_DATA;
    if (!rootEl || !data || !global.d3 || !global.d3.sankey) return null;

    const callLabel = (opts && opts.callLabel) || "Your call";
    const deepBase = (opts && opts.deepLinkBase) || "./datacenter.html";
    const deepExternal = Boolean(opts && opts.deepLinkExternal);
    const hasInitialCall = Boolean(opts && Number.isFinite(opts.requestWh) && opts.requestWh > 0);
    const state = {
      data,
      archetypeId: (opts && opts.archetypeId) || "dgx_h100_air",
      unitMode: (opts && opts.unitMode) || "watts",
      requestWh: (opts && opts.requestWh) || null,
      requestG: (opts && opts.requestG) || null,
      showNvmlCut: false,
      includeIdle: false,
    };

    const initialCallText = hasInitialCall
      ? callLabel + " (" + (state.requestWh >= 1 ? state.requestWh.toFixed(2) + " Wh" : (state.requestWh * 1000).toFixed(1) + " mWh") + ")"
      : callLabel;

    rootEl.innerHTML =
      '<div class="dcp-bar">' +
      '  <div class="dcp-seg" role="group" aria-label="Facility archetype">' +
      data.archetypes
        .map(
          (a) =>
            `<button type="button" data-arch="${a.id}" aria-pressed="${a.id === state.archetypeId}">${a.short} <small>${a.pue.toFixed(2)}</small></button>`
        )
        .join("") +
      "  </div>" +
      '  <div class="dcp-seg" role="group" aria-label="Display unit">' +
      `    <button type="button" data-unit="watts" aria-pressed="${state.unitMode === "watts"}">1,000 W</button>` +
      `    <button type="button" data-unit="call" aria-pressed="${state.unitMode === "call"}" id="dcp-unit-call">${initialCallText}</button>` +
      "  </div>" +
      '  <div class="dcp-seg">' +
      '    <button type="button" data-cut="toggle" aria-pressed="false">Show what nvidia-smi misses</button>' +
      "  </div>" +
      "</div>" +
      '<div class="dcp-kpis" aria-live="polite"></div>' +
      '<div class="dcp-stage"></div>' +
      '<div class="dcp-foot-row">' +
      '  <span class="dcp-leg">' +
      '    <span><i class="dcp-sw loss"></i>Waste heat &amp; conversion loss</span>' +
      '    <span><i class="dcp-sw overhead"></i>Fabric, host &amp; I/O</span>' +
      '    <span><i class="dcp-sw memory"></i>HBM memory</span>' +
      '    <span><i class="dcp-sw compute"></i>Does the maths</span>' +
      "  </span>" +
      `  <a class="dcp-deep" id="dcp-deep-link" href="${deepBase}"${deepExternal ? ' target="_blank" rel="noopener noreferrer"' : ""}>Open full 8-layer data centre tour -></a>` +
      "</div>";

    const stage = rootEl.querySelector(".dcp-stage");
    const kpiEl = rootEl.querySelector(".dcp-kpis");
    const deepLink = rootEl.querySelector("#dcp-deep-link");
    const callBtn = rootEl.querySelector("#dcp-unit-call");
    const renderer = createSankeyCanvasRenderer(stage, { compact: true, height: 300 });

    function updateKpis() {
      const arch = getArchetype(data, state.archetypeId);
      const byId = indexNodes(arch.tree, {});
      const totalShare = 1.0;
      const nvmlShare = byId.accelerator_modules.share_of_facility_active;
      const silShare = byId.active_silicon.share_of_facility_active;
      const tenShare = byId.tensor_compute.share_of_facility_active;
      kpiEl.innerHTML =
        `<div class="dcp-kpi"><span>Utility meter</span><b>${formatShortVal(totalShare, state.unitMode, state)}</b><small>${arch.summary_tag}</small></div>` +
        `<div class="dcp-kpi"><span>GPU board (NVML)</span><b>${formatShortVal(nvmlShare, state.unitMode, state)}</b><small>${(nvmlShare * 100).toFixed(1)}% of building</small></div>` +
        `<div class="dcp-kpi"><span>Reaches the chip</span><b>${formatShortVal(silShare, state.unitMode, state)}</b><small>${(silShare * 100).toFixed(1)}% goes to the die and HBM</small></div>` +
        `<div class="dcp-kpi hi"><span>Does the maths</span><b>${formatShortVal(tenShare, state.unitMode, state)}</b><small>${(tenShare * 100).toFixed(1)}% goes to the Tensor Cores</small></div>`;

      if (deepLink) deepLink.href = tourLink(deepBase, deepExternal, state);
      if (callBtn) {
        callBtn.disabled = !(Number.isFinite(state.requestWh) && state.requestWh > 0);
      }
    }

    function syncAndRender() {
      rootEl.querySelectorAll("[data-arch]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-arch") === state.archetypeId));
      });
      rootEl.querySelectorAll("[data-unit]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-unit") === state.unitMode));
      });
      const cutBtn = rootEl.querySelector("[data-cut]");
      if (cutBtn) cutBtn.setAttribute("aria-pressed", String(state.showNvmlCut));
      updateKpis();
      renderer.render(state);
    }

    rootEl.addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn || btn.disabled) return;
      if (btn.hasAttribute("data-arch")) {
        state.archetypeId = btn.getAttribute("data-arch");
        syncAndRender();
      } else if (btn.hasAttribute("data-unit")) {
        state.unitMode = btn.getAttribute("data-unit");
        syncAndRender();
      } else if (btn.hasAttribute("data-cut")) {
        state.showNvmlCut = !state.showNvmlCut;
        syncAndRender();
      }
    });

    let rTimer = null;
    function onResize() {
      if (!rootEl.isConnected) {
        window.removeEventListener("resize", onResize);
        return;
      }
      clearTimeout(rTimer);
      rTimer = setTimeout(syncAndRender, 120);
    }
    window.addEventListener("resize", onResize);

    syncAndRender();

    return {
      updateCall(requestWh, requestG) {
        state.requestWh = requestWh;
        state.requestG = requestG;
        if (callBtn && Number.isFinite(requestWh) && requestWh > 0) {
          const eStr = requestWh >= 1 ? requestWh.toFixed(2) + " Wh" : (requestWh * 1000).toFixed(1) + " mWh";
          callBtn.textContent = callLabel + " (" + eStr + ")";
        }
        updateKpis();
        if (state.unitMode === "call") renderer.render(state);
      },
      rerender: syncAndRender,
    };
  }

  /* =========================================================================
   * 2. POWER MAP (docs/lab/datacenter.html)
   * ========================================================================= */
  function mountFullTour(opts) {
    const data = (opts && opts.data) || global.DC_POWER_DATA;
    const d3 = global.d3;
    if (!data || !d3 || !d3.sankey) return null;

    // Parse optional URL params from main calculator deep-link
    const qs = new URLSearchParams(window.location.search || "");
    const paramArch = qs.get("arch");
    const paramWh = parseFloat(qs.get("wh") || "");
    const paramG = parseFloat(qs.get("g") || "");
    const hasCall = Number.isFinite(paramWh) && paramWh > 0;

    const state = {
      data,
      archetypeId: data.archetypes.some((a) => a.id === paramArch) ? paramArch : "dgx_h100_air",
      includeIdle: false,
      unitMode: hasCall ? "call" : "watts",
      requestWh: hasCall ? paramWh : 0.245,
      requestG: hasCall ? (Number.isFinite(paramG) && paramG >= 0 ? paramG : null) : 0.088,
      meterIdx: 4, // default to NVML (nvidia-smi) so the user immediately sees the blind spot!
      phaseId: "batched",
      utilizationPct: 50,
      simScenarioId: "decode_tok",
    };

    /* --- BEAT 1: ANIMATED PARTICLE SANKEY --- */
    const sankeyStage = document.getElementById("beat-sankey-stage");
    const sankeyKpis = document.getElementById("beat-sankey-kpis");
    const sankeyArchBar = document.getElementById("beat-sankey-arch");
    const sankeyIdleBtn = document.getElementById("beat-sankey-idle");
    const sankeyUnitBar = document.getElementById("beat-sankey-unit");
    const sankeyPlayBtn = document.getElementById("beat-sankey-play");

    let sankeyRenderer = null;
    if (sankeyStage) {
      sankeyRenderer = createSankeyCanvasRenderer(sankeyStage, { compact: false, height: 420 });
      if (sankeyPlayBtn) {
        sankeyPlayBtn.textContent = sankeyRenderer.isPlaying() ? "Pause" : "Play";
        sankeyPlayBtn.setAttribute("aria-pressed", String(sankeyRenderer.isPlaying()));
      }
    }

    function renderBeat1() {
      if (!sankeyStage || !sankeyRenderer) return;
      const arch = getArchetype(data, state.archetypeId);
      const byId = indexNodes(arch.tree, {});
      const sc = state.includeIdle ? 0.90 : 1.0;

      if (sankeyArchBar) {
        sankeyArchBar.querySelectorAll("button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.getAttribute("data-arch") === state.archetypeId));
        });
      }
      if (sankeyUnitBar) {
        sankeyUnitBar.querySelectorAll("button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.getAttribute("data-unit") === state.unitMode));
        });
      }
      if (sankeyIdleBtn) {
        sankeyIdleBtn.setAttribute("aria-pressed", String(state.includeIdle));
      }

      if (sankeyKpis) {
        const pueLoss = byId.facility_overhead.share_of_facility_active * sc;
        const nvml = byId.accelerator_modules.share_of_facility_active * sc;
        const sil = byId.active_silicon.share_of_facility_active * sc;
        const ten = byId.tensor_compute.share_of_facility_active * sc;
        sankeyKpis.innerHTML =
          `<div class="dcp-kpi"><span>Cooling and power losses</span><b>${formatShortVal(pueLoss, state.unitMode, state)}</b><small>${(pueLoss * 100).toFixed(1)}% · PUE ${arch.pue.toFixed(2)}</small></div>` +
          `<div class="dcp-kpi"><span>GPU board (NVML)</span><b>${formatShortVal(nvml, state.unitMode, state)}</b><small>${(nvml * 100).toFixed(1)}% of building</small></div>` +
          `<div class="dcp-kpi"><span>Reaches the chip</span><b>${formatShortVal(sil, state.unitMode, state)}</b><small>${(sil * 100).toFixed(1)}% goes to the die and HBM</small></div>` +
          `<div class="dcp-kpi hi"><span>Does the maths</span><b>${formatShortVal(ten, state.unitMode, state)}</b><small>${(ten * 100).toFixed(1)}% goes to the Tensor Cores</small></div>`;
      }

      sankeyRenderer.render(state);
    }

    if (sankeyArchBar) {
      sankeyArchBar.innerHTML = data.archetypes
        .map(
          (a) =>
            `<button type="button" data-arch="${a.id}" aria-pressed="${a.id === state.archetypeId}">${a.short} <small>PUE ${a.pue.toFixed(2)}</small></button>`
        )
        .join("");
      sankeyArchBar.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-arch]");
        if (!b) return;
        state.archetypeId = b.getAttribute("data-arch");
        renderAll();
      });
    }
    if (sankeyUnitBar) {
      sankeyUnitBar.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-unit]");
        if (!b) return;
        state.unitMode = b.getAttribute("data-unit");
        renderBeat1();
        renderBeat2();
      });
    }
    if (sankeyIdleBtn) {
      sankeyIdleBtn.addEventListener("click", () => {
        state.includeIdle = !state.includeIdle;
        renderBeat1();
        renderBeat3();
      });
    }
    if (sankeyPlayBtn && sankeyRenderer) {
      sankeyPlayBtn.addEventListener("click", () => {
        const next = !sankeyRenderer.isPlaying();
        sankeyRenderer.setPlaying(next);
        sankeyPlayBtn.textContent = next ? "Pause" : "Play";
        sankeyPlayBtn.setAttribute("aria-pressed", String(next));
      });
    }

    /* --- BEAT 2: 8-LAYER ZOOMABLE D3 ICICLE --- */
    const icicleStage = document.getElementById("beat-icicle-stage");
    const icicleCrumbs = document.getElementById("beat-icicle-crumbs");
    const icicleStrip = document.getElementById("beat-icicle-strip");
    let focusedNodeId = "utility_meter";

    function renderBeat2() {
      if (!icicleStage) return;
      const pal = themePalette();
      const arch = getArchetype(data, state.archetypeId);
      const rect = icicleStage.getBoundingClientRect();
      const width = Math.max(320, Math.floor(rect.width || 980));
      const height = 400;

      // Build D3 hierarchy where leaf values equal share_of_facility_active (conserved)
      const root = d3
        .hierarchy(arch.tree)
        .sum((d) => (d.children && d.children.length ? 0 : d.share_of_facility_active));

      d3.partition().size([height, (root.height + 1) * (width / 4.2)])(root);

      const allNodes = root.descendants();
      let focus = allNodes.find((n) => n.data.id === focusedNodeId) || root;

      icicleStage.innerHTML = "";
      const svg = d3
        .select(icicleStage)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("width", width)
        .attr("height", height)
        .style("overflow", "hidden")
        .attr("role", "group")
        .attr("aria-label", "Zoomable 8-tier data centre power hierarchy icicle chart");

      const colW = width / Math.min(5, root.height + 1);
      allNodes.forEach((d) => {
        d.target = {
          x0: d.x0,
          x1: d.x1,
          y0: d.depth * colW,
          y1: (d.depth + 1) * colW,
        };
      });

      const cell = svg
        .selectAll("g")
        .data(allNodes)
        .join("g")
        .attr("tabindex", 0)
        .attr("role", "button")
        .attr(
          "aria-label",
          (d) =>
            `${d.data.label} ${d.data.tier} · ${formatShortVal(d.value, state.unitMode, state)} (${(d.value * 100).toFixed(1)}%)`
        )
        .style("cursor", "pointer");

      const rectSel = cell
        .append("rect")
        .attr("fill", (d) => kindColor(d.data.kind, pal))
        .attr("fill-opacity", (d) => (d.children ? 0.78 : 0.92))
        .attr("stroke", pal.bg)
        .attr("stroke-width", 1.5);

      const clipPrefix = "ic-clip-" + Math.random().toString(36).slice(2, 7) + "-";
      const clipRects = cell
        .append("clipPath")
        .attr("id", (d, i) => clipPrefix + i)
        .append("rect");

      const textG = cell.append("g").attr("clip-path", (d, i) => `url(#${clipPrefix}${i})`);

      const tTitle = textG
        .append("text")
        .attr("x", 8)
        .attr("y", 17)
        .attr("fill", "#ffffff")
        .attr("font-size", "12px")
        .attr("font-weight", "600")
        .text((d) => d.data.label);

      const tSub = textG
        .append("text")
        .attr("x", 8)
        .attr("y", 33)
        .attr("fill", "rgba(255,255,255,0.88)")
        .attr("font-size", "11px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => `${d.data.tier} · ${formatShortVal(d.value, state.unitMode, state)} (${(d.value * 100).toFixed(1)}%)`);

      function updateTelemetry(node) {
        focusedNodeId = node.data.id;
        if (icicleCrumbs) {
          const ancestors = node.ancestors().reverse();
          icicleCrumbs.innerHTML = ancestors
            .map(
              (a, i) =>
                `<button type="button" data-cid="${a.data.id}" ${
                  i === ancestors.length - 1 ? 'aria-current="location"' : ""
                }>${a.data.tier} ${a.data.label}</button>`
            )
            .join('<span class="dcp-sep">/</span>');
          icicleCrumbs.querySelectorAll("button").forEach((b) => {
            b.addEventListener("click", () => {
              const target = allNodes.find((n) => n.data.id === b.getAttribute("data-cid"));
              if (target) zoomTo(target, true);
            });
          });
        }
        if (icicleStrip) {
          const d = node.data;
          const parentShare = node.parent ? (node.value / node.parent.value) * 100 : 100;
          icicleStrip.innerHTML =
            `<div><span>Tier</span><b>${d.tier || "L0"}</b></div>` +
            `<div><span>Power share</span><b>${formatShortVal(node.value, state.unitMode, state)} (${(node.value * 100).toFixed(1)}%)</b></div>` +
            `<div><span>Share of parent</span><b>${parentShare.toFixed(1)}%</b></div>` +
            `<div><span>Voltage</span><b>${d.voltage || arch.voltage_path}</b></div>` +
            `<div><span>Cooling</span><b>${d.cooling || arch.cooling}</b></div>` +
            `<div><span>Gramly model</span><b>${d.gramly_layer || "Mapped"}</b></div>`;
        }
      }

      function zoomTo(p, animate) {
        focus = p;
        updateTelemetry(p);
        const span = Math.max(1e-6, p.x1 - p.x0);
        const depthOffset = Math.max(0, p.depth);
        const remaining = root.height - depthOffset + 1;
        const visibleCols = Math.max(2, Math.min(width < 600 ? 2 : 5, remaining));
        const dynColW = width / visibleCols;

        allNodes.forEach((d) => {
          d.target = {
            x0: ((d.x0 - p.x0) / span) * height,
            x1: ((d.x1 - p.x0) / span) * height,
            y0: (d.depth - depthOffset) * dynColW,
            y1: (d.depth - depthOffset + 1) * dynColW,
          };
        });

        const dur = animate && !REDUCED_MOTION ? 480 : 0;
        const t = svg.transition().duration(dur).ease(d3.easeCubicOut);

        cell
          .transition(t)
          .attr("transform", (d) => `translate(${d.target.y0},${d.target.x0})`);

        rectSel
          .transition(t)
          .attr("width", (d) => Math.max(0, d.target.y1 - d.target.y0 - 1.5))
          .attr("height", (d) => Math.max(0, d.target.x1 - d.target.x0 - 1.5))
          .attr("fill-opacity", (d) => (d === p ? 1 : d.children ? 0.78 : 0.9));

        clipRects
          .transition(t)
          .attr("width", (d) => Math.max(0, d.target.y1 - d.target.y0 - 4))
          .attr("height", (d) => Math.max(0, d.target.x1 - d.target.x0 - 2));

        const inView = (d) => d.target.y1 > 1 && d.target.y0 < width - 1 && d.target.x1 > 1 && d.target.x0 < height - 1;
        tTitle
          .attr("visibility", (d) => (inView(d) && d.target.x1 - d.target.x0 > 20 ? "visible" : "hidden"))
          .transition(t)
          .attr("opacity", (d) => (inView(d) && d.target.x1 - d.target.x0 > 20 ? 1 : 0));
        tSub
          .attr("visibility", (d) => (inView(d) && d.target.x1 - d.target.x0 > 38 ? "visible" : "hidden"))
          .transition(t)
          .attr("opacity", (d) => (inView(d) && d.target.x1 - d.target.x0 > 38 ? 1 : 0));
      }

      cell.on("click", (_evt, p) => {
        zoomTo(p === focus && p.parent ? p.parent : p, true);
      });
      cell.on("keydown", (evt, p) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          zoomTo(p === focus && p.parent ? p.parent : p, true);
        } else if (evt.key === "Escape" && focus.parent) {
          zoomTo(focus.parent, true);
        }
      });

      zoomTo(focus, false);
    }

    /* --- BEAT 3: INTERACTIVE ISO/IEC 30134-2 METER BOUNDARY SCRUBBER --- */
    const meterStage = document.getElementById("beat-meter-stage");
    const meterBtns = document.getElementById("beat-meter-btns");
    const meterReadout = document.getElementById("beat-meter-readout");

    function renderBeat3() {
      if (!meterStage) return;
      const pal = themePalette();
      const arch = getArchetype(data, state.archetypeId);
      const bounds = data.meter_boundaries;
      const sc = state.includeIdle ? 0.90 : 1.0;

      const points = bounds.map((b, i) => {
        const raw = arch.meter_shares[b.id];
        const share = i === 0 ? 1.0 : raw * sc;
        return Object.assign({}, b, { idx: i, share });
      });

      if (meterBtns) {
        meterBtns.innerHTML = points
          .map(
            (p) =>
              `<button type="button" data-midx="${p.idx}" aria-pressed="${p.idx === state.meterIdx}">${p.short} <small>${(p.share * 100).toFixed(0)}%</small></button>`
          )
          .join("");
        meterBtns.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            state.meterIdx = parseInt(b.getAttribute("data-midx"), 10);
            renderBeat3();
          });
        });
      }

      const active = points[state.meterIdx] || points[4];
      const measuredPct = active.share * 100;
      const missedPct = 100 - measuredPct;
      const mult = 100 / Math.max(0.1, measuredPct);

      if (meterReadout) {
        meterReadout.innerHTML =
          `<div class="dcp-kpi"><span>Measured at ${active.short}</span><b>${measuredPct.toFixed(1)}%</b><small>${active.label}</small></div>` +
          `<div class="dcp-kpi warn"><span>Not measured</span><b>${missedPct.toFixed(1)}%</b><small>${active.misses}</small></div>` +
          `<div class="dcp-kpi hi"><span>Real total / meter</span><b>${mult.toFixed(2)}x</b><small>${active.who_uses}</small></div>`;
      }

      const rect = meterStage.getBoundingClientRect();
      const width = Math.max(320, Math.floor(rect.width || 960));
      const height = 225;
      const mL = 24;
      const mR = 24;
      const mT = 36;
      const mB = 46;
      const plotW = width - mL - mR;
      const plotH = height - mT - mB;

      meterStage.innerHTML = "";
      const svg = d3
        .select(meterStage)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("width", width)
        .attr("height", height)
        .attr("role", "img")
        .attr("aria-label", "Interactive metering boundary scrubber showing measured power vs blind spot");

      // Diagonal hatch pattern for unmeasured zone
      const defs = svg.append("defs");
      const pat = defs
        .append("pattern")
        .attr("id", "dcp-hatch")
        .attr("width", 8)
        .attr("height", 8)
        .attr("patternUnits", "userSpaceOnUse")
        .attr("patternTransform", "rotate(45)");
      pat.append("line").attr("x1", 0).attr("y1", 0).attr("x2", 0).attr("y2", 8).attr("stroke", pal.loss).attr("stroke-width", 2).attr("opacity", 0.35);

      const x = d3.scaleLinear().domain([0, points.length - 1]).range([mL, width - mR]);
      const y = d3.scaleLinear().domain([0, 1]).range([mT + plotH, mT]);

      const area = d3
        .area()
        .x((d) => x(d.idx))
        .y0(y(0))
        .y1((d) => y(d.share))
        .curve(d3.curveMonotoneX);

      const line = d3
        .line()
        .x((d) => x(d.idx))
        .y((d) => y(d.share))
        .curve(d3.curveMonotoneX);

      // Left (blind spot) clip and Right (measured) clip
      const cutX = x(active.idx);
      defs.append("clipPath").attr("id", "dcp-left-clip").append("rect").attr("x", 0).attr("y", 0).attr("width", cutX).attr("height", height);
      defs.append("clipPath").attr("id", "dcp-right-clip").append("rect").attr("x", cutX).attr("y", 0).attr("width", width - cutX).attr("height", height);

      // Full baseline grid
      [0.25, 0.5, 0.75, 1.0].forEach((v) => {
        svg
          .append("line")
          .attr("x1", mL)
          .attr("x2", width - mR)
          .attr("y1", y(v))
          .attr("y2", y(v))
          .attr("stroke", pal.rule)
          .attr("stroke-dasharray", v === 1 ? null : "2 3");
      });

      // Left unmeasured area (hatched)
      svg.append("path").datum(points).attr("d", area).attr("fill", "url(#dcp-hatch)").attr("clip-path", "url(#dcp-left-clip)");
      svg.append("path").datum(points).attr("d", area).attr("fill", pal.loss).attr("opacity", 0.08).attr("clip-path", "url(#dcp-left-clip)");

      // Right measured area (vivid teal)
      svg.append("path").datum(points).attr("d", area).attr("fill", pal.memory).attr("opacity", 0.28).attr("clip-path", "url(#dcp-right-clip)");

      // Top curve
      svg.append("path").datum(points).attr("d", line).attr("fill", "none").attr("stroke", pal.ink).attr("stroke-width", 2.2);

      // Checkpoint dots & bottom labels
      const dots = svg.selectAll("g.pt").data(points).join("g").attr("class", "pt").style("cursor", "pointer");
      dots
        .append("circle")
        .attr("cx", (d) => x(d.idx))
        .attr("cy", (d) => y(d.share))
        .attr("r", (d) => (d.idx === active.idx ? 7 : 4.5))
        .attr("fill", (d) => (d.idx === active.idx ? pal.loss : d.idx < active.idx ? pal.mute : pal.memory))
        .attr("stroke", pal.bg)
        .attr("stroke-width", 2);

      dots
        .append("text")
        .attr("x", (d) => x(d.idx))
        .attr("y", height - 18)
        .attr("text-anchor", (d) => (d.idx === 0 ? "start" : d.idx === points.length - 1 ? "end" : "middle"))
        .attr("fill", (d) => (d.idx === active.idx ? pal.loss : pal.ink2))
        .attr("font-size", width < 560 ? "10.5px" : "12px")
        .attr("font-weight", (d) => (d.idx === active.idx ? "700" : "500"))
        .text((d) => d.short);

      dots
        .append("text")
        .attr("x", (d) => x(d.idx))
        .attr("y", (d) => y(d.share) - 11)
        .attr("text-anchor", (d) => (d.idx === 0 ? "start" : d.idx === points.length - 1 ? "end" : "middle"))
        .attr("fill", (d) => (d.idx === active.idx ? pal.loss : pal.mute))
        .attr("font-size", "11px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => (d.share * 100).toFixed(0) + "%");

      dots.on("click", (_e, d) => {
        state.meterIdx = d.idx;
        renderBeat3();
      });

      // Draggable vertical probe handle
      const probe = svg.append("g").style("cursor", "ew-resize");
      probe
        .append("line")
        .attr("x1", cutX)
        .attr("x2", cutX)
        .attr("y1", 12)
        .attr("y2", mT + plotH)
        .attr("stroke", pal.loss)
        .attr("stroke-width", 2.5);

      probe
        .append("rect")
        .attr("x", cutX - 28)
        .attr("y", 4)
        .attr("width", 56)
        .attr("height", 20)
        .attr("rx", 3)
        .attr("fill", pal.loss);

      probe
        .append("text")
        .attr("x", cutX)
        .attr("y", 18)
        .attr("text-anchor", "middle")
        .attr("fill", "#ffffff")
        .attr("font-size", "11px")
        .attr("font-weight", "600")
        .text("DRAG");

      // Wide invisible drag strip across entire plot
      const dragZone = svg
        .append("rect")
        .attr("x", mL - 10)
        .attr("y", 0)
        .attr("width", plotW + 20)
        .attr("height", height)
        .attr("fill", "transparent")
        .style("cursor", "ew-resize");

      const onDrag = d3.drag().on("start drag", (evt) => {
        const idxFloat = x.invert(Math.max(mL, Math.min(width - mR, evt.x)));
        const nearest = Math.max(0, Math.min(points.length - 1, Math.round(idxFloat)));
        if (nearest !== state.meterIdx) {
          state.meterIdx = nearest;
          renderBeat3();
        }
      });
      dragZone.call(onDrag);
    }

    /* --- BEAT 4: WORKLOAD PHASE MORPH + NON-GPU IDLE CLIFF --- */
    const phaseBtns = document.getElementById("beat-phase-btns");
    const phaseStage = document.getElementById("beat-phase-stage");
    const idleSlider = document.getElementById("beat-idle-util");
    const idleOut = document.getElementById("beat-idle-util-out");
    const idleStage = document.getElementById("beat-idle-stage");

    function computePhaseBuckets(arch, phase) {
      const byId = indexNodes(arch.tree, {});
      const m = phase.multipliers;
      const w = (id) => (byId[id] ? byId[id].share_of_facility_active * 1000 * (m[id] || 1) : 0);
      const buckets = [
        { id: "tensor", label: "Tensor Cores", kind: "compute", w: w("tensor_compute") },
        { id: "hbm", label: "HBM & SRAM", kind: "memory", w: w("hbm_memory") + w("on_die_sram") },
        { id: "vrm_psu", label: "VRM, PSU & Fans", kind: "loss", w: w("gpu_vrm_pdn") + w("rack_psu_conversion") + w("chassis_fans") },
        { id: "host_net", label: "Host, Fabric & SerDes", kind: "overhead", w: w("host_subsystems") + w("nvswitch_fabric") + w("cluster_fabric") + w("serdes_leakage") },
        { id: "pue", label: "Facility PUE", kind: "loss", w: w("cooling_plant") + w("electrical_losses") + w("building_misc") },
      ];
      const total = buckets.reduce((s, b) => s + b.w, 0);
      buckets.forEach((b) => {
        b.pct = total > 0 ? (b.w / total) * 100 : 0;
      });
      return { buckets, total };
    }

    function renderBeat4Phase() {
      if (!phaseStage) return;
      const pal = themePalette();
      const arch = getArchetype(data, state.archetypeId);
      const phases = data.workload_phases;

      if (phaseBtns) {
        phaseBtns.innerHTML = phases
          .map(
            (p) =>
              `<button type="button" data-phase="${p.id}" aria-pressed="${p.id === state.phaseId}">${p.short} <small>${p.gpu_tdp_pct}%</small></button>`
          )
          .join("");
        phaseBtns.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            state.phaseId = b.getAttribute("data-phase");
            renderBeat4Phase();
          });
        });
      }

      const activePhase = phases.find((p) => p.id === state.phaseId) || phases[1];
      const { buckets, total } = computePhaseBuckets(arch, activePhase);

      const rect = phaseStage.getBoundingClientRect();
      const width = Math.max(460, Math.floor(rect.width || 460));
      const height = 270;
      const mL = 138;
      const mR = 72;
      const mT = 36;
      const mB = 22;

      phaseStage.innerHTML = "";
      const svg = d3
        .select(phaseStage)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("width", width)
        .attr("height", height)
        .style("max-width", "100%")
        .style("height", "auto")
        .attr("role", "img")
        .attr("aria-label", "Power breakdown by inference workload phase");

      svg
        .append("text")
        .attr("x", 0)
        .attr("y", 15)
        .attr("fill", pal.ink)
        .attr("font-size", "13px")
        .attr("font-weight", "600")
        .text(`${activePhase.label}: ${Math.round(total)} W total (${Math.round(total / 10)}% of reference)`);

      svg
        .append("text")
        .attr("x", 0)
        .attr("y", 30)
        .attr("fill", pal.mute)
        .attr("font-size", "11.5px")
        .text(activePhase.tag);

      const x = d3.scaleLinear().domain([0, 460]).range([mL, width - mR]);
      const y = d3
        .scaleBand()
        .domain(buckets.map((b) => b.label))
        .range([mT + 10, height - mB])
        .padding(0.28);

      const g = svg.selectAll("g.row").data(buckets).join("g").attr("class", "row");

      g.append("text")
        .attr("x", mL - 10)
        .attr("y", (d) => y(d.label) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("text-anchor", "end")
        .attr("fill", pal.ink2)
        .attr("font-size", "12px")
        .text((d) => d.label);

      g.append("rect")
        .attr("x", mL)
        .attr("y", (d) => y(d.label))
        .attr("width", width - mL - mR)
        .attr("height", y.bandwidth())
        .attr("fill", pal.faint);

      g.append("rect")
        .attr("x", mL)
        .attr("y", (d) => y(d.label))
        .attr("height", y.bandwidth())
        .attr("fill", (d) => kindColor(d.kind, pal))
        .attr("width", 0)
        .transition()
        .duration(REDUCED_MOTION ? 0 : 380)
        .attr("width", (d) => Math.max(2, x(d.w) - mL));

      g.append("text")
        .attr("x", (d) => Math.min(width - 6, x(d.w) + 6))
        .attr("y", (d) => y(d.label) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("fill", pal.ink)
        .attr("font-size", "11.5px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => `${Math.round(d.w)} W (${d.pct.toFixed(0)}%)`);
    }

    function renderBeat4Idle() {
      if (!idleStage) return;
      const pal = themePalette();
      const util = state.utilizationPct / 100;
      if (idleOut) idleOut.textContent = state.utilizationPct + "% utilization";

      // Effective energy penalty factor vs 100% continuous utilization:
      // P_avg = util * 1.0 + (1 - util) * idle_frac  ->  Energy per unit work = P_avg / util
      const rows = data.non_gpu_idle_floors.map((r) => {
        const idleFrac = r.idle_pct / 100;
        const avgPowerFrac = util + (1 - util) * idleFrac;
        const penalty = avgPowerFrac / Math.max(0.05, util);
        return Object.assign({}, r, { penalty, idleShareAtUtil: ((1 - util) * idleFrac) / avgPowerFrac });
      });

      const rect = idleStage.getBoundingClientRect();
      const width = Math.max(280, Math.floor(rect.width || 460));
      const height = 270;
      const mL = 138;
      const mR = 76;
      const mT = 36;
      const mB = 22;

      idleStage.innerHTML = "";
      const svg = d3
        .select(idleStage)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("width", width)
        .attr("height", height)
        .attr("role", "img")
        .attr("aria-label", "Idle power floor penalty across GPU, TPU and non-GPU accelerators");

      svg
        .append("text")
        .attr("x", 0)
        .attr("y", 15)
        .attr("fill", pal.ink)
        .attr("font-size", "13px")
        .attr("font-weight", "600")
        .text(`Energy multiplier per useful token at ${state.utilizationPct}% load`);

      svg
        .append("text")
        .attr("x", 0)
        .attr("y", 30)
        .attr("fill", pal.mute)
        .attr("font-size", "11.5px")
        .text("1.0x = fully utilized · higher idle floors spike at low load");

      const maxPen = Math.max(3.0, d3.max(rows, (r) => r.penalty) * 1.05);
      const x = d3.scaleLinear().domain([0, maxPen]).range([mL, width - mR]);
      const y = d3
        .scaleBand()
        .domain(rows.map((r) => r.label))
        .range([mT + 10, height - mB])
        .padding(0.26);

      // 1.0x reference hairline
      svg
        .append("line")
        .attr("x1", x(1))
        .attr("x2", x(1))
        .attr("y1", mT + 6)
        .attr("y2", height - mB)
        .attr("stroke", pal.mute)
        .attr("stroke-dasharray", "3 3");

      const g = svg.selectAll("g.irow").data(rows).join("g").attr("class", "irow");

      g.append("text")
        .attr("x", mL - 10)
        .attr("y", (d) => y(d.label) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("text-anchor", "end")
        .attr("fill", pal.ink2)
        .attr("font-size", "11.5px")
        .text((d) => d.label);

      // Useful 1.0x base bar
      g.append("rect")
        .attr("x", mL)
        .attr("y", (d) => y(d.label))
        .attr("width", Math.max(1, x(1) - mL))
        .attr("height", y.bandwidth())
        .attr("fill", pal.memory)
        .attr("opacity", 0.72);

      // Idle penalty overflow bar (> 1.0x)
      g.append("rect")
        .attr("x", x(1))
        .attr("y", (d) => y(d.label))
        .attr("width", (d) => Math.max(0, x(d.penalty) - x(1)))
        .attr("height", y.bandwidth())
        .attr("fill", (d) => (d.idle_pct >= 50 ? pal.loss : pal.overhead));

      g.append("text")
        .attr("x", (d) => x(d.penalty) + 6)
        .attr("y", (d) => y(d.label) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("fill", (d) => (d.idle_pct >= 50 ? pal.loss : pal.ink))
        .attr("font-size", "11px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => `${d.penalty.toFixed(2)}x (${d.idle_pct}% idle)`);
    }

    if (idleSlider) {
      idleSlider.value = String(state.utilizationPct);
      idleSlider.addEventListener("input", () => {
        state.utilizationPct = parseInt(idleSlider.value, 10) || 50;
        renderBeat4Idle();
      });
    }

    /* --- BEAT 5: SILICON PHYSICS HOP SIMULATOR --- */
    const physBtns = document.getElementById("beat-phys-btns");
    const physStage = document.getElementById("beat-phys-stage");
    const physOdo = document.getElementById("beat-phys-odo");

    function renderBeat5(firePulse) {
      if (!physStage) return;
      const pal = themePalette();
      const hops = data.silicon_hops.hops;
      const scenarios = data.silicon_hops.scenarios;
      const scen = scenarios.find((s) => s.id === state.simScenarioId) || scenarios[1];

      if (physBtns) {
        physBtns.innerHTML =
          scenarios
            .map(
              (s) =>
                `<button type="button" data-sc="${s.id}" aria-pressed="${s.id === state.simScenarioId}">${s.label}</button>`
            )
            .join("") + '<button type="button" data-replay="1" class="dcp-replay">Fire pulse</button>';
        physBtns.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            if (b.hasAttribute("data-sc")) {
              state.simScenarioId = b.getAttribute("data-sc");
            }
            renderBeat5(true);
          });
        });
      }

      if (physOdo) {
        physOdo.innerHTML =
          `<b>${scen.relative_energy_index.toFixed(1)}x</b><span>relative energy per token vs. batched prefill · ${scen.tag}</span>`;
      }

      const rect = physStage.getBoundingClientRect();
      const width = Math.max(580, Math.floor(rect.width || 960));
      const height = 270;
      const mL = 168;
      const mR = 178;
      const mT = 26;
      const mB = 22;

      physStage.innerHTML = "";
      const svg = d3
        .select(physStage)
        .append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("width", width)
        .attr("height", height)
        .style("max-width", "100%")
        .style("height", "auto")
        .attr("role", "img")
        .attr("aria-label", "Log-scale energy per operation and byte across silicon to optical data paths");

      const xLog = d3.scaleLog().domain([0.15, 220]).range([mL, width - mR]);
      const y = d3
        .scaleBand()
        .domain(hops.map((h) => h.id))
        .range([mT, height - mB])
        .padding(0.32);

      // Column headers
      svg.append("text").attr("x", mL).attr("y", 14).attr("fill", pal.mute).attr("font-size", "11px").text("Energy per op / byte (log scale, pJ)");
      svg.append("text").attr("x", width - 4).attr("y", 14).attr("text-anchor", "end").attr("fill", pal.mute).attr("font-size", "11px").text("Token share");

      const rows = svg.selectAll("g.hop").data(hops).join("g").attr("class", "hop");

      rows
        .append("text")
        .attr("x", mL - 10)
        .attr("y", (d) => y(d.id) + y.bandwidth() / 2 - 4)
        .attr("text-anchor", "end")
        .attr("fill", pal.ink)
        .attr("font-size", "12px")
        .attr("font-weight", "600")
        .text((d) => d.label);

      rows
        .append("text")
        .attr("x", mL - 10)
        .attr("y", (d) => y(d.id) + y.bandwidth() / 2 + 10)
        .attr("text-anchor", "end")
        .attr("fill", pal.mute)
        .attr("font-size", "10.5px")
        .text((d) => d.distance);

      // Track line
      rows
        .append("rect")
        .attr("x", mL)
        .attr("y", (d) => y(d.id) + y.bandwidth() / 2 - 2)
        .attr("width", (d) => Math.max(4, xLog(d.pj) - mL))
        .attr("height", 4)
        .attr("fill", pal.rule);

      // Weighted active fill proportional to scenario share
      rows
        .append("rect")
        .attr("x", mL)
        .attr("y", (d) => y(d.id))
        .attr("height", y.bandwidth())
        .attr("fill", (d) => kindColor(d.kind, pal))
        .attr("opacity", (d) => 0.25 + (scen.shares[d.id] || 0) * 0.75)
        .attr("width", (d) => Math.max(4, xLog(d.pj) - mL));

      // Endpoint dot + pJ label
      rows
        .append("circle")
        .attr("cx", (d) => xLog(d.pj))
        .attr("cy", (d) => y(d.id) + y.bandwidth() / 2)
        .attr("r", (d) => 4 + (scen.shares[d.id] || 0) * 6)
        .attr("fill", (d) => kindColor(d.kind, pal))
        .attr("stroke", pal.bg)
        .attr("stroke-width", 1.8);

      rows
        .append("text")
        .attr("x", (d) => xLog(d.pj) + 12)
        .attr("y", (d) => y(d.id) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("fill", pal.ink2)
        .attr("font-size", "11px")
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => `${d.pj} ${d.unit} (${d.rel}x)`);

      // Right-hand scenario share callout
      rows
        .append("text")
        .attr("x", width - 4)
        .attr("y", (d) => y(d.id) + y.bandwidth() / 2)
        .attr("dy", "0.35em")
        .attr("text-anchor", "end")
        .attr("fill", (d) => ((scen.shares[d.id] || 0) >= 0.25 ? pal.loss : pal.ink))
        .attr("font-size", "12px")
        .attr("font-weight", (d) => ((scen.shares[d.id] || 0) >= 0.25 ? "700" : "500"))
        .attr("font-family", '"IBM Plex Mono", ui-monospace, monospace')
        .text((d) => Math.round((scen.shares[d.id] || 0) * 100) + "%");

      // Fire ngrok-style animated pulses along each hop proportional to scenario share
      if (firePulse && !REDUCED_MOTION) {
        hops.forEach((h) => {
          const share = scen.shares[h.id] || 0;
          const nPulses = Math.max(1, Math.round(share * 8));
          const cy = y(h.id) + y.bandwidth() / 2;
          const xEnd = xLog(h.pj);
          for (let i = 0; i < nPulses; i++) {
            svg
              .append("circle")
              .attr("cx", mL)
              .attr("cy", cy)
              .attr("r", 3.5)
              .attr("fill", kindColor(h.kind, pal))
              .attr("opacity", 0.95)
              .transition()
              .delay(i * 95)
              .duration(520 + (xEnd - mL) * 0.45)
              .ease(d3.easeCubicOut)
              .attr("cx", xEnd)
              .attr("r", 6.5)
              .attr("opacity", 0)
              .remove();
          }
        });
      }
    }

    function renderAll() {
      renderBeat1();
      renderBeat2();
      renderBeat3();
      renderBeat4Phase();
      renderBeat4Idle();
      renderBeat5(false);
    }

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderAll, 140);
    });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      if (mq && mq.addEventListener) {
        mq.addEventListener("change", renderAll);
      }
    }

    renderAll();

    return { renderAll };
  }

  global.DCPowerViz = {
    tourLink,
    mountCompactSankey,
    mountFullTour,
    buildSankeyGraph,
  };
})(typeof window !== "undefined" ? window : globalThis);
