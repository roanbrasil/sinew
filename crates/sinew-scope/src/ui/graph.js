// Graph drawing for the trace page. Served as part of pages.js; helpers
// (h, append, fmt) come from app.js. A trace is untrusted input: names only
// ever become text nodes or attribute values, never markup, and lookups use
// Map so a node called "__proto__" is just another name.

const GRAPH_START = "__start__";
const GRAPH_END = "__end__";
const GRAPH_LIMITS = { nodes: 200, edges: 1000, depth: 6, bends: 4000 };
const GRAPH_SIZE = { nodeH: 44, pillH: 26, gapX: 28, gapY: 46, pad: 14, head: 48, loop: 26 };

// ---------- data ----------

/** The runs whose metadata carries a graph shape (`GraphView`), oldest first. */
function graphRuns(runs) {
  return runs
    .filter((r) => r.kind === "graph" && r.metadata && r.metadata.graph && Array.isArray(r.metadata.graph.nodes))
    .sort((a, b) => a.start_ms - b.start_ms);
}

/** A checked copy of a `GraphView`. Throws when it is too large to draw. */
function graphShape(raw, depth = 0, count = { nodes: 0, edges: 0 }) {
  const nodes = new Map();
  const list = (v) => (Array.isArray(v) ? v : []).filter((x) => x && typeof x === "object");
  if (depth > GRAPH_LIMITS.depth) throw new Error("The graph is nested too deeply to draw.");
  for (const n of list(raw.nodes)) {
    if (typeof n.name !== "string" || n.name === GRAPH_START || n.name === GRAPH_END || nodes.has(n.name)) continue;
    if (++count.nodes > GRAPH_LIMITS.nodes) throw new Error(`The graph has more than ${GRAPH_LIMITS.nodes} nodes; it is too large to draw.`);
    nodes.set(n.name, {
      name: n.name,
      kind: n.kind,
      notes: [n.kind === "command" && "returns a command", n.interrupt_before && "pauses before", n.interrupt_after && "pauses after",
        n.retry && "retry", n.cache && "cache", n.timeout && "timeout"].filter(Boolean),
      sub: n.subgraph && typeof n.subgraph === "object" ? graphShape(n.subgraph, depth + 1, count) : null,
    });
  }
  const edges = [];
  const out = new Map();
  for (const e of list(raw.edges)) {
    if (!(e.from === GRAPH_START || nodes.has(e.from)) || !(e.to === GRAPH_END || nodes.has(e.to))) continue;
    if (!out.has(e.from)) out.set(e.from, new Map());
    if (out.get(e.from).has(e.to)) continue;
    if (++count.edges > GRAPH_LIMITS.edges) throw new Error(`The graph has more than ${GRAPH_LIMITS.edges} edges; it is too large to draw.`);
    const edge = { from: e.from, to: e.to, kind: String(e.kind || "static") };
    out.get(e.from).set(e.to, edge);
    edges.push(edge);
  }
  return { nodes, edges, out };
}

/** True for the output `sinew-graph` records when a node calls `interrupt`. */
function isInterruptOutput(o) {
  return !!o && typeof o === "object" && Object.keys(o).length === 1 && Array.isArray(o.interrupted) && o.interrupted.length > 0;
}

/**
 * What happened to `shape` in `instances`, the graph runs that executed it (a
 * subgraph in a loop has several). `kids` maps a run id to its child runs.
 * Returns the state of every node and the set of edges that were followed.
 *
 * Traces record node runs, not routing decisions, so an edge counts as
 * followed when its target ran in the superstep right after its source.
 */
function graphProgress(shape, instances, kids) {
  const nodes = new Map();
  for (const name of shape.nodes.keys()) nodes.set(name, { runs: [], steps: [], status: "idle", sub: null });
  const taken = new Set();
  const take = (from, to) => {
    const e = shape.out.get(from) && shape.out.get(from).get(to);
    if (e) taken.add(e);
    return !!e;
  };
  const paused = new Set();
  for (const g of instances) {
    const steps = new Map();
    const runs = (kids.get(g.id) || []).filter((r) => r.kind === "node" && nodes.has(r.name));
    for (const r of runs) {
      nodes.get(r.name).runs.push(r);
      const step = r.metadata && r.metadata.step;
      if (!Number.isInteger(step)) continue;
      if (!steps.has(step)) steps.set(step, []);
      steps.get(step).push(r);
    }
    const order = [...steps.keys()].sort((a, b) => a - b);
    const last = order[order.length - 1];
    const out = g.outputs && typeof g.outputs === "object" ? g.outputs : {};
    // When a node interrupts, `next` repeats the tasks of that step, finished
    // siblings included; otherwise it lists what waits at a breakpoint.
    const inside = runs.some((r) => isInterruptOutput(r.outputs));
    const waiting = out.status === "interrupted" && !inside && Array.isArray(out.next) ? out.next.filter((n) => nodes.has(n)) : [];
    waiting.forEach((n) => paused.add(n));

    if (order[0] === 0 && !(g.inputs && g.inputs.resumed)) steps.get(0).forEach((r) => take(GRAPH_START, r.name));
    else if (!order.length) waiting.forEach((n) => take(GRAPH_START, n));
    for (const step of order) {
      const next = step === last ? waiting : (steps.get(step + 1) || []).map((r) => r.name);
      for (const r of steps.get(step)) {
        if (r.error || isInterruptOutput(r.outputs)) continue;
        const moved = next.map((n) => take(r.name, n)).some(Boolean);
        if (!moved && (step !== last || out.status === "completed")) take(r.name, GRAPH_END);
      }
    }
  }
  for (const [name, n] of nodes) {
    n.runs.sort((a, b) => a.start_ms - b.start_ms);
    n.steps = [...new Set(n.runs.map((r) => r.metadata && r.metadata.step).filter(Number.isInteger))].sort((a, b) => a - b);
    if (n.runs.some((r) => r.error)) n.status = "failed";
    else if (paused.has(name) || n.runs.some((r) => isInterruptOutput(r.outputs))) n.status = "paused";
    else if (n.runs.length) n.status = "ran";
    const sub = shape.nodes.get(name).sub;
    if (sub) {
      const inner = n.runs.flatMap((r) => (kids.get(r.id) || []).filter((c) => c.kind === "graph" && !(c.metadata && c.metadata.graph)));
      n.sub = graphProgress(sub, inner, kids);
    }
  }
  return { nodes, taken };
}

/** The second line of a node: when it ran, or why it did not. */
function graphNodeNote(n) {
  if (!n.runs.length) return n.status === "paused" ? "paused before" : "not run";
  const steps = n.steps.length > 4 ? n.steps.slice(0, 3).join(", ") + ", … " + n.steps[n.steps.length - 1] : n.steps.join(", ");
  const parts = [steps ? "step " + steps : null, n.runs.length > 1 ? `${n.runs.length} runs` : null];
  return [n.status === "failed" ? "failed" : n.status === "paused" ? "interrupted" : null, ...parts].filter(Boolean).join(" · ") || "ran";
}

// ---------- layout ----------

function graphLabel(name) {
  const chars = [...name];
  return chars.length > 28 ? chars.slice(0, 27).join("") + "…" : name || "(empty)";
}
function graphTextWidth(s, unit) {
  let w = 0;
  for (const c of s) w += c.codePointAt(0) > 0x2e80 ? unit * 1.8 : unit;
  return w;
}

/**
 * Layered top-down layout: rank by longest path (loops point back up), order
 * each layer by its neighbours, then align. Edges that cross layers get a bend
 * in each one, so they go around nodes instead of through them.
 */
function graphLayout(shape, progress) {
  const S = GRAPH_SIZE;
  const items = new Map();
  const add = (id, w, ht, extra) => items.set(id, { id, w, h: ht, boxW: w, rank: 1, up: [], down: [], ...extra });
  const touches = (end) => shape.edges.some((e) => e.from === end || e.to === end);
  if (touches(GRAPH_START)) add(GRAPH_START, 64, S.pillH, { rank: 0 });
  for (const [name, node] of shape.nodes) {
    const state = progress.nodes.get(name);
    const text = Math.max(graphTextWidth(graphLabel(name), 8) + 16, graphTextWidth(graphNodeNote(state), 6.2));
    const inner = node.sub ? graphLayout(node.sub, state.sub) : null;
    const w = Math.max(84, text + 24, inner ? inner.w + 2 * S.pad : 0);
    add(name, w, inner ? inner.h + S.head + S.pad : S.nodeH, { inner });
  }
  if (touches(GRAPH_END)) add(GRAPH_END, 64, S.pillH);

  // Loops: an edge to a node still on the DFS stack is laid out reversed.
  const mark = new Map();
  const post = [];
  const back = new Set();
  const visit = (id) => {
    mark.set(id, 1);
    for (const e of (shape.out.get(id) || new Map()).values()) {
      if (e.to === id) continue;
      if (mark.get(e.to) === 1) back.add(e);
      else if (!mark.has(e.to)) visit(e.to);
    }
    mark.set(id, 2);
    post.push(id);
  };
  for (const id of items.keys()) if (!mark.has(id)) visit(id);

  const links = [];
  const loops = [];
  for (const e of shape.edges) {
    if (e.from === e.to) {
      loops.push(e);
      const it = items.get(e.from);
      it.w = it.boxW + 2 * S.loop;
    } else links.push(back.has(e) ? { edge: e, a: e.to, b: e.from, flip: true } : { edge: e, a: e.from, b: e.to, flip: false });
  }
  const below = new Map();
  for (const l of links) below.set(l.a, [...(below.get(l.a) || []), l.b]);
  for (const id of post.reverse()) {
    for (const b of below.get(id) || []) items.get(b).rank = Math.max(items.get(b).rank, items.get(id).rank + 1);
  }
  const depth = Math.max(0, ...[...items.values()].map((i) => i.rank));
  if (items.has(GRAPH_END)) items.get(GRAPH_END).rank = depth;

  const layers = Array.from({ length: depth + 1 }, () => []);
  for (const it of items.values()) layers[it.rank].push(it);
  let bends = 0;
  for (const l of links) {
    l.chain = [items.get(l.a)];
    const end = items.get(l.b);
    for (let r = l.chain[0].rank + 1; r < end.rank; r++) {
      if (++bends > GRAPH_LIMITS.bends) throw new Error("The graph has too many long edges to draw.");
      const bend = { bend: true, w: 12, h: 0, rank: r, up: [], down: [] };
      layers[r].push(bend);
      l.chain.push(bend);
    }
    l.chain.push(end);
    for (let i = 1; i < l.chain.length; i++) {
      l.chain[i - 1].down.push(l.chain[i]);
      l.chain[i].up.push(l.chain[i - 1]);
    }
  }

  const mean = (list, key, other) => (list.length ? list.reduce((s, i) => s + i[key], 0) / list.length : other);
  const sweep = (fn) => {
    for (let i = 0; i < 4; i++) {
      layers.forEach((l) => fn(l, "up"));
      [...layers].reverse().forEach((l) => fn(l, "down"));
    }
  };
  const index = (l) => l.forEach((it, i) => { it.pos = i; });
  layers.forEach(index);
  sweep((l, side) => {
    l.forEach((it) => { it.want = mean(it[side], "pos", it.pos); });
    l.sort((a, b) => a.want - b.want);
    index(l);
  });

  // Centers: the average of the left-most and right-most placements that keep
  // the gaps, which keeps them too.
  const gap = (a, b) => (a.w + b.w) / 2 + S.gapX;
  const place = (l) => {
    const left = [];
    const right = [];
    l.forEach((it, i) => { left[i] = i ? Math.max(it.want, left[i - 1] + gap(l[i - 1], it)) : it.want; });
    for (let i = l.length - 1; i >= 0; i--) right[i] = i < l.length - 1 ? Math.min(l[i].want, right[i + 1] - gap(l[i], l[i + 1])) : l[i].want;
    l.forEach((it, i) => { it.x = (left[i] + right[i]) / 2; });
  };
  layers.forEach((l) => { l.forEach((it) => { it.want = 0; }); place(l); });
  sweep((l, side) => { l.forEach((it) => { it.want = mean(it[side], "x", it.x); }); place(l); });

  const all = layers.flat();
  const minX = Math.min(0, ...all.map((i) => i.x - i.w / 2));
  const width = Math.max(1, ...all.map((i) => i.x + i.w / 2 - minX));
  let y = 0;
  const bands = layers.map((l) => {
    const band = { top: y, bottom: y + Math.max(0, ...l.map((i) => i.h)) };
    for (const it of l) {
      it.x -= minX;
      it.y = (band.top + band.bottom - it.h) / 2;
    }
    if (l.length) y = band.bottom + S.gapY;
    return band;
  });

  // Spread the edges of a node along its side, in the order of their far ends.
  const ports = (key, at, far) => {
    const groups = new Map();
    links.forEach((l) => groups.set(at(l), [...(groups.get(at(l)) || []), l]));
    for (const [it, ls] of groups) {
      ls.sort((a, b) => far(a).x - far(b).x);
      const room = Math.min(it.boxW * 0.6, (ls.length - 1) * 22);
      ls.forEach((l, i) => { l[key] = it.x + (ls.length > 1 ? (i / (ls.length - 1) - 0.5) * room : 0); });
    }
  };
  ports("x1", (l) => l.chain[0], (l) => l.chain[1]);
  ports("x2", (l) => l.chain[l.chain.length - 1], (l) => l.chain[l.chain.length - 2]);

  const edges = links.map((l) => {
    const first = l.chain[0];
    const end = l.chain[l.chain.length - 1];
    const pts = [[l.x1, first.y + first.h], [l.x1, bands[first.rank].bottom]];
    for (const b of l.chain.slice(1, -1)) pts.push([b.x, bands[b.rank].top], [b.x, bands[b.rank].bottom]);
    pts.push([l.x2, bands[end.rank].top], [l.x2, end.y]);
    if (l.flip) pts.reverse();
    // Pairs alternate: straight through a layer, curved between two layers.
    let d = `M${graphNum(pts[0])}`;
    for (let i = 1; i < pts.length; i++) {
      const [p, q] = [pts[i - 1], pts[i]];
      const mid = (p[1] + q[1]) / 2;
      // A zero-length last segment would leave the arrow without a direction.
      if (graphNum(p) !== graphNum(q)) d += i % 2 ? `L${graphNum(q)}` : `C${graphNum([p[0], mid])} ${graphNum([q[0], mid])} ${graphNum(q)}`;
    }
    return { edge: l.edge, d };
  });
  for (const e of loops) {
    const it = items.get(e.from);
    const x = it.x + it.boxW / 2;
    const [a, b] = [it.y + it.h * 0.3, it.y + it.h * 0.7];
    edges.push({ edge: e, d: `M${graphNum([x, a])}C${graphNum([x + S.loop, a - 6])} ${graphNum([x + S.loop, b + 6])} ${graphNum([x, b])}` });
  }
  return { w: width, h: Math.max(1, y - S.gapY), boxes: [...items.values()], edges };
}
const graphNum = (p) => p.map((v) => Math.round(v * 10) / 10).join(" ");

// ---------- drawing ----------

/** Creates an SVG element; same rules as `h`. */
function svgEl(tag, attrs, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  return append(el, children);
}

const GRAPH_ICONS = { failed: "✕ ", paused: "⏸ ", ran: "", idle: "" };
const GRAPH_EDGE_NOTES = { conditional: "conditional", send: "send (map step)", command: "goto" };

function graphDraw(shape, progress, layout, onPick, marks) {
  const paint = (list) => list.map(({ edge, d }) => {
    const hit = progress.taken.has(edge);
    return svgEl("path", {
      class: "gv-edge" + (edge.kind === "static" ? "" : " dashed") + (hit ? " taken" : ""),
      d, "marker-end": hit ? "url(#gv-arrow-taken)" : "url(#gv-arrow)",
    }, svgEl("title", {}, `${edge.from} → ${edge.to}` + (GRAPH_EDGE_NOTES[edge.kind] ? ` · ${GRAPH_EDGE_NOTES[edge.kind]}` : "") + (hit ? " · followed" : "")));
  });
  const boxes = layout.boxes.map((b) => {
    const x = b.x - b.boxW / 2;
    if (b.id === GRAPH_START || b.id === GRAPH_END) {
      return svgEl("g", { class: "gv-end" },
        svgEl("rect", { x, y: b.y, width: b.boxW, height: b.h, rx: b.h / 2 }),
        svgEl("text", { x: b.x, y: b.y + 17 }, b.id === GRAPH_START ? "START" : "END"));
    }
    const node = shape.nodes.get(b.id);
    const state = progress.nodes.get(b.id);
    const note = graphNodeNote(state);
    const pick = state.runs.length ? () => onPick(state.runs) : null;
    const el = svgEl("g", {
      class: `gv-node ${state.status}` + (node.sub ? " sub" : "") + (pick ? " click" : ""),
      ...(pick ? {
        role: "button", tabindex: "0", "aria-label": `${node.name}, ${note}. Show its runs`,
        onclick: pick,
        onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } },
      } : {}),
    },
      svgEl("title", {}, [node.name, note, ...node.notes].join(" · ")),
      svgEl("rect", { x, y: b.y, width: b.boxW, height: b.h, rx: node.kind === "command" ? 16 : 7 }),
      svgEl("text", { x: b.x, y: b.y + 18 }, GRAPH_ICONS[state.status] + graphLabel(node.name)),
      svgEl("text", { class: "gv-note", x: b.x, y: b.y + 33 }, note));
    state.runs.forEach((r) => marks.set(r.id, el));
    if (!node.sub) return el;
    // The inner graph is a sibling of its frame: its nodes are buttons too.
    return [el, svgEl("g", { transform: `translate(${graphNum([b.x - b.inner.w / 2, b.y + GRAPH_SIZE.head])})` },
      graphDraw(node.sub, state.sub, b.inner, onPick, marks))];
  });
  // Followed edges go last, on top of the others.
  const last = (e) => progress.taken.has(e.edge);
  return [boxes, paint(layout.edges.filter((e) => !last(e))), paint(layout.edges.filter(last))];
}

/**
 * The graph card of the trace page, or null when the trace has no graph.
 * `onPick(runs)` is called with the runs of a clicked node. `sync(run ids)`
 * marks the node of the first id that belongs to one.
 */
function graphCard(runs, kids, onPick) {
  const graphs = graphRuns(runs);
  if (!graphs.length) return null;
  const box = h("div", { class: "gv-scroll" });
  let marks = new Map();
  let ids = [];
  const sync = (path) => {
    ids = path;
    const hit = ids.find((id) => marks.has(id));
    for (const el of new Set(marks.values())) el.classList.toggle("selected", hit !== undefined && marks.get(hit) === el);
  };
  const draw = (run) => {
    marks = new Map();
    try {
      const shape = graphShape(run.metadata.graph);
      const progress = graphProgress(shape, [run], kids);
      const layout = graphLayout(shape, progress);
      const m = 8;
      const arrow = (id) => svgEl("marker", { id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 8, markerHeight: 8, markerUnits: "userSpaceOnUse", orient: "auto" },
        svgEl("path", { d: "M0 0L8 4L0 8z" }));
      const [w, ht] = [Math.ceil(layout.w + 2 * m), Math.ceil(layout.h + 2 * m)];
      box.replaceChildren(svgEl("svg", { class: "gv", width: w, height: ht, viewBox: `${-m} ${-m} ${w} ${ht}`, role: "group", "aria-label": "Graph of this trace" },
        svgEl("defs", {}, arrow("gv-arrow"), arrow("gv-arrow-taken")),
        graphDraw(shape, progress, layout, onPick, marks)));
    } catch (e) {
      box.replaceChildren(h("div", { class: "muted small" }, String(e.message || e)));
    }
    sync(ids);
  };
  const picker = graphs.length > 1
    ? h("select", { "aria-label": "Graph run", onchange: (ev) => draw(graphs[Number(ev.target.value)]) },
      graphs.map((g, i) => h("option", { value: i }, `${g.name} · ${fmt.short(g.id)}`)))
    : null;
  draw(graphs[0]);
  const key = (cls, text) => h("span", {}, h("i", { class: "gv-key " + cls }), text);
  const el = h("details", { class: "card gv-card", open: true },
    h("summary", {}, "Graph"),
    h("div", { class: "gv-bar small muted" }, picker,
      key("ran", "ran"), key("paused", "⏸ interrupted"), key("failed", "✕ failed"), key("idle", "not run"), key("path", "path followed"),
      h("span", {}, "Click a node to show its runs.")),
    box);
  return { el, sync };
}
