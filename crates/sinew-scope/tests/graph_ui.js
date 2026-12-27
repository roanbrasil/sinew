// Renders the real trace page (the scripts served by sinew-scope) on a minimal
// DOM and checks the graph. Started by graph_ui.rs:
//   node graph_ui.js <server url> <{"scenario": "trace id"} JSON>
"use strict";
const assert = require("node:assert/strict");
const vm = require("node:vm");

const [url, idsJson] = process.argv.slice(2);
const ids = JSON.parse(idsJson);
const HOSTILE = `<img src=x onerror="alert(1)">'&`;

class Node {
  constructor(tag) { this.tag = tag; this.attrs = new Map(); this.children = []; this.on = {}; this.style = {}; this.text = null; }
  appendChild(c) { this.children.push(c); return c; }
  append(...cs) { cs.forEach((c) => this.appendChild(c instanceof Node ? c : textNode(String(c)))); }
  replaceChildren(...cs) { this.children = []; this.append(...cs); }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.get(k) ?? null; }
  removeAttribute(k) { this.attrs.delete(k); }
  addEventListener(k, f) { this.on[k] = f; }
  get className() { return this.getAttribute("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get classes() { return this.className.split(" ").filter(Boolean); }
  get classList() {
    return { toggle: (c, on) => { this.className = [...this.classes.filter((x) => x !== c), ...(on ? [c] : [])].join(" "); } };
  }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.children = [textNode(String(v))]; }
  // Markup from strings would bypass escaping: the page must never use it.
  set innerHTML(_) { throw new Error("innerHTML used"); }
  set outerHTML(_) { throw new Error("outerHTML used"); }
  insertAdjacentHTML() { throw new Error("insertAdjacentHTML used"); }
  all(test) { return [...(test(this) ? [this] : []), ...this.children.flatMap((c) => c.all(test))]; }
  byClass(...cs) { return this.all((n) => cs.every((c) => n.classes.includes(c))); }
  querySelector(sel) { return this.byClass(...sel.split(".").filter(Boolean))[0] || null; }
  scrollIntoView() { scrolledTo = this; }
}
let scrolledTo = null;
const textNode = (s) => { const n = new Node("#text"); n.text = s; return n; };

const byId = new Map();
const context = vm.createContext({
  Node, URLSearchParams, console, setTimeout,
  document: {
    createElement: (t) => new Node(t),
    createElementNS: (_, t) => new Node(t),
    createTextNode: textNode,
    documentElement: new Node("html"),
    getElementById: (id) => { if (!byId.has(id)) byId.set(id, new Node("div")); return byId.get(id); },
    querySelectorAll: () => [],
  },
  window: new Node("window"),
  location: { hash: "#/traces" },
  matchMedia: () => ({ matches: false }),
  fetch: (path, init) => fetch(url + path, init),
});

/** The label, note and element of every node drawn, by full name. */
function nodesOf(page) {
  return new Map(page.byClass("gv-node").map((el) => {
    const [title, , label, note] = el.children;
    return [title.textContent.split(" · ")[0], { el, label: label.textContent, note: note.textContent, status: el.classes[1] }];
  }));
}
const followed = (page) => page.byClass("gv-edge", "taken").map((e) => e.textContent.split(" · ")[0]).sort();
const selectedRow = (page) => page.byClass("tree-row", "selected").map((r) => r.byClass("name")[0].textContent);

async function main() {
  for (const file of ["pages.js", "app.js"]) {
    const res = await fetch(`${url}/${file}`);
    assert.equal(res.status, 200);
    vm.runInContext(await res.text(), context, { filename: file });
  }
  const open = (name) => context.tracePage(ids[name], new URLSearchParams());

  // A loop through a subgraph, with names that look like markup.
  {
    const page = await open("loop");
    const nodes = nodesOf(page);
    assert.deepEqual([...nodes].map(([k, n]) => [k, n.status, n.note]), [
      [HOSTILE, "ran", "step 0, 2 · 2 runs"],
      ["review", "ran", "step 1, 3 · 2 runs"],
      ["check", "ran", "step 0 · 2 runs"],
      ["fix", "ran", "step 1"],
      ["__proto__", "idle", "not run"],
    ]);
    assert.deepEqual(followed(page), [
      `${HOSTILE} → review`, `__start__ → ${HOSTILE}`, "__start__ → check", "check → __end__", "check → fix",
      "fix → __end__", "review → __end__", `review → ${HOSTILE}`,
    ].sort());
    assert.equal(page.byClass("gv-edge").length, followed(page).length + 2, "both edges of the unused node are drawn");
    // Arrows take their direction from the end of the line: it must have a length.
    for (const e of page.byClass("gv-edge")) assert.doesNotMatch(e.getAttribute("d"), /([\d.-]+ [\d.-]+)L\1$/);
    // The hostile name is text, and created no element.
    assert.equal(nodes.get(HOSTILE).label, context.graphLabel(HOSTILE));
    assert.equal(page.all((n) => n.tag === "img").length, 0);

    // The page opens on the root run, which belongs to no node.
    assert.deepEqual(selectedRow(page), ["graph"]);
    assert.equal(page.byClass("gv-node", "selected").length, 0);
    // A click goes to the first run, the next click to the second one.
    const { el } = nodes.get("review");
    const at = () => page.byClass("tree-row").findIndex((r) => r.classes.includes("selected"));
    el.on.click();
    const first = at();
    assert.deepEqual(selectedRow(page), ["review"]);
    assert.equal(page.byClass("tree-row", "picked").length, 2);
    assert.ok(scrolledTo.classes.includes("selected"));
    assert.deepEqual(page.byClass("gv-node", "selected"), [el]);
    el.on.click();
    assert.ok(at() > first);
    el.on.click();
    assert.equal(at(), first);
    // The keyboard works too, also inside the subgraph and in closed rows.
    const caret = page.byClass("tree-row")[0].byClass("caret")[0];
    caret.on.click({ stopPropagation() {} });
    assert.equal(page.byClass("tree-row").length, 1);
    nodes.get("fix").el.on.keydown({ key: "Enter", preventDefault() {} });
    assert.deepEqual(selectedRow(page), ["fix"]);
    assert.deepEqual(page.byClass("gv-node", "selected"), [nodes.get("fix").el]);
    assert.equal(nodes.get("__proto__").el.on.click, undefined, "nothing to show for a node that did not run");
  }

  // Paused at a breakpoint: the node has no run yet.
  {
    const page = await open("breakpoint");
    const send = nodesOf(page).get("send");
    assert.deepEqual([send.status, send.note, send.label], ["paused", "paused before", "⏸ send"]);
    assert.deepEqual(followed(page), ["__start__ → draft", "draft → send"]);
  }

  // `interrupt` inside one of two parallel nodes, then the resumed run.
  {
    const page = await open("interrupt");
    const nodes = nodesOf(page);
    assert.deepEqual([nodes.get("ask").status, nodes.get("ask").note], ["paused", "interrupted · step 1"]);
    assert.equal(nodes.get("look").status, "ran", "the finished sibling is not paused");
    assert.deepEqual(followed(page), ["__start__ → plan", "plan → ask", "plan → look"]);

    const resumed = await open("resumed");
    assert.equal(nodesOf(resumed).get("ask").status, "ran");
    assert.deepEqual(followed(resumed), ["ask → __end__"], "a resumed run did not come from START");
  }

  {
    const page = await open("failed");
    const nodes = nodesOf(page);
    assert.deepEqual([nodes.get("boom").status, nodes.get("boom").label], ["failed", "✕ boom"]);
    assert.equal(nodes.get("after").status, "idle");
    assert.deepEqual(followed(page), ["__start__ → ok", "ok → boom"]);
  }

  // Traces without a graph keep the page they had; bad shapes do not break it.
  assert.equal((await open("plain")).byClass("gv-card").length, 0);
  const odd = await open("odd");
  assert.deepEqual([...nodesOf(odd).keys()], ["a"]);
  const huge = await open("huge");
  assert.match(huge.byClass("gv-scroll")[0].textContent, /too large to draw/);
  assert.equal(huge.byClass("tree-row").length, 1);
}

main().then(() => process.exit(0), (e) => { console.error(e); process.exit(1); });
