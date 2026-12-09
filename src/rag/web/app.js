// VersionCite page. Every piece of text from the server (answers, titles, file names)
// is inserted with textContent, never as HTML: answers quote documents, and uploaded
// documents are untrusted.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { collection: "docs", info: null };

const EXAMPLES = [
  "Is in-place pod resize GA in 1.35?",
  "What's the default grace period for pod termination?",
  "Is DRA stable or beta in 1.34?",
  "What is the Pod security policy in 1.20?",
];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) node.append(child);
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch { /* no JSON body */ }
  if (!response.ok) {
    const detail = body && body.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return body;
}

// Hugo heading ids ("Pod termination {#pod-termination}") are noise in a section path.
const cleanSection = (s) => (s || "").replace(/\s*\{#[^}]*\}/g, "");

// "**bold**", "`code`" and "[1]" / "[1, 3]" citations, as DOM nodes.
function inline(text, parent) {
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+(?:\s*,\s*\d+)*\])/g;
  let last = 0;
  for (const m of text.matchAll(re)) {
    parent.append(text.slice(last, m.index));
    const token = m[0];
    if (token.startsWith("**")) parent.append(el("strong", {}, token.slice(2, -2)));
    else if (token.startsWith("`")) parent.append(el("code", {}, token.slice(1, -1)));
    else {
      for (const n of token.slice(1, -1).split(",").map((x) => x.trim())) {
        parent.append(el("a", { class: "cite", href: `#source-${n}`, title: `Source ${n}` }, n));
      }
    }
    last = m.index + token.length;
  }
  parent.append(text.slice(last));
}

function renderAnswer(text, container) {
  container.replaceChildren();
  for (const block of text.split(/\n\s*\n/)) {
    const lines = block.split("\n").filter((l) => l.trim());
    if (!lines.length) continue;
    if (lines.every((l) => /^\s*[-*]\s+/.test(l))) {
      const ul = el("ul");
      for (const l of lines) { const li = el("li"); inline(l.replace(/^\s*[-*]\s+/, ""), li); ul.append(li); }
      container.append(ul);
    } else {
      const p = el("p");
      inline(lines.join(" "), p);
      container.append(p);
    }
  }
}

function sourceItem(s, collection) {
  const li = el("li", { id: `source-${s.number}`, class: s.cited ? "cited" : "" });
  li.append(el("span", { class: "num" }, `[${s.number}]`));
  li.append(el("span", { class: "badge" }, collection === "docs" ? `v${s.version}` : s.version));
  li.append(el("strong", {}, s.title));
  const section = cleanSection(s.section);
  if (section) li.append(el("span", { class: "section" }, ` › ${section}`));
  if (/^https:\/\//.test(s.url)) {
    li.append(el("br"), el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer" }, s.url));
  } else if (s.url.startsWith("upload:")) {
    li.append(el("br"), el("span", { class: "section" }, s.url.slice("upload:".length)));
  }
  return li;
}

const STATUS_TEXT = {
  answered: "Answered from the sources below.",
  not_covered: "",
  version_not_indexed: "",
};

function showResult(r) {
  $("result").hidden = false;
  const status = $("status");
  status.className = `status ${r.status}`;
  status.textContent = r.message || STATUS_TEXT[r.status] || "";
  if (r.status === "answered") renderAnswer(r.answer, $("answer"));
  else $("answer").replaceChildren();

  const parts = [];
  if (r.searched.length) parts.push(`Searched: ${r.searched.join(", ")}`);
  parts.push(`${(r.latency_ms / 1000).toFixed(1)} s`);
  if (r.cost && state.info.cost_unit) parts.push(`${state.info.cost_unit}${r.cost.toFixed(3)}`);
  parts.push(r.model);
  $("meta").textContent = parts.join(" · ");

  const sources = $("sources");
  sources.replaceChildren(...r.sources.map((s) => sourceItem(s, state.collection)));
  $("sources-title").hidden = r.sources.length === 0;
  $("sources-title").textContent = r.status === "not_covered" ? "Closest pages searched" : "Sources";
}

function showError(message) {
  $("result").hidden = false;
  $("status").className = "status error";
  $("status").textContent = message;
  $("answer").replaceChildren();
  $("meta").textContent = "";
  $("sources").replaceChildren();
  $("sources-title").hidden = true;
}

function fillVersions() {
  const select = $("version");
  const info = state.info;
  const options = state.collection === "docs"
    ? [["", "Auto (from the question)"], ...info.docs.versions.slice().reverse().map((v) => [v, `v${v}`])]
    : [["", "All versions"], ...Object.keys(info.uploads).map((v) => [v, v])];
  select.replaceChildren(...options.map(([value, text]) => el("option", { value }, text)));
}

function fillLibrary() {
  const lib = $("library");
  lib.replaceChildren();
  const labels = Object.entries(state.info.uploads);
  if (!labels.length) {
    lib.append(el("p", { class: "hint" }, "No documents uploaded yet."));
    return;
  }
  for (const [label, docs] of labels) {
    const box = el("div", { class: "library-label" });
    const del = el("button", { class: "link-btn", type: "button" }, "Delete version");
    del.addEventListener("click", () => removeUploads(label));
    box.append(el("header", {}, el("strong", {}, label), del));
    const ul = el("ul");
    for (const [doc, chunks] of Object.entries(docs)) {
      const rm = el("button", { class: "link-btn", type: "button" }, "remove");
      rm.addEventListener("click", () => removeUploads(label, doc));
      ul.append(el("li", {}, el("span", {}, `${doc} (${chunks} chunks)`), rm));
    }
    box.append(ul);
    lib.append(box);
  }
}

function fillExamples() {
  const box = $("examples");
  box.replaceChildren();
  if (state.collection !== "docs") return;
  for (const q of EXAMPLES) {
    const b = el("button", { type: "button" }, q);
    b.addEventListener("click", () => { $("question").value = q; $("ask-form").requestSubmit(); });
    box.append(b);
  }
}

async function refresh() {
  state.info = await api("/api/info");
  $("model").textContent = state.info.model;
  fillVersions();
  fillLibrary();
}

function setCollection(collection) {
  state.collection = collection;
  for (const tab of document.querySelectorAll(".tabs button")) {
    tab.setAttribute("aria-selected", String(tab.dataset.collection === collection));
  }
  $("upload-panel").hidden = collection !== "uploads";
  $("question").placeholder = collection === "docs"
    ? "Ask a question, e.g. Is in-place pod resize GA in 1.35?"
    : "Ask about your uploaded documents";
  $("result").hidden = true;
  fillVersions();
  fillExamples();
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const button = $("ask-btn");
  button.disabled = true;
  button.textContent = "Asking…";
  try {
    const r = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, collection: state.collection, version: $("version").value || null }),
    });
    showResult(r);
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "Ask";
  }
}

async function upload(event) {
  event.preventDefault();
  const files = $("files").files;
  if (!files.length) return;
  const form = new FormData();
  form.append("label", $("label").value.trim());
  for (const f of files) form.append("files", f);
  const button = $("upload-btn");
  const results = $("upload-results");
  button.disabled = true;
  button.textContent = "Indexing…";
  results.replaceChildren(el("li", {}, "Reading and indexing; the first upload also loads the embedding model."));
  try {
    const r = await api("/api/upload", { method: "POST", body: form });
    results.replaceChildren(...r.results.map((x) => x.error
      ? el("li", { class: "err" }, `${x.filename}: ${x.error}`)
      : el("li", {}, `${x.filename}: ${x.chunks} chunks under ${r.label}`)));
    $("files").value = "";
    await refresh();
  } catch (err) {
    results.replaceChildren(el("li", { class: "err" }, err.message));
  } finally {
    button.disabled = false;
    button.textContent = "Upload";
  }
}

async function removeUploads(label, doc) {
  const what = doc ? `${doc} from ${label}` : `every document under ${label}`;
  if (!confirm(`Remove ${what}?`)) return;
  const query = doc ? `?doc=${encodeURIComponent(doc)}` : "";
  try {
    await api(`/api/uploads/${encodeURIComponent(label)}${query}`, { method: "DELETE" });
    await refresh();
  } catch (err) {
    $("upload-results").replaceChildren(el("li", { class: "err" }, err.message));
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  for (const tab of document.querySelectorAll(".tabs button")) {
    tab.addEventListener("click", () => setCollection(tab.dataset.collection));
  }
  $("ask-form").addEventListener("submit", ask);
  $("upload-form").addEventListener("submit", upload);
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask-form").requestSubmit(); }
  });
  try {
    await refresh();
    setCollection("docs");
  } catch (err) {
    showError(`Could not reach the server: ${err.message}`);
  }
});
