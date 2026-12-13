// FabricaBio design workspace. Edits call /api/edit (never computes);
// only Run buttons call /api/execute.
"use strict";
const $ = (id) => document.getElementById(id);
const S = { state: null, selected: null, mode: "auto", color: "plddt", view: null,
            pickedRes: null, playing: false, poll: null, lastShownKey: null };

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
function toast(msg, ok) {
  const t = $("toast"); t.textContent = msg; t.className = "toast" + (ok ? " ok" : ""); t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), ok ? 2200 : 6000);
}
async function guarded(fn) { try { await fn(); } catch (e) { toast(e.message); } }

// ---------------------------------------------------------------- 3D viewer
const viewer = $3Dmol.createViewer($("viewport"), { backgroundColor: "#0f1317" });
viewer.setClickable({}, true, (atom) => pickResidue(atom.resi));

const plddtColor = (p) => p == null ? "#8b98a5" : p >= 90 ? "#0053d6" : p >= 70 ? "#65cbf3" : p >= 50 ? "#ffdb13" : "#ff7d45";
function ramp(t) { // 0 blue -> 0.5 white -> 1 red
  t = Math.max(0, Math.min(1, t));
  const a = [59, 111, 214], m = [232, 238, 242], b = [214, 69, 69];
  const [x, y, f] = t < 0.5 ? [a, m, t * 2] : [m, b, (t - 0.5) * 2];
  return "rgb(" + x.map((v, i) => Math.round(v + (y[i] - v) * f)).join(",") + ")";
}
function stripPdb(pdb) { return pdb.split("\n").filter((l) => /^(ATOM|HETATM|TER)/.test(l)).join("\n"); }

function render(payload) {
  // payload: {pdb, frames[], per_residue{plddt,rmsf}, mutated[], ddg?}
  viewer.stopAnimate(); S.playing = false; $("playBtn").textContent = "▶ Play";
  viewer.clear(); viewer.removeAllLabels();
  const frames = payload.frames || [];
  if (!payload.pdb && !frames.length) { viewer.render(); return; }
  if (frames.length > 1) {
    viewer.addModelsAsFrames(frames.map((f, i) => "MODEL " + (i + 1) + "\n" + stripPdb(f) + "\nENDMDL").join("\n"), "pdb");
  } else {
    viewer.addModel(frames[0] || payload.pdb, "pdb");
  }
  const atoms = viewer.selectedAtoms({});
  const minResi = Math.min(...atoms.map((a) => a.resi));
  const caOnly = atoms.every((a) => a.atom === "CA");
  const pr = payload.per_residue || {};
  const mutated = new Set(payload.mutated || []);
  let colorOf, legend;
  const rmsf = pr.rmsf;
  if (S.color === "rmsf" && rmsf) {
    const lo = Math.min(...rmsf), hi = Math.max(...rmsf);
    colorOf = (a) => ramp((rmsf[a.resi - minResi] - lo) / ((hi - lo) || 1));
    legend = '<div>RMSF (Å)</div><div class="bar"></div><div class="mono">' + lo.toFixed(2) + " … " + hi.toFixed(2) + "</div>";
  } else if (S.color === "mutations" || (S.color === "rmsf" && !rmsf) || !pr.plddt) {
    colorOf = (a) => (mutated.has(a.resi) ? "#d65fd6" : "#7d8a96");
    legend = '<div><span class="sw" style="background:#d65fd6"></span>mutated</div><div><span class="sw" style="background:#7d8a96"></span>unchanged</div>' +
      (S.color === "rmsf" ? '<div class="muted">no RMSF yet — run MD</div>' : !pr.plddt && S.color === "plddt" ? '<div class="muted">no confidence (placeholder)</div>' : "");
  } else {
    const p = pr.plddt;
    colorOf = (a) => plddtColor(p[a.resi - minResi]);
    legend = '<div>pLDDT (confidence)</div>' + [["#0053d6", "> 90"], ["#65cbf3", "70–90"], ["#ffdb13", "50–70"], ["#ff7d45", "< 50"]]
      .map(([c, t]) => '<div><span class="sw" style="background:' + c + '"></span>' + t + "</div>").join("");
  }
  if (payload.ddg) {
    const d = payload.ddg;
    legend += '<div style="margin-top:4px">ΔΔG ' + (d.ddg > 0 ? "destabilizing" : "stabilizing") + ": " + d.ddg.toFixed(2) + " ± " + d.sigma.toFixed(2) + "</div>";
  }
  $("legend").innerHTML = legend;
  if (caOnly) {
    viewer.setStyle({}, { sphere: { radius: 1.0, colorfunc: colorOf } });
    if (mutated.size) viewer.setStyle({ resi: [...mutated] }, { sphere: { radius: 1.6, color: "#d65fd6" } });
  } else {
    viewer.setStyle({}, { cartoon: { colorfunc: colorOf, thickness: 0.4 } });
    if (mutated.size) {
      const mutColor = payload.ddg ? (payload.ddg.ddg > 0 ? "#ff5a5a" : "#4f8cff") : "#d65fd6";
      viewer.addStyle({ resi: [...mutated], not: { atom: ["N", "C", "O"] } }, { stick: { radius: 0.28, color: mutColor } });
    }
  }
  for (const r of mutated) {
    const ca = atoms.find((a) => a.resi === r && a.atom === "CA");
    if (ca) viewer.addLabel(ca.resn + r, { position: ca, fontSize: 11, backgroundColor: "#2a1a2a", backgroundOpacity: 0.8, fontColor: "#f3c6f3" });
  }
  if (S.pickedRes != null) viewer.addStyle({ resi: S.pickedRes }, { sphere: { radius: 0.5, color: "#3fc1b0" } });
  const n = viewer.getNumFrames ? viewer.getNumFrames() : frames.length;
  $("frameSlider").max = Math.max(0, n - 1); $("frameSlider").value = 0;
  $("frameSlider").disabled = $("playBtn").disabled = n < 2;
  $("frameLabel").textContent = n > 1 ? "snapshot 1 / " + n : "no trajectory — run MD to animate";
  viewer.zoomTo(); viewer.render();
}

$("playBtn").onclick = () => {
  if (S.playing) { viewer.stopAnimate(); S.playing = false; $("playBtn").textContent = "▶ Play"; return; }
  viewer.animate({ loop: "forward", interval: 350 }); S.playing = true; $("playBtn").textContent = "❚❚ Pause";
};
$("frameSlider").oninput = async (e) => {
  viewer.stopAnimate(); S.playing = false; $("playBtn").textContent = "▶ Play";
  const i = +e.target.value; await viewer.setFrame(i); viewer.render();
  $("frameLabel").textContent = "snapshot " + (i + 1) + " / " + (+e.target.max + 1);
};

// ---------------------------------------------------------------- what to show
async function refreshView(force) {
  const st = S.state; if (!st) return;
  const sel = S.selected && st.nodes.find((n) => n.name === S.selected);
  const showResult = S.mode === "auto" && sel && (sel.status === "computed" || sel.status === "cached") &&
    ["structure", "mutant_structure", "md", "stability"].includes(sel.kind);
  const key = (showResult ? "node:" + sel.name + ":" + sel.key : "preview:" + st.revision + ":" + (sel ? sel.variant : "")) + ":" + S.color + ":" + S.pickedRes;
  if (!force && key === S.lastShownKey) return;
  S.lastShownKey = key;
  const banner = $("banner");
  if (showResult) {
    const v = await api("/api/node?name=" + encodeURIComponent(sel.name));
    S.view = v;
    render({ pdb: v.pdb, frames: v.frames, per_residue: v.per_residue, mutated: v.mutated, ddg: v.stability });
    banner.className = "banner result";
    banner.textContent = "Result · " + v.name + " · " + (v.summary || "") + " · uncertainty " + fmtU(v.uncertainty) + " · " + v.fidelity + (v.status === "cached" ? " (from cache)" : "");
    $("crumb").textContent = v.name;
  } else {
    const p = await api("/api/preview");
    const variant = sel && sel.variant;
    const mutated = variant ? p.variants[variant] || [] : [].concat(...Object.values(p.variants));
    render({ pdb: p.pdb, per_residue: { plddt: p.plddt }, mutated });
    banner.className = "banner preview";
    const why = sel && S.mode === "auto" ? sel.name + " is " + sel.status.replace("_", " ") + " — " : "";
    banner.textContent = "Preview (no physics) · " + why + ({ computed: "computed target structure", "stored-prediction": "stored prediction", placeholder: "placeholder geometry" }[p.source] || p.source) +
      " with mutation markers" + (variant ? " for " + variant : " (all variants)") + (p.note ? " · " + p.note : "");
    $("crumb").textContent = p.target + (variant ? " / " + variant : "");
  }
  renderSeq();
}
const fmtU = (u) => (u == null ? "–" : u.toFixed(2));

// ---------------------------------------------------------------- panels
const KIND = { sequence: "seq", mutation: "edit", structure: "fold", mutant_structure: "rebuild", md: "md", stability: "ΔΔG" };
const STATUS_TEXT = { computed: "computed", cached: "cached", stale: "stale", not_computed: "not computed", error: "error", blocked: "blocked" };

function renderTree() {
  const st = S.state, run = st.run, tree = $("tree");
  const groups = [];
  for (const n of st.nodes) { let g = groups.find((x) => x.name === n.group); if (!g) groups.push((g = { name: n.group, nodes: [] })); g.nodes.push(n); }
  tree.innerHTML = "";
  for (const g of groups) {
    const head = document.createElement("div"); head.className = "group";
    head.innerHTML = "<span>" + (g.name === st.document.target.name ? "Target · " : "Variant · ") + esc(g.name) + "</span>";
    tree.appendChild(head);
    for (const n of g.nodes) {
      const el = document.createElement("div");
      el.className = "node" + (n.name === S.selected ? " sel" : "");
      const status = run.current === n.name ? "running" : n.status;
      el.innerHTML = '<div class="top"><span class="kind">' + KIND[n.kind] + '</span><span class="lbl">' + esc(n.label) +
        '</span><span class="chip ' + status + '">' + (status === "running" ? "computing…" : STATUS_TEXT[status]) + "</span></div>" +
        (n.summary ? '<div class="sum">' + esc(n.summary) + " · u=" + fmtU(n.uncertainty) + "</div>" : "") +
        (n.error ? '<div class="err">' + esc(n.error.slice(0, 160)) + "</div>" : "");
      el.onclick = () => select(n.name);
      tree.appendChild(el);
    }
  }
  const counts = st.nodes.reduce((a, n) => ((a[n.status] = (a[n.status] || 0) + 1), a), {});
  $("treeCount").textContent = st.nodes.length + " nodes · " + ((counts.computed || 0) + (counts.cached || 0)) + " up to date";
}

function renderHistory() {
  $("history").innerHTML = S.state.history.map((h) => '<li class="' + (h.current ? "current" : h.undone ? "undone" : "") + '">' + esc(h.label) + "</li>").join("");
  $("undoBtn").disabled = S.state.history[0].current;
  $("redoBtn").disabled = S.state.history[S.state.history.length - 1].current;
}

function renderForms() {
  const d = S.state.document;
  if (document.activeElement !== $("designName")) $("designName").value = d.name;
  if (!$("tSeq").matches(":focus")) { $("tName").value = d.target.name; $("tMol").value = d.target.molecule; $("tSeq").value = d.target.sequence; }
  for (const el of document.querySelectorAll("#analysisForm [data-sec]")) {
    const v = d[el.dataset.sec][el.dataset.k];
    if (el.type === "checkbox") el.checked = !!v; else el.value = v == null ? "" : v;
  }
  const fs = $("fileSelect");
  fs.innerHTML = S.state.designs.map((f) => "<option" + (f === S.state.file ? " selected" : "") + ">" + esc(f) + "</option>").join("");
  $("fileState").textContent = S.state.dirty_file ? "● unsaved" : "saved";
  const sel = S.selected && S.state.nodes.find((n) => n.name === S.selected);
  const variant = sel && sel.variant && d.variants.find((v) => v.name === sel.variant);
  $("vUpdate").disabled = $("vRemove").disabled = !variant;
  if (variant && S._formVariant !== variant.name) { $("vName").value = variant.name; $("vMuts").value = variant.mutations.join(", "); }
  S._formVariant = variant ? variant.name : null;
}

async function renderNodeCard() {
  const card = $("nodeCard");
  const sel = S.selected && S.state.nodes.find((n) => n.name === S.selected);
  if (!sel) { card.className = "pad muted"; card.textContent = "Select a node in the feature tree."; return; }
  card.className = "pad";
  let html = '<div class="kv"><span class="k">node</span><span class="mono">' + esc(sel.name) + '</span><span class="k">status</span><span><span class="chip ' + sel.status + '">' + STATUS_TEXT[sel.status] +
    '</span></span><span class="k">key</span><span class="mono small">' + sel.key + "</span>";
  if (sel.fidelity) html += '<span class="k">fidelity</span><span>' + esc(sel.fidelity) + '</span><span class="k">uncertainty</span><span>' + fmtU(sel.uncertainty) + " (0 exact … 1 none)</span>";
  html += "</div>";
  if (sel.status === "computed" || sel.status === "cached") {
    const v = await api("/api/node?name=" + encodeURIComponent(sel.name));
    if (v.stability) {
      const s = v.stability;
      html += '<div class="big" style="margin-top:8px">ΔΔG ' + (s.ddg > 0 ? "+" : "") + s.ddg.toFixed(2) + " ± " + s.sigma.toFixed(2) + "</div>" +
        '<div class="muted small">' + (s.calibrated ? "kcal/mol" : "raw units (uncalibrated)") + " · 95%: " + s.interval_95.map((x) => x.toFixed(2)).join(" to ") + " · positive = destabilizing</div>" +
        '<div class="muted small">sampling σ ' + s.sampling_sigma + " · model σ " + (s.model_sigma ?? "unknown") + " · " + esc(s.estimator) + "</div>" +
        (s.warning ? '<div class="warn">⚠ ' + esc(s.warning) + "</div>" : "");
    } else if (v.summary) html += '<div style="margin-top:8px" class="mono">' + esc(v.summary) + "</div>";
    if (v.series) html += spark(v.series.time_ps, v.series.rmsd, "RMSD (Å) vs time (ps)");
    if (v.meta && v.meta.note) html += '<div class="muted small" style="margin-top:6px">' + esc(v.meta.note) + "</div>";
    if (v.meta && v.meta.run && v.meta.run.fake) html += '<div class="warn">⚠ fake backend: demo output, not physics</div>';
    if (v.meta && v.meta.estimate && v.meta.estimate.fake) html += '<div class="warn">⚠ fake estimator: demo output, not a prediction</div>';
  } else if (sel.error) {
    html += '<div class="errtxt" style="margin-top:8px">' + esc(sel.error) + "</div>";
  } else {
    html += '<div class="muted" style="margin-top:8px">' + (sel.status === "stale" ? "An edit changed this node's inputs or settings; its old result no longer applies." : "Not computed yet.") +
      " Press <b>Run selected</b> to compute it (and only what it needs).</div>";
  }
  card.innerHTML = html;
}

function spark(xs, ys, label) {
  if (!ys || ys.length < 2) return "";
  const lo = Math.min(...ys), hi = Math.max(...ys), w = 300, h = 40;
  const pts = ys.map((y, i) => ((i / (ys.length - 1)) * w).toFixed(1) + "," + (h - ((y - lo) / ((hi - lo) || 1)) * h).toFixed(1)).join(" ");
  return '<div class="muted small" style="margin-top:8px">' + label + " · " + lo.toFixed(2) + "–" + hi.toFixed(2) + ' Å</div><svg class="spark" viewBox="0 -3 300 46" preserveAspectRatio="none"><polyline fill="none" stroke="#3fc1b0" stroke-width="1.5" points="' + pts + '"/></svg>';
}

function renderSeq() {
  const d = S.state.document, seq = d.target.sequence;
  const sel = S.selected && S.state.nodes.find((n) => n.name === S.selected);
  const variants = sel && sel.variant ? d.variants.filter((v) => v.name === sel.variant) : d.variants;
  const mut = new Map();
  for (const v of variants) for (const m of v.mutations) mut.set(+m.slice(1, -1), m);
  $("seqstrip").innerHTML = [...seq].map((c, i) => {
    const n = i + 1, m = mut.get(n);
    return '<span class="res' + (m ? " mut" : "") + (n === S.pickedRes ? " pick" : "") + (n % 10 === 0 || n === 1 ? " tick" : "") + '" data-n="' + n + '" title="' + c + n + (m ? " → " + m : "") + '">' + (m ? m.slice(-1) : c) + "</span>";
  }).join("");
}
$("seqstrip").onclick = (e) => { const n = e.target.dataset && e.target.dataset.n; if (n) pickResidue(+n); };

function pickResidue(n) {
  S.pickedRes = n;
  const wt = S.state.document.target.sequence[n - 1];
  const cur = $("vMuts").value.trim();
  const draft = wt + n;
  if (!cur.includes(draft)) $("vMuts").value = (cur ? cur + ", " : "") + draft;
  $("vMuts").focus();
  toast("Residue " + wt + n + " picked — type the new residue after " + draft + " in Mutations, then Add or Update.", true);
  refreshView(true);
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---------------------------------------------------------------- state + actions
function applyState(st) {
  S.state = st;
  if (S.selected && !st.nodes.find((n) => n.name === S.selected)) S.selected = null;
  renderTree(); renderHistory(); renderForms(); renderNodeCard(); refreshView();
  const run = st.run, pill = $("runPill");
  const failed = Object.keys(run.failed || {}).length;
  pill.className = "pill " + (run.running ? "running" : run.finished ? (failed ? "failed" : "done") : "idle");
  pill.textContent = run.running ? "running " + (run.current || "") : run.finished ? (failed ? failed + " failed" : "done · " + run.computed.length + " computed, " + run.reused.length + " reused") : "idle — nothing computed this session";
  $("cancelBtn").hidden = !run.running;
  $("runAllBtn").disabled = $("runSelBtn").disabled = run.running;
  if (!S.selected) $("runSelBtn").disabled = true;
  $("log").textContent = (run.log || []).join("\n");
  $("log").scrollTop = 1e9;
  if (run.running && !S.poll) S.poll = setInterval(async () => { const s = await api("/api/state"); applyState(s); }, 1000);
  if (!run.running && S.poll) { clearInterval(S.poll); S.poll = null; }
}
async function load() { applyState(await api("/api/state")); }
function select(name) { S.selected = name; S.lastShownKey = null; S._formVariant = null; applyState(S.state); }
const edit = (op) => guarded(async () => { const r = await api("/api/edit", op); toast(r.label, true); applyState(r.state); });

$("runAllBtn").onclick = () => guarded(async () => applyState((await api("/api/execute", {})).state));
$("runSelBtn").onclick = () => guarded(async () => applyState((await api("/api/execute", { targets: [S.selected] })).state));
$("cancelBtn").onclick = () => guarded(() => api("/api/cancel", {}));
$("undoBtn").onclick = () => guarded(async () => applyState((await api("/api/undo", {})).state));
$("redoBtn").onclick = () => guarded(async () => applyState((await api("/api/redo", {})).state));
$("saveBtn").onclick = () => guarded(async () => { const r = await api("/api/save", {}); toast("Saved " + r.file, true); applyState(r.state); });
$("fileSelect").onchange = (e) => guarded(async () => applyState((await api("/api/load", { file: e.target.value })).state));
$("designName").onchange = (e) => edit({ op: "set_name", name: e.target.value });
$("tApply").onclick = () => edit({ op: "set_target", name: $("tName").value, molecule: $("tMol").value, sequence: $("tSeq").value });
const muts = () => $("vMuts").value.split(/[\s,+]+/).filter(Boolean);
$("vAdd").onclick = () => edit({ op: "add_variant", name: $("vName").value || muts().join("_"), mutations: muts() });
$("vUpdate").onclick = () => { const v = S._formVariant; edit({ op: "update_variant", name: v, new_name: $("vName").value || v, mutations: muts() }); };
$("vRemove").onclick = () => edit({ op: "remove_variant", name: S._formVariant });
$("aApply").onclick = () => guarded(async () => {
  const d = S.state.document, ops = { structure: {}, md: {}, stability: {} };
  for (const el of document.querySelectorAll("#analysisForm [data-sec]")) {
    const v = el.type === "checkbox" ? el.checked : el.type === "number" ? Number(el.value) : el.value;
    if (d[el.dataset.sec][el.dataset.k] !== v) ops[el.dataset.sec][el.dataset.k] = v;
  }
  let st = null;
  for (const [sec, fields] of Object.entries(ops)) if (Object.keys(fields).length) st = (await api("/api/edit", { op: "set_" + sec, ...fields })).state;
  if (st) { applyState(st); toast("Analyses updated — affected nodes are now stale", true); } else toast("No changes", true);
});
for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => { document.querySelectorAll("[data-mode]").forEach((x) => x.classList.toggle("on", x === b)); S.mode = b.dataset.mode; refreshView(true); };
for (const b of document.querySelectorAll("[data-color]")) b.onclick = () => { document.querySelectorAll("[data-color]").forEach((x) => x.classList.toggle("on", x === b)); S.color = b.dataset.color; refreshView(true); };
document.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || /INPUT|TEXTAREA/.test(document.activeElement.tagName)) return;
  if (e.key === "z") { e.preventDefault(); $("undoBtn").click(); } else if (e.key === "y") { e.preventDefault(); $("redoBtn").click(); }
});
window.addEventListener("resize", () => { viewer.resize(); viewer.render(); });
load().then(() => {
  const q = new URLSearchParams(location.search); // deep links: ?select=T25A/md&color=rmsf
  if (q.get("color")) document.querySelector('[data-color="' + q.get("color") + '"]')?.click();
  if (q.get("select")) select(q.get("select"));
}).catch((e) => toast(e.message));
