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
viewer.setClickable({}, true, (atom, v, event) => { const e = event || {}; if (e.shiftKey || e.ctrlKey || e.metaKey) selectRegion(atom.resi, !!e.shiftKey); else pickResidue(atom.resi); });

const plddtColor = (p) => p == null ? "#8b98a5" : p >= 90 ? "#0053d6" : p >= 70 ? "#65cbf3" : p >= 50 ? "#ffdb13" : "#ff7d45";
function ramp(t) { // 0 blue -> 0.5 white -> 1 red
  if (t == null || !isFinite(t)) return "#4a535c";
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
    const finite = rmsf.filter((x) => x != null && isFinite(x));
    const lo = Math.min(...finite), hi = Math.max(...finite);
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
  const range = selectionResidues();
  if (range.length) viewer.addStyle({ resi: range }, { sphere: { radius: 0.45, color: "#ffb347" } });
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
    ["structure", "mutant_structure", "md", "stability", "md_region"].includes(sel.kind);
  const key = (showResult ? "node:" + sel.name + ":" + sel.key : "preview:" + st.revision + ":" + (sel ? sel.variant : "")) + ":" + S.color + ":" + S.pickedRes;
  if (!force && key === S.lastShownKey) return;
  S.lastShownKey = key;
  const banner = $("banner");
  if (showResult) {
    const v = await api("/api/node?name=" + encodeURIComponent(sel.name));
    S.view = v;
    const pr = Object.assign({}, v.per_residue || {});
    let regionNote = "";
    if (v.region) { // refined region: colour the region's RMSF, grey out the rest
      const vals = (pr.rmsf || []).map((x) => (x == null ? NaN : x));
      pr.rmsf = vals;
      S.color = S.color === "mutations" ? S.color : "rmsf";
      regionNote = " · refined residues " + v.region.start + "–" + v.region.end + (v.region.fake ? " · FAKE demo backend, no physics" : "") + " (others grey)";
    }
    render({ pdb: v.pdb, frames: v.frames, per_residue: pr, mutated: v.mutated, ddg: v.stability });
    banner.className = "banner result";
    banner.textContent = "Result · " + v.name + " · " + (v.summary || "") + " · uncertainty " + fmtU(v.uncertainty) + " · " + v.fidelity + (v.status === "cached" ? " (from cache)" : "") + regionNote;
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
const KIND = { genome: "genome", md_region: "refine", scale_cell: "scale", scale_tissue: "scale", scale_organism: "scale", sequence: "seq", mutation: "edit", structure: "fold", mutant_structure: "rebuild", md: "md", stability: "ΔΔG" };
const STATUS_TEXT = { not_modeled: "not modeled yet", computed: "computed", cached: "cached", stale: "stale", not_computed: "not computed", error: "error", blocked: "blocked" };

function renderTree() {
  const st = S.state, run = st.run, tree = $("tree");
  const groups = [];
  for (const n of st.nodes) { let g = groups.find((x) => x.name === n.group); if (!g) groups.push((g = { name: n.group, nodes: [] })); g.nodes.push(n); }
  tree.innerHTML = "";
  for (const g of groups) {
    const head = document.createElement("div"); head.className = "group";
    head.innerHTML = "<span>" + (g.name === "scales" ? "Scale levels · cell, tissue, organism" : (g.name === st.document.target.name ? "Target · " : "Variant · ") + esc(g.name)) + "</span>";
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
  } else if (sel.status === "not_modeled") {
    html += '<div class="muted" style="margin-top:8px">Not modeled yet. No model exists for this level, so Run skips it and no numbers are shown. Edit its context on the <b>Scale</b> tab.</div>';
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
    const inRange = S.region && n >= Math.min(S.region.a, S.region.b) && n <= Math.max(S.region.a, S.region.b);
    return '<span class="res' + (m ? " mut" : "") + (n === S.pickedRes ? " pick" : "") + (inRange ? " range" : "") + (n % 10 === 0 || n === 1 ? " tick" : "") + '" data-n="' + n + '" title="' + c + n + (m ? " → " + m : "") + '">' + (m ? m.slice(-1) : c) + "</span>";
  }).join("");
}
$("seqstrip").onclick = (e) => {
  const n = e.target.dataset && e.target.dataset.n; if (!n) return;
  if (S.dragged) { S.dragged = false; return; }
  if (e.shiftKey) selectRegion(+n, true); else pickResidue(+n);
};
let dragStart = null;
$("seqstrip").onmousedown = (e) => { const n = e.target.dataset && e.target.dataset.n; if (n && !e.shiftKey && e.button === 0) { dragStart = +n; S.dragged = false; } };
$("seqstrip").onmouseover = (e) => {
  if (dragStart == null || !(e.buttons & 1)) return;
  const n = e.target.dataset && e.target.dataset.n;
  if (n && +n !== dragStart) { S.dragged = true; S.region = { a: dragStart, b: +n }; S.regionAnchor = dragStart; renderSeq(); renderRefineBar(); highlightRange(); }
};
document.addEventListener("mouseup", () => { dragStart = null; });

// ---------------------------------------------------------------- click-to-refine
S.region = null; S.regionAnchor = null; S.refineJob = null;
function selectionResidues() {
  if (!S.region) return [];
  const a = Math.min(S.region.a, S.region.b), b = Math.max(S.region.a, S.region.b), out = [];
  for (let n = a; n <= b; n++) out.push(n);
  return out;
}
function highlightRange() { S.lastShownKey = null; refreshView(true); }
function selectRegion(n, extend) {
  if (extend && S.regionAnchor != null) S.region = { a: S.regionAnchor, b: n };
  else { S.region = { a: n, b: n }; S.regionAnchor = n; }
  renderSeq(); renderRefineBar(); highlightRange();
}
function refineGroup() {
  const st = S.state, sel = S.selected && st.nodes.find((n) => n.name === S.selected);
  return sel && sel.variant ? sel.variant : st.document.target.name;
}
function renderRefineBar() {
  const bar = $("refineBar");
  if (!S.state || !S.region) { bar.hidden = true; return; }
  bar.hidden = false;
  const r = selectionResidues(), g = refineGroup(), seq = S.state.document.target.sequence;
  $("refineSel").textContent = (r.length === 1 ? "res " + r[0] : "res " + r[0] + "–" + r[r.length - 1]) + " (" + r.length + " residue" + (r.length > 1 ? "s" : "") + ") · " +
    seq.slice(r[0] - 1, r[r.length - 1]);
  $("refineGroup").textContent = g;
  const methods = S.state.refine_methods || [];
  const sel = $("refineMethod"), keep = sel.value;
  sel.innerHTML = methods.map((m) => '<option value="' + m.id + '"' + (m.available ? "" : " disabled") + ">" + esc(m.label) + "</option>").join("");
  if (keep && methods.some((m) => m.id === keep && m.available)) sel.value = keep;
  const m = methods.find((x) => x.id === sel.value);
  $("refineNote").textContent = m ? (m.note || "") + (r.length === 1 ? " · shift-click another residue to extend" : "") : "";
  $("refineBtn").disabled = !m || !m.available;
}
$("refineMethod").onchange = () => renderRefineBar();
$("refineClear").onclick = () => { S.region = null; S.regionAnchor = null; renderSeq(); renderRefineBar(); highlightRange(); };
$("refineBtn").onclick = () => guarded(async () => {
  const r = selectionResidues();
  const res = await api("/api/refine", { group: refineGroup(), start: r[0], end: r[r.length - 1], method: $("refineMethod").value });
  S.refineJob = res.job.id;
  toast((res.added ? "Spawned " : "Re-running ") + res.node + " as " + res.job.id, true);
  applyState(res.state);
  startJobPoll();
});

// ---------------------------------------------------------------- jobs panel
const JOB_ACTIVE = ["queued", "running"];
function renderJobs(jobs) {
  const box = $("jobs");
  jobs = jobs || [];
  const active = jobs.filter((j) => JOB_ACTIVE.includes(j.status)).length;
  $("jobsCount").textContent = jobs.length ? jobs.length + " job" + (jobs.length > 1 ? "s" : "") + (active ? " · " + active + " active" : "") : "";
  if (!jobs.length) { box.innerHTML = '<div class="pad muted small">No jobs yet. Run, Run adaptive and Refine selection submit jobs here.</div>'; return; }
  box.innerHTML = jobs.map((j) => {
    const pct = Math.round((j.progress || 0) * 100);
    const what = j.kind === "refine" ? "Refine " + j.target.join(", ") : j.kind === "adaptive" ? "Adaptive run" : "Run " + (j.target.length ? j.target.join(", ") : "all");
    const when = j.elapsed_s != null ? j.elapsed_s.toFixed(1) + " s" : "";
    const nodes = Object.entries(j.nodes || {}).filter(([, v]) => v.status !== "pending");
    return '<div class="job ' + j.status + '" data-job="' + esc(j.id) + '"><div class="top"><span class="chip ' + j.status + '">' + j.status + '</span><span class="lbl" title="' + esc(what) + '">' + esc(what) + '</span>' +
      (JOB_ACTIVE.includes(j.status) ? '<button class="btn danger" data-cancel="' + esc(j.id) + '">Cancel</button>' : "") + '</div>' +
      '<div class="bar"><div style="width:' + pct + '%"></div></div>' +
      '<div class="muted">' + pct + "% · " + esc(j.stage || "") + (j.status === "queued" && j.queue_position ? " (position " + j.queue_position + ")" : "") + (when ? " · " + when : "") + " · " + esc(j.backend_kind) + "</div>" +
      (j.error ? '<div class="err">' + esc(j.error.slice(0, 200)) + "</div>" : "") +
      (j.status === "canceled" && j.cancel_latency_s != null ? '<div class="muted">stopped ' + j.cancel_latency_s.toFixed(1) + " s after Cancel</div>" : "") +
      (j.kind === "refine" && j.status === "completed" ? '<div><a href="#" data-open="' + esc(j.target[0]) + '">show refined region</a></div>' : "") +
      (nodes.length && j.status === "running" ? '<div class="muted small">' + nodes.map(([n, v]) => esc(n) + ": " + v.status + (v.status === "running" ? " " + Math.round(v.progress * 100) + "%" : "")).join(" · ") + "</div>" : "") +
      "</div>";
  }).join("");
}
$("jobs").onclick = (e) => {
  const c = e.target.closest("[data-cancel]"), o = e.target.closest("[data-open]");
  if (c) guarded(async () => { await api("/api/jobs/" + encodeURIComponent(c.dataset.cancel) + "/cancel", {}); startJobPoll(); });
  if (o) { e.preventDefault(); select(o.dataset.open); }
};
let jobPoll = null, jobsWereActive = false;
function startJobPoll() { if (!jobPoll) jobPoll = setInterval(pollJobs, 700); pollJobs(); }
async function pollJobs() {
  try {
    const st = await api("/api/state");
    applyState(st);
    const active = (st.jobs || []).some((j) => JOB_ACTIVE.includes(j.status)) || st.run.running;
    if (!active && jobPoll) {
      clearInterval(jobPoll); jobPoll = null;
      if (jobsWereActive && S.refineJob) {
        const j = (st.jobs || []).find((x) => x.id === S.refineJob);
        if (j && j.status === "completed") { S.selected = j.target[0]; S.lastShownKey = null; applyState(await api("/api/state")); }
        S.refineJob = null;
      }
    }
    jobsWereActive = active;
  } catch (e) { /* transient */ }
}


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

// ---------------------------------------------------------------- adaptive run report
const OUTCOME_LABEL = { md_computed: "MD run", md_reused: "MD reused", surrogate: "surrogate", deferred: "deferred", flagged: "flagged", failed: "failed" };
function renderAdaptive(run) {
  const box = $("adReport"), a = run.adaptive;
  if (run.mode === "adaptive" && run.running) { box.textContent = "Adaptive run in progress — see the log below."; return; }
  if (!a) return;
  const c = a.counts;
  let html = '<div class="kv"><span class="k">MD runs made</span><span>' + c.md_calls + '</span><span class="k">MD reused</span><span>' + c.md_reused +
    '</span><span class="k">MD avoided</span><span>' + c.md_avoided + ' (' + c.surrogate + ' surrogate, ' + c.deferred + ' deferred, ' + c.flagged + ' flagged)</span>' +
    '<span class="k">rounds / retrains</span><span>' + c.rounds + ' / ' + c.retrains + '</span></div>';
  html += '<div class="subh" style="margin-top:8px">Per structure</div>';
  for (const r of a.candidates) {
    html += '<div style="margin-top:4px"><b>' + esc(r.name) + '</b> <span class="chip ' + (r.outcome === "failed" ? "error" : r.outcome === "md_computed" || r.outcome === "md_reused" ? "computed" : r.outcome === "surrogate" ? "cached" : "stale") + '">' + esc(OUTCOME_LABEL[r.outcome] || r.outcome) + "</span>" +
      '<div class="muted">' + esc(r.reason || "") + (r.error ? " — " + esc(r.error) : "") + "</div></div>";
  }
  const st = Object.entries(a.stability || {});
  if (st.length) html += '<div class="subh" style="margin-top:8px">ΔΔG</div>' + st.map(([k, v]) => '<div><b>' + esc(k.split("/")[0]) + "</b>: " + esc(v) + "</div>").join("");
  if ((a.md_followup || []).length) html += '<div class="warn">Policy would still act on ' + a.md_followup.length + ' MD result(s) (e.g. not converged); longer MD runs are not part of the adaptive run yet.</div>';
  html += '<div class="muted small" style="margin-top:6px">' + esc(a.note) + "</div>";
  box.innerHTML = html;
}

// ---------------------------------------------------------------- state + actions
function applyState(st) {
  S.state = st;
  if (S.selected && !st.nodes.find((n) => n.name === S.selected)) S.selected = null;
  renderTree(); renderHistory(); renderForms(); renderNodeCard(); refreshView();
  renderJobs(st.jobs); renderRefineBar();
  if ((st.jobs || []).some((j) => JOB_ACTIVE.includes(j.status))) startJobPoll();
  const run = st.run, pill = $("runPill");
  const failed = Object.keys(run.failed || {}).length;
  pill.className = "pill " + (run.running ? "running" : run.finished ? (failed ? "failed" : "done") : "idle");
  pill.textContent = run.running ? (run.mode === "adaptive" ? "adaptive · " : "") + "running " + (run.current || "") : run.finished ? (failed ? failed + " failed" : run.adaptive ? "adaptive done · " + run.adaptive.counts.md_calls + " MD run, " + run.adaptive.counts.md_avoided + " avoided" : "done · " + run.computed.length + " computed, " + run.reused.length + " reused") : "idle — nothing computed this session";
  $("cancelBtn").hidden = !run.running;
  const busy = run.running || (st.jobs || []).some((j) => JOB_ACTIVE.includes(j.status));
  $("runAllBtn").disabled = $("runSelBtn").disabled = $("runAdaptiveBtn").disabled = busy;
  $("cancelBtn").hidden = !busy;
  renderAdaptive(run);
  const selNode = S.selected && st.nodes.find((n) => n.name === S.selected);
  if (!selNode || selNode.status === "not_modeled") $("runSelBtn").disabled = true;
  if (S.tab === "scale") renderScale();
  if (S.tab === "genome") renderGenome();
  $("log").textContent = (run.log || []).join("\n");
  $("log").scrollTop = 1e9;
  if (run.running && !S.poll) S.poll = setInterval(async () => { const s = await api("/api/state"); applyState(s); }, 1000);
  if (!run.running && S.poll) { clearInterval(S.poll); S.poll = null; }
}
// ---------------------------------------------------------------- scale tab
const LEVEL_COLOR = { protein: "#3fc1b0", cell: "#6fa8ff", tissue: "#e0a030", organism: "#d65fd6" };
const LOG_MIN = -1, LOG_MAX = 11; // 0.1 nm .. 100 m, in log10(nm)
const logPct = (nm) => ((Math.log10(nm) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;
S.tab = "design"; S.scale = null; S.scaleSel = "protein"; S.scaleRev = -1; S.scaleDraft = {};

function setTab(tab) {
  S.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  $("designView").hidden = tab !== "design";
  $("scaleView").hidden = tab !== "scale";
  $("genomeView").hidden = tab !== "genome";
  if (tab === "scale") renderScale(true);
  else if (tab === "genome") renderGenome(true);
  else { viewer.resize(); refreshView(true); }
}
document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));

async function renderScale(force) {
  if (!force && document.activeElement && $("scaleCards").contains(document.activeElement)) return; // do not clobber typing
  const rev = S.state.revision + ":" + S.state.nodes.map((n) => n.status).join();
  if (!force && rev === S.scaleRev) return;
  S.scaleRev = rev;
  const data = await api("/api/scales");
  S.scale = data;
  $("scaleDisclaimer").textContent = data.disclaimer + " Hatched = not modeled yet.";
  drawRuler(data); drawCards(data); initMouseOrganism(); initAplLogical();
}

function drawRuler(data) {
  let h = '<div class="axis"></div>';
  for (let e = LOG_MIN; e <= LOG_MAX; e++) {
    h += '<div class="tick" style="left:' + logPct(Math.pow(10, e)) + '%"></div>';
    if (e >= 0 && e <= 9 && e % 3 === 0 || e === -1 || e === 11) {
      const t = { "-1": "1 Å", 0: "1 nm", 3: "1 µm", 6: "1 mm", 9: "1 m", 11: "100 m" }[e];
      h += '<div class="tl" style="left:' + logPct(Math.pow(10, e)) + '%">' + t + "</div>";
    }
  }
  for (const lv of data.levels) {
    const c = LEVEL_COLOR[lv.id], notmod = lv.status === "not_modeled", l = logPct(lv.span_nm[0]), r = logPct(lv.span_nm[1]), x = logPct(lv.typical_nm);
    h += '<div class="band" data-lv="' + lv.id + '" style="left:' + l + "%;width:" + (r - l) + "%;background:" + c + '" title="' + esc(lv.span_text) + ' (approximate)"></div>';
    h += '<div class="nm" data-lv="' + lv.id + '" style="left:' + x + '%;color:' + c + '">' + lv.name + "</div>";
    h += '<div class="sz" style="left:' + x + '%">' + esc(lv.typical_text) + "</div>";
    h += '<div class="dot' + (notmod ? " notmod" : "") + (lv.id === S.scaleSel ? " sel" : "") + '" data-lv="' + lv.id + '" style="left:' + x + "%;background:" + c + '"></div>';
  }
  $("ruler").innerHTML = h;
  $("ruler").onclick = (e) => { const id = e.target.dataset && e.target.dataset.lv; if (id) { S.scaleSel = id; drawRuler(S.scale); drawCards(S.scale); } };
}

function drawCards(data) {
  $("scaleCards").innerHTML = data.levels.map((lv) => {
    const c = LEVEL_COLOR[lv.id], sel = lv.id === S.scaleSel ? " sel" : "";
    if (lv.id === "protein") {
      const items = lv.items.map((i) => '<div class="item" data-node="' + esc(i.node) + '"><div style="display:flex;justify-content:space-between;gap:6px"><span>' + esc(i.what) + ' <span class="muted small">' + esc(i.group) + '</span></span><span class="chip ' + i.status + '">' + STATUS_TEXT[i.status] + "</span></div>" +
        (i.summary ? '<div class="mono">' + esc(i.summary) + " · u=" + fmtU(i.uncertainty) + " · " + esc(i.fidelity || "") + "</div>" : "") + "</div>").join("");
      return '<div class="scard' + sel + '" style="--c:' + c + '"><div class="hd"><h3>Protein</h3><span class="chip modeled">modeled</span></div><div class="pad">' +
        '<div class="kv"><span class="k">target</span><span class="mono">' + esc(lv.target) + " · " + lv.length + " " + (lv.molecule === "protein" ? "aa" : "nt") + '</span><span class="k">size</span><span>' + esc(lv.span_text) + ' <span class="muted small">(approx.)</span></span><span class="k">up to date</span><span>' + lv.up_to_date + " / " + lv.total + " nodes</span></div>" +
        '<div style="margin-top:8px">' + (items || '<div class="muted">No structure analyses in this design.</div>') + '</div><div class="muted small" style="margin-top:6px">Click an item to open it in the 3D viewer. Uncertainty u: 0 exact … 1 none.</div></div></div>';
    }
    const d = S.scaleDraft[lv.id] || {};
    const ctx = d.context ?? lv.context, notes = d.notes ?? lv.notes;
    const ph = { cell: "cell type, e.g. one you plan to test in", tissue: "tissue of interest", organism: "species / strain" }[lv.id];
    return '<div class="scard dashed' + sel + '" style="--c:' + c + '" data-lv="' + lv.id + '"><div class="hd"><h3>' + lv.name + '</h3><span class="chip not_modeled">not modeled yet</span></div><div class="pad form">' +
      '<div class="kv"><span class="k">typical size</span><span>' + esc(lv.typical_text) + '</span><span class="k">usual range</span><span>' + esc(lv.span_text) + ' <span class="muted small">(approx.)</span></span><span class="k">model</span><span>none</span></div>' +
      '<div class="nomodel">' + esc(lv.note) + " " + esc(lv.planned) + "</div>" +
      '<label>Context (saved with the design) <input data-f="context" placeholder="' + esc(ph) + '" value="' + esc(ctx) + '" maxlength="200" /></label>' +
      '<label>Notes <textarea data-f="notes" rows="3" maxlength="2000">' + esc(notes) + "</textarea></label>" +
      '<button class="btn" data-save="' + lv.id + '">Save ' + lv.id + ' context</button></div></div>';
  }).join("");
  const cards = $("scaleCards");
  cards.oninput = (e) => { const card = e.target.closest("[data-lv]"); if (card && e.target.dataset.f) (S.scaleDraft[card.dataset.lv] ||= {})[e.target.dataset.f] = e.target.value; };
  cards.onclick = (e) => {
    const save = e.target.closest("[data-save]"), item = e.target.closest("[data-node]"), card = e.target.closest("[data-lv]");
    if (save) { const lv = save.dataset.save, d = S.scaleDraft[lv] || {}; delete S.scaleDraft[lv]; return edit({ op: "set_scale", level: lv, ...d }); }
    if (item) { setTab("design"); return select(item.dataset.node); }
    if (card && card.dataset.lv !== S.scaleSel) { S.scaleSel = card.dataset.lv; drawRuler(S.scale); drawCards(S.scale); }
  };
}

async function load() { applyState(await api("/api/state")); }
function select(name) { S.selected = name; S.lastShownKey = null; S._formVariant = null; applyState(S.state); }
const edit = (op) => guarded(async () => { const r = await api("/api/edit", op); toast(r.label, true); applyState(r.state); });

$("runAllBtn").onclick = () => guarded(async () => { applyState((await api("/api/jobs", { kind: "run" })).state); startJobPoll(); });
$("runAdaptiveBtn").onclick = () => guarded(async () => {
  const num = (id) => ($(id).value === "" ? null : Number($(id).value));
  const adaptive = { seed_count: num("adSeed") ?? 1, md_per_round: num("adPer") ?? 1 };
  if (num("adBudget") !== null) adaptive.max_md_calls = num("adBudget");
  applyState((await api("/api/jobs", { kind: "adaptive", adaptive })).state); startJobPoll();
});
$("runSelBtn").onclick = () => guarded(async () => { applyState((await api("/api/jobs", { kind: "run", targets: [S.selected] })).state); startJobPoll(); });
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
  if (q.get("tab")) setTab(q.get("tab"));
  if (q.get("color")) document.querySelector('[data-color="' + q.get("color") + '"]')?.click();
  if (q.get("select")) select(q.get("select"));
}).catch((e) => toast(e.message));


// ---------------------------------------------------------------- genome tab
S.genome = null;
S.genomeRev = -1;
S.genomeContig = null;
S.genomeFeat = null;
S.genomeWarnings = [];
S.genomeExport = null;

const ROLE_COLORS = {
  promoter: "#3fc1b0",
  rbs: "#56cfe1",
  cds: "#4da3ff",
  terminator: "#ffb347",
  origin: "#b48ead",
  marker: "#7bc96f",
  misc: "#8a94a6",
};

function activeContig() {
  const g = S.genome;
  if (!g || !g.has_genome || !g.contigs || !g.contigs.length) return null;
  let c = g.contigs.find((x) => x.name === S.genomeContig);
  if (!c) { c = g.contigs[0]; S.genomeContig = c.name; }
  return c;
}

function renderGenomeWarnings() {
  const box = $("gWarnings");
  if (!S.genomeWarnings || !S.genomeWarnings.length) {
    box.hidden = true; box.innerHTML = ""; return;
  }
  box.hidden = false;
  box.innerHTML = "<strong>Edit warnings:</strong> " + S.genomeWarnings.map(esc).join(" · ");
}

function renderGenomeTrack(contig) {
  const el = $("gTrack");
  if (!contig) {
    $("gTrackTitle").textContent = "Annotation track";
    $("gTrackMeta").textContent = "";
    el.innerHTML = '<div class="g-empty">Load the demo multi-chromosome genome, add a contig, or import GenBank / FASTA / SBOL3.</div>';
    return;
  }
  $("gTrackTitle").textContent = contig.name + " · Annotation track";
  $("gTrackMeta").textContent = contig.length + " bp · " + (contig.circular ? "circular" : "linear") + " · " + contig.kind;
  const W = 760, pad = 22, span = W - 2 * pad;
  const L = Math.max(1, contig.length);
  const xOf = (pos) => pad + (pos / L) * span;
  const ticks = 6;
  let svg = '<svg viewBox="0 0 ' + W + ' 105" preserveAspectRatio="none">';
  // backbone
  svg += '<line x1="' + pad + '" y1="54" x2="' + (W - pad) + '" y2="54" stroke="#3a4354" stroke-width="3" stroke-linecap="round"/>';
  for (let i = 0; i <= ticks; i++) {
    const bp = Math.round((L * i) / ticks);
    const x = xOf(bp).toFixed(1);
    svg += '<line x1="' + x + '" y1="50" x2="' + x + '" y2="58" stroke="#5c677d" stroke-width="1"/>';
    svg += '<text x="' + x + '" y="96" fill="#8a94a6" font-size="10" text-anchor="middle">' + bp + '</text>';
  }
  const anns = contig.annotations || [];
  anns.forEach((a) => {
    const segs = a.wraps_origin ? [[a.start, L], [0, a.end]] : [[a.start, a.end]];
    segs.forEach(([segS, segE], segIdx) => {
    const x1 = xOf(segS), x2 = Math.max(x1 + 6, xOf(segE));
    const w = x2 - x1;
    const col = ROLE_COLORS[a.role] || ROLE_COLORS.misc;
    const sel = a.id === S.genomeFeat;
    const y = a.strand < 0 ? 60 : 28;
    const h = 18;
    const tip = Math.min(8, w * 0.35);
    const pts = a.strand < 0
      ? (x1 + tip) + "," + y + " " + x2 + "," + y + " " + x2 + "," + (y + h) + " " + (x1 + tip) + "," + (y + h) + " " + x1 + "," + (y + h / 2)
      : x1 + "," + y + " " + (x2 - tip) + "," + y + " " + x2 + "," + (y + h / 2) + " " + (x2 - tip) + "," + (y + h) + " " + x1 + "," + (y + h);
    svg += '<g class="g-feat-bar" data-fid="' + esc(a.id) + '">';
    svg += '<title>' + esc(a.name + " (" + a.role + ") " + a.start + ".." + a.end + (a.strand < 0 ? " (-)" : " (+)")) + '</title>';
    svg += '<polygon points="' + pts + '" fill="' + col + '" fill-opacity="' + (sel ? "1" : "0.82") + '" stroke="' + (sel ? "#ffffff" : "#0f141d") + '" stroke-width="' + (sel ? "2" : "1") + '"/>';
    if (w >= 34 && segIdx === 0) {
      const ly = a.strand < 0 ? 85 : 22;
      svg += '<text x="' + ((x1 + x2) / 2).toFixed(1) + '" y="' + ly + '" fill="' + (sel ? "#ffffff" : "#cbd5e1") + '" font-size="10" text-anchor="middle">' + esc(a.name.slice(0, 14)) + '</text>';
    }
    svg += "</g>";
    });
  });
  svg += "</svg>";
  el.innerHTML = svg;
  el.querySelectorAll(".g-feat-bar").forEach((g) => {
    g.onclick = () => { S.genomeFeat = g.dataset.fid; renderGenomeFromCache(); };
  });
}

function renderGenomeTable(contig) {
  const body = $("gFeatBody");
  if (!contig || !contig.annotations.length) {
    $("gFeatCount").textContent = contig ? "0 features" : "";
    body.innerHTML = '<tr><td colspan="7" class="muted" style="text-align:center;padding:12px">No annotations on this contig.</td></tr>';
    return;
  }
  $("gFeatCount").textContent = contig.annotations.length + " feature" + (contig.annotations.length === 1 ? "" : "s");
  body.innerHTML = contig.annotations.map((a) => {
    const col = ROLE_COLORS[a.role] || ROLE_COLORS.misc;
    const sel = a.id === S.genomeFeat ? " sel" : "";
    let cdsBadge = '<span class="muted">—</span>';
    if (a.cds) {
      const cs = a.cds;
      if (cs.valid) {
        cdsBadge = '<span class="g-badge ok">✓ ' + cs.protein_length + " aa</span>";
      } else {
        const why = [];
        if (cs.in_frame === false) why.push("frameshift");
        if (cs.internal_stop_codons && cs.internal_stop_codons.length) why.push("internal stop");
        if (!why.length && cs.warnings && cs.warnings.length) why.push("warn");
        cdsBadge = '<span class="g-badge warn" title="' + esc((cs.warnings || []).join("; ")) + '">⚠ ' + esc(why.join(", ") || "check") + "</span>";
      }
    }
    const acts = [];
    if (a.role === "cds") {
      acts.push('<button class="btn" data-act="extract" data-fid="' + esc(a.id) + '" title="Extract CDS protein into Design target">→ Target</button>');
    }
    acts.push('<button class="btn" data-act="ko" data-fid="' + esc(a.id) + '" title="Knockout feature">KO</button>');
    return '<tr class="' + sel + '" data-fid="' + esc(a.id) + '">' +
      "<td><code>" + esc(a.id) + "</code></td>" +
      "<td>" + esc(a.name) + "</td>" +
      '<td><span class="g-role-dot" style="background:' + col + '"></span>' + esc(a.role) + "</td>" +
      "<td>" + (a.strand < 0 ? "−" : "+") + "</td>" +
      "<td><code>" + a.start + ".." + a.end + "</code> (" + a.length + ")</td>" +
      "<td>" + cdsBadge + "</td>" +
      '<td class="g-actions">' + acts.join("") + "</td>" +
      "</tr>";
  }).join("");
  body.querySelectorAll("tr[data-fid]").forEach((tr) => {
    tr.onclick = (e) => {
      if (e.target.closest("button")) return;
      S.genomeFeat = tr.dataset.fid;
      renderGenomeFromCache();
    };
  });
  body.querySelectorAll("button[data-act]").forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      const fid = btn.dataset.fid;
      const cid = contig.name;
      if (btn.dataset.act === "extract") {
        guarded(async () => {
          const r = await api("/api/genome/extract_cds", { feature_id: fid, contig_id: cid });
          S.genome = r.genome; S.genomeWarnings = r.warnings || [];
          toast(r.label, true); applyState(r.state); renderGenomeFromCache();
        });
      } else if (btn.dataset.act === "ko") {
        guarded(async () => {
          const r = await api("/api/genome/edit", { op: "knockout_feature", contig_id: cid, feature: fid });
          S.genome = r.genome; S.genomeWarnings = r.warnings || [];
          toast(r.label, true); applyState(r.state); renderGenomeFromCache();
        });
      }
    };
  });
}

function renderGenomeEditFields() {
  const op = $("gEditOp").value;
  const c = activeContig();
  const anns = c ? c.annotations : [];
  const feat = anns.find((a) => a.id === S.genomeFeat) || anns[0] || null;
  const cdsList = anns.filter((a) => a.role === "cds");
  const cdsFeat = (feat && feat.role === "cds") ? feat : (cdsList[0] || null);
  const featOpts = anns.map((a) => '<option value="' + esc(a.id) + '"' + (feat && a.id === feat.id ? " selected" : "") + ">" + esc(a.id + " (" + a.name + ", " + a.role + ")") + "</option>").join("");
  const cdsOpts = cdsList.map((a) => '<option value="' + esc(a.id) + '"' + (cdsFeat && a.id === cdsFeat.id ? " selected" : "") + ">" + esc(a.id + " (" + a.name + ")") + "</option>").join("");
  const el = $("gEditFields");
  if (op === "insert") {
    el.innerHTML =
      '<div class="g-row">' +
      '<input id="gePos" type="number" min="0" value="' + (c ? c.length : 0) + '" placeholder="Position (0-based bp)" title="Insert position (0-based bp)" />' +
      '<input id="geName" value="new_part" placeholder="Annotation name" />' +
      '<select id="geRole"><option value="promoter">promoter</option><option value="rbs">rbs</option><option value="cds">cds</option><option value="terminator">terminator</option><option value="misc" selected>misc</option></select>' +
      "</div>" +
      '<textarea id="geSeq" rows="2" placeholder="DNA sequence to insert (e.g. TTGACAGCTAGCTCAGTCCTAGGTATAATGCTAGC)">TTGACAGCTAGCTCAGTCCTAGGTATAATGCTAGC</textarea>';
    $("gEditHint").textContent = c ? "Target contig: " + c.name + " (0.." + c.length + ")" : "Load a genome first";
  } else if (op === "replace_feature") {
    el.innerHTML =
      '<div class="g-row">' +
      '<select id="geFid">' + (featOpts || '<option value="">(no features)</option>') + "</select>" +
      '<input id="geNewName" placeholder="New name (optional)" />' +
      "</div>" +
      '<textarea id="geSeq" rows="2" placeholder="Replacement DNA sequence">TTGACAGCTAGCTCAGTCCTAGGTATTGTGCTAGC</textarea>';
    $("gEditHint").textContent = "Replaces feature bases and updates coordinates";
  } else if (op === "mutate_codon") {
    el.innerHTML =
      '<div class="g-row">' +
      '<select id="geFid">' + (cdsOpts || '<option value="">(no CDS features)</option>') + "</select>" +
      '<input id="geCodonIdx" type="number" min="1" value="3" placeholder="Codon # (1-based)" title="1-based codon index" />' +
      '<input id="geCodon" maxlength="3" value="GCC" placeholder="New codon (e.g. GCC or TAA)" />' +
      "</div>";
    $("gEditHint").textContent = "1-based codon index; warns on premature stop";
  } else if (op === "knockout_feature") {
    el.innerHTML =
      '<div class="g-row">' +
      '<select id="geFid">' + (featOpts || '<option value="">(no features)</option>') + "</select>" +
      "</div>";
    $("gEditHint").textContent = "Deletes the feature and shifts downstream annotations";
  } else if (op === "invert_region") {
    const s0 = feat ? feat.start : 0, e0 = feat ? feat.end : Math.min(30, c ? c.length : 0);
    el.innerHTML =
      '<div class="g-row">' +
      '<input id="geStart" type="number" min="0" value="' + s0 + '" placeholder="Start (bp)" />' +
      '<input id="geEnd" type="number" min="1" value="' + e0 + '" placeholder="End (bp)" />' +
      "</div>";
    $("gEditHint").textContent = "Reverse-complements [start, end) and flips contained annotations";
  }
}

function renderGenomeFromCache() {
  const g = S.genome;
  const contigsEl = $("gContigs");
  renderGenomeWarnings();
  if (!g || !g.has_genome) {
    $("gMeta").textContent = "none";
    contigsEl.innerHTML = '<div class="g-empty">No genome attached to this design yet. Click <b>Load demo</b> or import a GenBank / FASTA / SBOL3 file.</div>';
    renderGenomeTrack(null);
    renderGenomeTable(null);
    renderGenomeEditFields();
    $("gEditHist").innerHTML = '<li class="muted">No edits yet.</li>';
    return;
  }
  $("gMeta").textContent = g.name + " · " + g.n_contigs + " contig" + (g.n_contigs === 1 ? "" : "s") + " · " + g.total_length + " bp";
  const cur = activeContig();
  contigsEl.innerHTML = g.contigs.map((c) => {
    const sel = cur && c.name === cur.name ? " sel" : "";
    const rmDis = g.contigs.length <= 1 ? " disabled" : "";
    return '<div class="g-contig' + sel + '" data-cid="' + esc(c.name) + '">' +
      '<div class="g-contig-info">' +
      '<div class="g-contig-title">' + esc(c.name) +
      ' <span class="g-badge kind-' + esc(c.kind) + '">' + esc(c.kind) + "</span>" +
      ' <span class="g-badge' + (c.circular ? " circ" : "") + '">' + (c.circular ? "circular" : "linear") + "</span>" +
      "</div>" +
      '<div class="muted small">' + c.length + " bp · " + c.n_annotations + " feature" + (c.n_annotations === 1 ? "" : "s") + "</div>" +
      "</div>" +
      '<button class="btn" data-rm="' + esc(c.name) + '"' + rmDis + ' title="Remove contig">×</button>' +
      "</div>";
  }).join("");
  contigsEl.querySelectorAll(".g-contig").forEach((card) => {
    card.onclick = (e) => {
      if (e.target.closest("button")) return;
      S.genomeContig = card.dataset.cid;
      S.genomeFeat = null;
      renderGenomeFromCache();
    };
  });
  contigsEl.querySelectorAll("button[data-rm]").forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      guarded(async () => {
        const r = await api("/api/genome/contig/remove", { contig_id: btn.dataset.rm });
        S.genome = r.genome; S.genomeContig = null; S.genomeFeat = null;
        toast(r.label, true); applyState(r.state); renderGenomeFromCache();
      });
    };
  });
  renderGenomeTrack(cur);
  renderGenomeTable(cur);
  renderGenomeEditFields();
  const hist = g.edit_history || [];
  $("gEditHist").innerHTML = hist.length
    ? hist.map((h) => "<li><code>" + esc(h.operation) + "</code> " + esc(h.detail || "") + "</li>").join("")
    : '<li class="muted">No edits applied yet.</li>';
}

async function renderGenome(force) {
  if (!S.state) return;
  if (!force && S.genomeRev === S.state.revision && S.genome) return;
  S.genome = await api("/api/genome");
  S.genomeRev = S.state.revision;
  renderGenomeFromCache();
}

$("gEditOp").onchange = () => renderGenomeEditFields();

$("gDemoBtn").onclick = () => guarded(async () => {
  const r = await api("/api/genome/load", { demo: true });
  S.genome = r.genome; S.genomeContig = null; S.genomeFeat = null; S.genomeWarnings = [];
  toast(r.label, true); applyState(r.state); renderGenomeFromCache();
});

$("gClearBtn").onclick = () => guarded(async () => {
  const r = await api("/api/genome/load", { clear: true });
  S.genome = r.genome; S.genomeContig = null; S.genomeFeat = null; S.genomeWarnings = [];
  toast(r.label, true); applyState(r.state); renderGenomeFromCache();
});

$("gAddBtn").onclick = () => guarded(async () => {
  const name = $("gAddName").value.trim();
  const seq = $("gAddSeq").value.trim();
  if (!name || !seq) throw new Error("Provide both contig name and DNA sequence");
  const r = await api("/api/genome/contig/add", {
    name, sequence: seq, kind: $("gAddKind").value, circular: $("gAddCirc").checked,
  });
  S.genome = r.genome; S.genomeContig = name; S.genomeFeat = null;
  $("gAddName").value = ""; $("gAddSeq").value = "";
  toast(r.label, true); applyState(r.state); renderGenomeFromCache();
});

$("gImpFile").onchange = (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  const ext = (f.name.split(".").pop() || "").toLowerCase();
  const fmtGuess = { gb: "genbank", gbk: "genbank", genbank: "genbank", fa: "fasta", fasta: "fasta", fna: "fasta", xml: "xml", rdf: "xml", ttl: "ttl", nt: "nt", jsonld: "json-ld" }[ext];
  if (fmtGuess) $("gImpFmt").value = fmtGuess;
  const reader = new FileReader();
  reader.onload = () => { $("gImpText").value = String(reader.result || ""); };
  reader.readAsText(f);
};

$("gImpBtn").onclick = () => guarded(async () => {
  const r = await api("/api/genome/import", {
    format: $("gImpFmt").value,
    content: $("gImpText").value,
    name: $("gImpName").value.trim() || null,
    circular: $("gImpCirc").checked,
  });
  S.genome = r.genome; S.genomeContig = null; S.genomeFeat = null; S.genomeWarnings = [];
  toast(r.label, true); applyState(r.state); renderGenomeFromCache();
});

$("gExpBtn").onclick = () => guarded(async () => {
  const fmt = $("gExpFmt").value;
  const r = await api("/api/genome/export?format=" + encodeURIComponent(fmt));
  S.genomeExport = r;
  $("gExpText").value = r.content;
  $("gExpDlBtn").disabled = false;
  const badge = $("gExpBadge");
  if (["xml", "ttl", "nt", "json-ld"].includes(fmt)) {
    badge.textContent = "SBOL3 validate: " + r.validation_errors.length + " errors · " + r.validation_warnings.length + " warnings";
  } else {
    badge.textContent = r.filename + " (" + r.content.length + " chars)";
  }
  toast("Exported " + r.filename, true);
});

$("gExpDlBtn").onclick = () => {
  if (!S.genomeExport) return;
  const blob = new Blob([S.genomeExport.content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = S.genomeExport.filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

$("gEditApply").onclick = () => guarded(async () => {
  const c = activeContig();
  if (!c) throw new Error("Load or import a genome first");
  const op = $("gEditOp").value;
  let spec = { op, contig_id: c.name };
  if (op === "insert") {
    spec.position = Number($("gePos").value);
    spec.sequence = $("geSeq").value.trim();
    const nm = $("geName").value.trim();
    if (nm && spec.sequence.length) {
      spec.annotations = [{
        id: nm.toLowerCase().replace(/[^a-z0-9_]+/g, "_") + "_" + Date.now().toString(36).slice(-3),
        name: nm,
        role: $("geRole").value,
        start: 0,
        end: spec.sequence.length,
        strand: 1,
      }];
    }
  } else if (op === "replace_feature") {
    spec.feature = $("geFid").value;
    spec.sequence = $("geSeq").value.trim();
    const nn = $("geNewName").value.trim();
    if (nn) spec.name = nn;
  } else if (op === "mutate_codon") {
    spec.feature = $("geFid").value;
    spec.codon = Number($("geCodonIdx").value);
    spec.sequence = $("geCodon").value.trim().toUpperCase();
  } else if (op === "knockout_feature") {
    spec.feature = $("geFid").value;
  } else if (op === "invert_region") {
    spec.start = Number($("geStart").value);
    spec.end = Number($("geEnd").value);
  }
  const r = await api("/api/genome/edit", spec);
  S.genome = r.genome; S.genomeWarnings = r.warnings || [];
  toast(r.label, true); applyState(r.state); renderGenomeFromCache();
});

// -- APL Logical Network panel (Milestone 6) ----------------------------------------
async function initAplLogical() {
  if (S.aplMeta) return;
  try {
    const meta = await api("/api/logical/meta");
    S.aplMeta = meta;
    $("aplMetaInfo").textContent = "· " + meta.n_species + " species · Sánchez-Villanueva et al. (2025)";
    const tc = meta.toolchain || {};
    const engines = [];
    if (tc.ginsim) engines.push("GINsim");
    if (tc.biolqm) engines.push("bioLQM");
    if (tc.maboss || tc.cmaboss) engines.push(tc.maboss ? "MaBoSS" : "cmaboss");
    if (tc.mpbn) engines.push("mpbn");
    $("aplBackendChip").textContent = engines.length ? engines.join(" · ") : "python-ctmc";
    if (tc.versions) {
      const vStr = Object.entries(tc.versions).filter(([, v]) => v).map(([k, v]) => k + ": " + v).join("\n");
      if (vStr) $("aplBackendChip").title = vStr;
    }
    const opts = (meta.species || []).map((s) => '<option value="' + esc(s) + '">' + esc(s) + "</option>").join("");
    $("aplCustomNode").innerHTML = opts;
    $("aplDdgNode").innerHTML = opts;
    if ((meta.species || []).includes("EZH2")) {
      $("aplCustomNode").value = "EZH2";
      $("aplDdgNode").value = "EZH2";
    }
  } catch (e) {
    $("aplMetaInfo").textContent = "· model unavailable";
  }
}

$("aplPreset").onchange = () => {
  const isCustom = $("aplPreset").value === "custom";
  $("aplCustomNodeWrap").hidden = !isCustom;
  $("aplCustomModeWrap").hidden = !isCustom;
};
$("aplCrossScale").onchange = () => {
  $("aplDdgWrap").hidden = !$("aplCrossScale").checked;
};

$("aplRunBtn").onclick = () => guarded(async () => {
  $("aplRunBtn").disabled = true;
  $("aplResults").innerHTML = '<span class="muted">Running exact attractor search + stochastic rate ensemble via JobManager…</span>';
  try {
    const payload = {
      background: $("aplBg").value,
      ra_dose: Number($("aplDose").value),
      preset: $("aplPreset").value,
      custom_node: $("aplCustomNode").value,
      custom_mode: $("aplCustomMode").value,
      use_cross_scale: $("aplCrossScale").checked,
      ddg_node: $("aplDdgNode").value,
      ddg_kcal: Number($("aplDdgVal").value),
      ddg_sigma: Number($("aplDdgSig").value),
      rate_ensemble_size: 10,
      sample_count: 2000,
      wait: true,
    };
    const r = await api("/api/logical/run", payload);
    renderAplResult(r.result, r.job);
    if (typeof refreshJobs === "function") refreshJobs();
  } finally {
    $("aplRunBtn").disabled = false;
  }
});

function renderAplResult(res, job) {
  if (!res) { $("aplResults").textContent = "No result returned."; return; }
  const att = res.attractors, st = res.stochastic, pub = res.published_comparison || {};
  const pct = (v) => (v * 100).toFixed(1) + "%";
  const matchBadge = pub.matches_published === true
    ? '<span class="chip modeled">Matches published</span>'
    : pub.matches_published === false
      ? '<span class="chip failed">Differs from published</span>'
      : '<span class="chip stale">Custom perturbation</span>';
  let h = '<div class="apl-grid">';
  h += '<div class="apl-card"><div class="apl-card-h">Exact attractors <span class="muted small">(' + esc(res.backend) + ')</span></div>'
     + '<div class="kv"><span class="k">scenario</span><span class="mono">' + esc(res.background) + ' · RA=' + res.ra_dose + (res.perturbations.length ? ' · ' + esc(res.perturbations.join(', ')) : '') + '</span>'
     + '<span class="k">fixed points</span><span class="mono">' + att.n_fixed_points + ' (trap spaces: ' + att.n_minimal_trap_spaces + ', cyclic: ' + att.cyclic_attractors_detected + ')</span>'
     + '<span class="k">phenotypes</span><span class="mono">' + esc((att.phenotypes || []).join(', ') || 'none') + '</span>'
     + '<span class="k">update schemes</span><span class="mono">' + (st.update_scheme_agreement ? 'async & sync agree' : 'scheme discrepancy') + '</span></div></div>';

  h += '<div class="apl-card"><div class="apl-card-h">Stochastic fate probabilities &amp; uncertainty</div>'
     + '<div class="apl-bars">'
     + '<div class="apl-bar-row"><span>Proliferative (E2F1)</span><div class="apl-bar"><div style="width:' + pct(st.baseline_proliferative) + ';background:#4ade80"></div></div><span class="mono">' + pct(st.baseline_proliferative) + '</span></div>'
     + '<div class="apl-bar-row"><span>Differentiated (SPI1)</span><div class="apl-bar"><div style="width:' + pct(st.baseline_differentiated) + ';background:#facc15"></div></div><span class="mono">' + pct(st.baseline_differentiated) + '</span></div>'
     + '<div class="apl-bar-row"><span>Arrested (CDKN1A)</span><div class="apl-bar"><div style="width:' + pct(st.baseline_arrested) + ';background:#f87171"></div></div><span class="mono">' + pct(st.baseline_arrested) + '</span></div>'
     + '</div>'
     + '<div class="mono small" style="margin-top:6px">Rate ensemble (n=' + st.rate_ensemble_size + ', log10 σ=' + st.rate_log10_sigma + '): '
     + 'P(prolif) = ' + st.prolif_mean.toFixed(3) + ' ± ' + st.prolif_std.toFixed(3)
     + ' [95% CI ' + st.prolif_ci95[0].toFixed(3) + '–' + st.prolif_ci95[1].toFixed(3) + '] · u=' + res.uncertainty.toFixed(2) + '</div></div>';

  h += '<div class="apl-card"><div class="apl-card-h">Comparison to published paper ' + matchBadge + '</div>'
     + '<div class="small">' + esc(pub.note || '') + '</div>'
     + '<div class="muted small" style="margin-top:6px">' + esc(pub.citation || '') + ' · Job ' + esc(job ? job.id : '') + (job && job.elapsed_s != null ? ' (' + job.elapsed_s + 's)' : '') + '</div></div>';

  if (res.cross_scale) {
    const cs = res.cross_scale;
    h += '<div class="apl-card"><div class="apl-card-h">Cross-scale molecular → logical bridge</div>'
       + '<div class="kv"><span class="k">molecular input</span><span class="mono">' + esc(cs.target_node) + ' ddG = ' + cs.ddg_kcal + ' ± ' + cs.sigma_kcal + ' kcal/mol</span>'
       + '<span class="k">folded fraction</span><span class="mono">' + cs.folded_fraction_mean.toFixed(3) + ' ± ' + cs.folded_fraction_std.toFixed(3) + '</span>'
       + '<span class="k">P(proliferative)</span><span class="mono">' + cs.prolif_mean.toFixed(3) + ' ± ' + cs.prolif_std.toFixed(3) + ' [95% CI ' + cs.prolif_ci95[0].toFixed(3) + '–' + cs.prolif_ci95[1].toFixed(3) + ']</span>'
       + '<span class="k">P(differentiated)</span><span class="mono">' + cs.diff_mean.toFixed(3) + ' · u=' + cs.uncertainty.toFixed(2) + '</span></div></div>';
  }
  h += '</div>';
  $("aplResults").innerHTML = h;
}

// -- Organism Parametric 3D Panel (Mouse & Rabbit) ---------------------------
const ORG = {
  inited: false,
  species: "mouse",
  meta: null,
  result: null,
  yaw: -0.58,
  pitch: 0.24,
  zoom: 1.0,
  dragging: false,
  lastX: 0,
  lastY: 0,
  timer: null,
  genotype: {},
};

function formatAlleleLabel(species, symbol, allele) {
  if (species === "mouse") {
    if (symbol === "Asip") return allele === "wt" ? "a/a (black)" : allele === "het" ? "A/a (agouti)" : "A/A (agouti)";
    if (symbol === "T") return allele === "wt" ? "+/+ (wt)" : "T/+ (short tail)";
    if (allele === "wt") return "+/+ (wt)";
    if (allele === "het") return "+/- (het)";
    if (allele === "hom_lof") return "-/- (LOF)";
    return allele;
  }
  // Rabbit locus labels
  if (symbol === "HMGA2") return allele === "wt" ? "+/+ (wt)" : "dw/+ (dwarf)";
  if (symbol === "TYR") {
    if (allele === "wt") return "C/C (wt)";
    if (allele === "het") return "C/c (het)";
    if (allele === "himalayan") return "c^h/c^h (Himalayan)";
    if (allele === "albino") return "c/c (albino)";
  }
  if (symbol === "MC1R") {
    if (allele === "wt") return "E/E (wt)";
    if (allele === "dominant_black") return "E^D/- (black)";
    if (allele === "recessive_red") return "e/e (fawn/red)";
  }
  if (symbol === "ASIP") {
    if (allele === "wt") return "A/A (agouti)";
    if (allele === "het") return "A/a (agouti)";
    if (allele === "self_nonagouti") return "a/a (self)";
  }
  if (symbol === "FGF5") {
    if (allele === "wt") return "L/L (normal)";
    if (allele === "het") return "L/l (carrier)";
    if (allele === "hom_lof") return "l/l (Angora)";
  }
  if (symbol === "LIPH") {
    if (allele === "wt") return "R/R (normal)";
    if (allele === "het") return "R/r (carrier)";
    if (allele === "hom_lof") return "r/r (Rex)";
  }
  if (symbol === "EAR_CARRIAGE") {
    if (allele === "erect") return "Erect (~15°)";
    if (allele === "half_lop") return "Half-lop (~55°)";
    if (allele === "full_lop") return "Full-lop (~110°)";
  }
  if (allele === "wt") return "+/+ (wt)";
  if (allele === "het") return "+/- (het)";
  if (allele === "hom_lof") return "-/- (LOF)";
  return allele;
}

async function initMouseOrganism() {
  if (ORG.inited) return;
  ORG.inited = true;
  try {
    $("orgSpecies").onchange = () => loadOrganismSpecies($("orgSpecies").value);
    $("orgSex").onchange = () => scheduleOrganismRun(true);
    $("orgEnv").onchange = () => scheduleOrganismRun(true);
    $("orgAgeSlider").oninput = () => {
      $("orgAgeVal").textContent = Number($("orgAgeSlider").value).toFixed(1) + " mo";
      scheduleOrganismRun();
    };
    $("orgResetWt").onclick = () => {
      if (!ORG.meta) return;
      ORG.meta.loci.forEach((loc) => { ORG.genotype[loc.symbol] = loc.default; });
      $("orgLociGrid").querySelectorAll("select").forEach((sel) => {
        const loc = ORG.meta.loci.find((l) => l.symbol === sel.dataset.locus);
        if (loc) sel.value = loc.default;
        sel.closest(".org-locus-item").classList.remove("mutated");
      });
      scheduleOrganismRun(true);
    };
    $("orgShowEnvelope").onchange = () => drawOrganism3D();
    $("orgShowSpine").onchange = () => drawOrganism3D();
    $("orgCam34").onclick = () => { ORG.yaw = -0.58; ORG.pitch = 0.24; ORG.zoom = 1.0; drawOrganism3D(); };
    $("orgCamSide").onclick = () => { ORG.yaw = 0.0; ORG.pitch = 0.06; ORG.zoom = 1.0; drawOrganism3D(); };
    $("orgCamTop").onclick = () => { ORG.yaw = 0.0; ORG.pitch = 1.42; ORG.zoom = 1.0; drawOrganism3D(); };

    bindOrgCanvasEvents();
    await loadOrganismSpecies($("orgSpecies") ? $("orgSpecies").value : "mouse");
  } catch (e) {
    ORG.inited = false;
    const el = $("orgMetaInfo");
    if (el) el.textContent = "· failed to load: " + e.message;
  }
}

async function loadOrganismSpecies(species) {
  const sp = species === "rabbit" ? "rabbit" : "mouse";
  ORG.species = sp;
  const meta = await api("/api/organism/meta?species=" + encodeURIComponent(sp));
  ORG.meta = meta;

  const titleEl = $("orgSpeciesTitle");
  if (titleEl) {
    titleEl.innerHTML = "<i>" + esc(meta.species) + "</i> (" + esc(meta.strain) + ")";
  }
  $("orgMetaInfo").textContent = "· " + meta.loci.length + (sp === "rabbit" ? " rabbit loci/traits" : " MGI loci") + " · Monte Carlo uncertainty";
  $("orgScopeBanner").innerHTML = "<b>Model scope &amp; provenance:</b> " + esc(meta.scope_caveat);
  const chartTitle = $("orgChartTitle");
  if (chartTitle) {
    chartTitle.textContent = sp === "rabbit"
      ? "Body Mass Growth & Aging Trajectory (0.5–120 mo, kg, shaded ±1σ band)"
      : "Body Mass Growth & Aging Trajectory (0.5–30 mo, g, shaded ±1σ band)";
  }
  const lociTitle = $("orgLociTitle");
  if (lociTitle) {
    lociTitle.textContent = sp === "rabbit" ? "Rabbit Genetic Loci & Ear Carriage" : "MGI / JAX Trait Loci";
  }

  // Sex options
  const sexSel = $("orgSex");
  sexSel.innerHTML = meta.sexes.map((s) =>
    '<option value="' + esc(s) + '"' + (s === meta.default_sex ? " selected" : "") + ">" +
    esc(s.charAt(0).toUpperCase() + s.slice(1)) + "</option>"
  ).join("");

  // Environment options
  const envSel = $("orgEnv");
  envSel.innerHTML = meta.environments.map((env) =>
    '<option value="' + esc(env.id) + '"' + (env.id === meta.default_environment ? " selected" : "") + ">" +
    esc(env.label) + "</option>"
  ).join("");

  // Age range & presets
  const slider = $("orgAgeSlider");
  slider.min = String(meta.age_range.min);
  slider.max = String(meta.age_range.max);
  slider.step = "0.5";
  slider.value = String(meta.age_range.default);
  $("orgAgeVal").textContent = Number(meta.age_range.default).toFixed(1) + " mo";

  const presetsEl = $("orgPresets");
  if (presetsEl) {
    presetsEl.innerHTML = meta.life_stages.map((st) => {
      const shortLbl = st.label.replace("Young Adult", "Young").replace("Middle-Aged", "Middle");
      return '<button class="btn small" data-org-age="' + esc(String(st.age_months)) + '" title="' + esc(st.note || "") + '">' +
        esc(shortLbl + " " + st.age_months + "m") + "</button>";
    }).join("");
    presetsEl.querySelectorAll("[data-org-age]").forEach((btn) => {
      btn.onclick = () => {
        const a = Number(btn.dataset.orgAge);
        slider.value = String(a);
        $("orgAgeVal").textContent = a.toFixed(1) + " mo";
        scheduleOrganismRun(true);
      };
    });
  }

  // Loci controls
  const grid = $("orgLociGrid");
  ORG.genotype = {};
  grid.innerHTML = meta.loci.map((loc) => {
    ORG.genotype[loc.symbol] = loc.default;
    const opts = loc.alleles.map((a) => {
      const lbl = formatAlleleLabel(sp, loc.symbol, a);
      return '<option value="' + esc(a) + '"' + (a === loc.default ? " selected" : "") + ">" + esc(lbl) + "</option>";
    }).join("");
    const tip = loc.name + " — " + loc.phenotype + " [" + loc.citation + "]";
    return '<div class="org-locus-item" data-locus="' + esc(loc.symbol) + '" title="' + esc(tip) + '">' +
      '<div class="org-locus-lbl"><span class="org-locus-sym">' + esc(loc.symbol) + "</span>" +
      '<span class="org-locus-cat">' + esc(loc.category) + "</span></div>" +
      '<select data-locus="' + esc(loc.symbol) + '">' + opts + "</select></div>";
  }).join("");

  grid.querySelectorAll("select").forEach((sel) => {
    sel.onchange = () => {
      const sym = sel.dataset.locus;
      ORG.genotype[sym] = sel.value;
      const loc = ORG.meta.loci.find((l) => l.symbol === sym);
      sel.closest(".org-locus-item").classList.toggle("mutated", loc && sel.value !== loc.default);
      scheduleOrganismRun(true);
    };
  });

  await runOrganism();
}

function bindOrgCanvasEvents() {
  const cv = $("orgCanvas");
  if (!cv) return;
  cv.onmousedown = (e) => { ORG.dragging = true; ORG.lastX = e.clientX; ORG.lastY = e.clientY; };
  window.addEventListener("mousemove", (e) => {
    if (!ORG.dragging) return;
    const dx = e.clientX - ORG.lastX, dy = e.clientY - ORG.lastY;
    ORG.lastX = e.clientX; ORG.lastY = e.clientY;
    ORG.yaw += dx * 0.01;
    ORG.pitch = Math.max(-0.2, Math.min(1.48, ORG.pitch + dy * 0.01));
    drawOrganism3D();
  });
  window.addEventListener("mouseup", () => { ORG.dragging = false; });
  cv.onwheel = (e) => {
    e.preventDefault();
    ORG.zoom = Math.max(0.55, Math.min(2.2, ORG.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    drawOrganism3D();
  };
}

function scheduleOrganismRun(immediate) {
  if (ORG.timer) clearTimeout(ORG.timer);
  if (immediate) return runOrganism();
  ORG.timer = setTimeout(runOrganism, 55);
}

async function runOrganism() {
  try {
    const payload = {
      species: ORG.species,
      sex: $("orgSex").value,
      age_months: Number($("orgAgeSlider").value),
      environment: $("orgEnv").value,
      genotype: { ...ORG.genotype },
      n_samples: 200,
    };
    const r = await api("/api/organism/run", payload);
    ORG.result = r.result;
    renderOrganismResult(r.result);
  } catch (e) {
    toast("Organism model error: " + e.message, false);
  }
}

function renderOrganismResult(res) {
  const isRabbit = (res.species_id || ORG.species) === "rabbit";
  const stageLbl = res.life_stage.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  $("orgStageChip").textContent = stageLbl + " · " + res.age_months.toFixed(1) + " mo";
  $("orgCoatText").textContent = res.coat_phenotype;

  const m = res.measurements;
  const rows = isRabbit
    ? [
        [
          "Body Mass",
          (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg",
          "90% CI: " + (m.body_mass_g.p05 / 1000).toFixed(2) + "–" + (m.body_mass_g.p95 / 1000).toFixed(2) + " kg",
        ],
        [
          "Body Length",
          m.body_length_mm.mean.toFixed(1) + " ± " + m.body_length_mm.std.toFixed(1) + " mm",
          "Nose-to-rump · Hindlimb: " + m.hindlimb_length_mm.mean.toFixed(0) + " mm",
        ],
        [
          "Ear Length & Lop",
          m.ear_length_mm.mean.toFixed(1) + " ± " + m.ear_length_mm.std.toFixed(1) + " mm",
          "Carriage angle: " + m.ear_lop_angle_deg.mean.toFixed(0) + "°",
        ],
        [
          "Trunk Girth",
          m.trunk_girth_mm.mean.toFixed(1) + " ± " + m.trunk_girth_mm.std.toFixed(1) + " mm",
          "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%",
        ],
        [
          "Lean Mass",
          (m.lean_mass_g.mean / 1000).toFixed(2) + " ± " + (m.lean_mass_g.std / 1000).toFixed(2) + " kg",
          "Fat-free mass · Tail: " + m.tail_length_mm.mean.toFixed(0) + " mm",
        ],
        [
          "Kyphosis / Fur",
          m.kyphosis_index.mean.toFixed(3) + " / " + m.fur_length_mm.mean.toFixed(1) + " mm",
          "Spine curvature / pelage",
        ],
      ]
    : [
        ["Body Mass", m.body_mass_g.mean.toFixed(1) + " ± " + m.body_mass_g.std.toFixed(1) + " g", "90% CI: " + m.body_mass_g.p05.toFixed(1) + "–" + m.body_mass_g.p95.toFixed(1) + " g"],
        ["Body Length", m.body_length_mm.mean.toFixed(1) + " ± " + m.body_length_mm.std.toFixed(1) + " mm", "Nose-to-rump"],
        ["Tail Length", m.tail_length_mm.mean.toFixed(1) + " ± " + m.tail_length_mm.std.toFixed(1) + " mm", "90% CI: " + m.tail_length_mm.p05.toFixed(1) + "–" + m.tail_length_mm.p95.toFixed(1) + " mm"],
        ["Trunk Girth", m.trunk_girth_mm.mean.toFixed(1) + " ± " + m.trunk_girth_mm.std.toFixed(1) + " mm", "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%"],
        ["Lean Mass", m.lean_mass_g.mean.toFixed(1) + " ± " + m.lean_mass_g.std.toFixed(1) + " g", "Fat-free mass"],
        ["Kyphosis / Fur", m.kyphosis_index.mean.toFixed(3) + " / " + m.fur_length_mm.mean.toFixed(1) + " mm", "Spine curvature / pelage"],
      ];

  $("orgMetricsTable").innerHTML = rows.map(([k, v, ci]) =>
    '<div class="org-metric"><div class="org-metric-k">' + esc(k) + '</div><div class="org-metric-v">' + esc(v) + '</div><div class="org-metric-ci">' + esc(ci) + "</div></div>"
  ).join("");

  const sigs = res.uncertainty_signals || [];
  $("orgSignalsBar").innerHTML = sigs.map((s) =>
    '<span class="org-sig-chip" title="' + esc(JSON.stringify(s.details || {})) + '">' +
    esc(s.kind.replace(/_/g, " ")) + ": " + Number(s.raw).toFixed(1) + " " + esc(s.units) + "</span>"
  ).join("");

  drawGrowthChart(res.growth_curve || [], res.age_months, m.body_mass_g.mean, isRabbit);
  drawOrganism3D();
}

function drawGrowthChart(curve, curAge, curMassG, isRabbit) {
  if (!curve.length) return;
  const W = 460, H = 145, pl = 42, pr = 12, pt = 10, pb = 22;
  const maxAge = isRabbit ? 120.0 : 30.0;
  const scaleMass = isRabbit ? 1 / 1000.0 : 1.0;
  const unitLbl = isRabbit ? "kg" : "g";
  const maxMass = Math.max(
    isRabbit ? 5.2 : 45,
    ...curve.map((p) => (p.mass_mean_g + p.mass_std_g) * scaleMass * 1.12)
  );
  const xOf = (a) => pl + (a / maxAge) * (W - pl - pr);
  const yOf = (mv) => H - pb - (mv / maxMass) * (H - pt - pb);

  const upper = curve.map((p) => xOf(p.age_months).toFixed(1) + "," + yOf((p.mass_mean_g + p.mass_std_g) * scaleMass).toFixed(1));
  const lower = [...curve].reverse().map((p) => xOf(p.age_months).toFixed(1) + "," + yOf(Math.max(0, p.mass_mean_g - p.mass_std_g) * scaleMass).toFixed(1));
  const bandPts = upper.concat(lower).join(" ");
  const meanLine = curve.map((p) => xOf(p.age_months).toFixed(1) + "," + yOf(p.mass_mean_g * scaleMass).toFixed(1)).join(" ");

  const curX = xOf(curAge), curY = yOf(curMassG * scaleMass);
  let svg = '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">';
  for (let i = 0; i <= 3; i++) {
    const mv = (maxMass * i) / 3;
    const y = yOf(mv);
    svg += '<line x1="' + pl + '" y1="' + y.toFixed(1) + '" x2="' + (W - pr) + '" y2="' + y.toFixed(1) + '" stroke="rgba(255,255,255,0.08)"/>';
    const txt = isRabbit ? mv.toFixed(1) + unitLbl : Math.round(mv) + unitLbl;
    svg += '<text x="' + (pl - 4) + '" y="' + (y + 3).toFixed(1) + '" text-anchor="end" fill="#8b98a5" font-size="9">' + txt + "</text>";
  }
  const xTicks = isRabbit ? [1, 8, 24, 48, 72, 96, 120] : [1, 6, 12, 18, 24, 30];
  xTicks.forEach((a) => {
    const x = xOf(a);
    svg += '<text x="' + x.toFixed(1) + '" y="' + (H - 5) + '" text-anchor="middle" fill="#8b98a5" font-size="9">' + a + "m</text>";
  });
  svg += '<polygon points="' + bandPts + '" fill="rgba(63,193,176,0.22)" stroke="none"/>';
  svg += '<polyline points="' + meanLine + '" fill="none" stroke="#3fc1b0" stroke-width="2.2"/>';
  svg += '<line x1="' + curX.toFixed(1) + '" y1="' + pt + '" x2="' + curX.toFixed(1) + '" y2="' + (H - pb) + '" stroke="#f0c060" stroke-dasharray="3,3" stroke-width="1.2"/>';
  svg += '<circle cx="' + curX.toFixed(1) + '" cy="' + curY.toFixed(1) + '" r="4.5" fill="#f0c060" stroke="#10141a" stroke-width="1.5"/>';
  svg += "</svg>";
  $("orgGrowthChart").innerHTML = svg;
}

function drawMouse3D() {
  return drawOrganism3D();
}

function drawOrganism3D() {
  const cv = $("orgCanvas");
  if (!cv || !ORG.result) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const isRabbit = (ORG.result.species_id || ORG.species) === "rabbit";

  // Subtle studio radial background
  const bgGrad = ctx.createRadialGradient(W * 0.5, H * 0.45, 30, W * 0.5, H * 0.5, W * 0.7);
  bgGrad.addColorStop(0, "#1b242d");
  bgGrad.addColorStop(1, "#0d1217");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, W, H);

  const gMean = ORG.result.geometry.mean;
  const gPlus = ORG.result.geometry.plus_1sigma;
  const gMinus = ORG.result.geometry.minus_1sigma;
  const showEnv = $("orgShowEnvelope") && $("orgShowEnvelope").checked;
  const showSpine = $("orgShowSpine") && $("orgShowSpine").checked;

  // Species-specific fixed reference camera framing (so growth & mutations visually change scale!)
  const cx = isRabbit ? 205 : 32;
  const cy = isRabbit ? 102 : 18;
  const cz = 0;
  const cyaw = Math.cos(ORG.yaw), syaw = Math.sin(ORG.yaw);
  const cpitch = Math.cos(ORG.pitch), spitch = Math.sin(ORG.pitch);
  const baseScale = (isRabbit ? 0.68 : 2.65) * ORG.zoom;
  const fov = isRabbit ? 1800 : 560;

  function toCam(x, y, z) {
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const x1 = dx * cyaw - dz * syaw;
    const z1 = dx * syaw + dz * cyaw;
    const y2 = dy * cpitch - z1 * spitch;
    const z2 = dy * spitch + z1 * cpitch;
    return [x1, y2, z2];
  }

  function project(x, y, z) {
    const [x1, y2, z2] = toCam(x, y, z);
    const persp = fov / (fov - z2 * 0.9);
    return {
      sx: W * (isRabbit ? 0.50 : 0.54) + x1 * baseScale * persp,
      sy: H * (isRabbit ? 0.66 : 0.62) - y2 * baseScale * persp,
      z: z2,
      scale: baseScale * persp,
    };
  }

  // 1. Ground reference grid (y = 0)
  ctx.strokeStyle = "rgba(139,152,165,0.14)";
  ctx.lineWidth = 1;
  const gxMin = isRabbit ? -150 : -100, gxMax = isRabbit ? 550 : 120, gStep = isRabbit ? 50 : 20;
  const gzLim = isRabbit ? 200 : 60;
  for (let gx = gxMin; gx <= gxMax; gx += gStep) {
    const a = project(gx, 0, -gzLim), b = project(gx, 0, gzLim);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }
  for (let gz = -gzLim; gz <= gzLim; gz += gStep) {
    const a = project(gxMin, 0, gz), b = project(gxMax, 0, gz);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }

  // Soft ground shadow
  const shC = project(gMean.body_length_mm * 0.45, 0.2, 0);
  ctx.save();
  ctx.fillStyle = "rgba(0,0,0,0.38)";
  ctx.beginPath();
  ctx.ellipse(
    shC.sx, shC.sy,
    gMean.body_length_mm * 0.48 * shC.scale,
    Math.max(8, gMean.torso_radius_z_mm * 1.15 * shC.scale * (0.35 + 0.65 * Math.abs(spitch))),
    0, 0, Math.PI * 2
  );
  ctx.fill();
  ctx.restore();

  // Helper to project an ellipsoid segment into a shaded 2D ellipse
  function drawSegment(seg, mode) {
    const p = project(seg.center[0], seg.center[1], seg.center[2]);
    const axX = project(seg.center[0] + seg.radii[0], seg.center[1], seg.center[2]);
    const axY = project(seg.center[0], seg.center[1] + seg.radii[1], seg.center[2]);
    const axZ = project(seg.center[0], seg.center[1], seg.center[2] + seg.radii[2]);
    const vx = [axX.sx - p.sx, axX.sy - p.sy];
    const vy = [axY.sx - p.sx, axY.sy - p.sy];
    const vz = [axZ.sx - p.sx, axZ.sy - p.sy];

    const m00 = vx[0] * vx[0] + vy[0] * vy[0] + vz[0] * vz[0];
    const m01 = vx[0] * vx[1] + vy[0] * vy[1] + vz[0] * vz[1];
    const m11 = vx[1] * vx[1] + vy[1] * vy[1] + vz[1] * vz[1];
    const tr = m00 + m11;
    const det = Math.max(0, m00 * m11 - m01 * m01);
    const disc = Math.sqrt(Math.max(0, tr * tr * 0.25 - det));
    const rx = Math.max(1.5, Math.sqrt(Math.max(1, tr * 0.5 + disc)));
    const ry = Math.max(1.5, Math.sqrt(Math.max(1, tr * 0.5 - disc)));
    const ang = 0.5 * Math.atan2(2 * m01, m00 - m11);

    ctx.save();
    ctx.translate(p.sx, p.sy);
    ctx.rotate(ang);

    if (mode === "plus_env") {
      ctx.fillStyle = "rgba(63,193,176,0.09)";
      ctx.strokeStyle = "rgba(100,226,210,0.48)";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }
    if (mode === "minus_env") {
      ctx.strokeStyle = "rgba(240,192,96,0.45)";
      ctx.lineWidth = 1.0;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      return;
    }

    const [r, g, b] = seg.color_rgb;
    const isRex = isRabbit && gMean.fur_style === "rex" && !seg.name.startsWith("eye_");
    const hiBoost = isRex ? 1.42 : 1.32;
    const grad = ctx.createRadialGradient(-rx * 0.28, -ry * 0.34, Math.min(rx, ry) * 0.08, 0, 0, Math.max(rx, ry) * 1.15);
    const hiR = Math.min(255, Math.round(r * hiBoost + 26));
    const hiG = Math.min(255, Math.round(g * hiBoost + 26));
    const hiB = Math.min(255, Math.round(b * hiBoost + 26));
    const loR = Math.max(0, Math.round(r * 0.52));
    const loG = Math.max(0, Math.round(g * 0.52));
    const loB = Math.max(0, Math.round(b * 0.52));
    grad.addColorStop(0, "rgb(" + hiR + "," + hiG + "," + hiB + ")");
    grad.addColorStop(0.58, "rgb(" + r + "," + g + "," + b + ")");
    grad.addColorStop(1, "rgb(" + loR + "," + loG + "," + loB + ")");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    if (seg.name.startsWith("eye_")) {
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.beginPath();
      ctx.arc(-rx * 0.28, -ry * 0.28, Math.max(1.2, rx * 0.28), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // 2. Render +1sigma outer uncertainty envelope
  const envNames = isRabbit
    ? new Set(["pelvis", "abdomen", "thorax", "head", "snout", "ear_l_1", "ear_l_3", "ear_r_1", "ear_r_3"])
    : new Set(["pelvis", "abdomen", "thorax", "head", "snout"]);
  if (showEnv) {
    gPlus.segments.filter((s) => envNames.has(s.name)).forEach((s) => drawSegment(s, "plus_env"));
  }

  // 3. Depth-sorted mean segments
  const sortedSegs = gMean.segments
    .map((s) => ({ seg: s, z: toCam(s.center[0], s.center[1], s.center[2])[2] }))
    .sort((a, b) => a.z - b.z);
  sortedSegs.forEach(({ seg }) => drawSegment(seg, "mean"));

  // 4. Fur / Angora wool indicator
  if (isRabbit && gMean.fur_style === "angora") {
    ctx.strokeStyle = "rgba(" + gMean.coat_rgb.join(",") + ",0.65)";
    ctx.lineWidth = 1.4;
    for (let i = 1; i < gMean.spine_points.length - 1; i++) {
      const pt = gMean.spine_points[i];
      for (const dz of [-0.55, 0, 0.55]) {
        const zOff = dz * gMean.torso_radius_z_mm;
        const yTop = pt[1] + gMean.torso_radius_y_mm * (0.85 - 0.25 * Math.abs(dz));
        const p0 = project(pt[0], yTop, zOff);
        const p1 = project(pt[0] - 18, yTop + (gMean.fur_length_mm - 26) * 0.45, zOff * 1.18);
        ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
      }
    }
  } else if (!isRabbit && gMean.fur_length_mm > 8.0) {
    ctx.strokeStyle = "rgba(" + gMean.coat_rgb.join(",") + ",0.55)";
    ctx.lineWidth = 1.1;
    for (let i = 1; i < gMean.spine_points.length - 3; i++) {
      const pt = gMean.spine_points[i];
      const p0 = project(pt[0], pt[1] + gMean.torso_radius_y_mm * 0.85, 0);
      const p1 = project(pt[0] - 4, pt[1] + gMean.torso_radius_y_mm * 0.85 + (gMean.fur_length_mm - 5.5), 0);
      ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
    }
  }

  // 5. Whiskers on snout (curled/short for Rex rabbit!)
  const snoutSeg = gMean.segments.find((s) => s.name === "snout");
  if (snoutSeg) {
    const [sx, sy, sz] = snoutSeg.center;
    ctx.strokeStyle = "rgba(215,225,235,0.52)";
    ctx.lineWidth = 0.95;
    const isRex = isRabbit && gMean.fur_style === "rex";
    const wLen = isRabbit ? (isRex ? 22 : 52) : 16;
    const wBaseZ = isRabbit ? 12 : 3;
    const wOffX = isRabbit ? 8 : 2;
    [-1, 1].forEach((sgn) => {
      [-1, 0, 1].forEach((dy) => {
        const a = project(sx + wOffX, sy + dy * (isRabbit ? 4.5 : 1.2), sz + sgn * wBaseZ);
        const b = project(sx + wOffX + (isRabbit ? 18 : 6), sy + dy * (isRabbit ? 14 : 4.2), sz + sgn * wLen);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        if (isRex) {
          const mid = project(sx + wOffX + 9, sy + dy * 10 + 5, sz + sgn * (wLen * 0.65));
          ctx.quadraticCurveTo(mid.sx, mid.sy, b.sx, b.sy);
        } else {
          ctx.lineTo(b.sx, b.sy);
        }
        ctx.stroke();
      });
    });
  }

  // 6. Optional -1sigma inner contour + spine/kyphosis centerline
  if (showEnv) {
    gMinus.segments.filter((s) => s.name === "abdomen" || s.name === "head").forEach((s) => drawSegment(s, "minus_env"));
  }
  if (showSpine && gMean.spine_points.length) {
    ctx.save();
    ctx.strokeStyle = "rgba(240,192,96,0.75)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    gMean.spine_points.forEach((pt, i) => {
      const p = project(pt[0], pt[1], pt[2]);
      if (i === 0) ctx.moveTo(p.sx, p.sy);
      else ctx.lineTo(p.sx, p.sy);
    });
    ctx.stroke();
    ctx.restore();
  }

  // 7. HUD scale bar & legend
  const sbMm = isRabbit ? 100 : 50;
  const sbLenPx = sbMm * baseScale;
  ctx.strokeStyle = "#8b98a5";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(16, H - 18);
  ctx.lineTo(16 + sbLenPx, H - 18);
  ctx.moveTo(16, H - 22); ctx.lineTo(16, H - 14);
  ctx.moveTo(16 + sbLenPx, H - 22); ctx.lineTo(16 + sbLenPx, H - 14);
  ctx.stroke();
  ctx.fillStyle = "#b8c7d4";
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.fillText(sbMm + " mm", 16 + sbLenPx + 6, H - 14);

  ctx.fillStyle = "#dfe6ec";
  ctx.font = "600 12px Inter, system-ui, sans-serif";
  const hdrTitle = isRabbit
    ? "Oryctolagus cuniculus (Rabbit) · " + ORG.result.sex + " · " + ORG.result.age_months.toFixed(1) + " mo"
    : "Mus musculus (C57BL/6J) · " + ORG.result.sex + " · " + ORG.result.age_months.toFixed(1) + " mo";
  ctx.fillText(hdrTitle, 14, 22);

  ctx.fillStyle = "#8b98a5";
  ctx.font = "11px JetBrains Mono, monospace";
  const m = ORG.result.measurements;
  const hudLine = isRabbit
    ? "Mass: " + (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg  |  " +
      "L: " + m.body_length_mm.mean.toFixed(0) + " mm  |  Ears: " + m.ear_length_mm.mean.toFixed(0) + " mm (" + m.ear_lop_angle_deg.mean.toFixed(0) + "°)"
    : "Mass: " + m.body_mass_g.mean.toFixed(1) + " ± " + m.body_mass_g.std.toFixed(1) + " g  |  " +
      "L: " + m.body_length_mm.mean.toFixed(1) + " mm  |  Tail: " + m.tail_length_mm.mean.toFixed(1) + " mm";
  ctx.fillText(hudLine, 14, 39);
  if (showEnv) {
    ctx.fillStyle = "rgba(100,226,210,0.85)";
    ctx.fillText("Dashed cyan: +1σ outer envelope   ·   Dashed gold: -1σ & spine", 14, 54);
  }
}
