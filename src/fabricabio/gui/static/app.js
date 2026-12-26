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

// -- Organism Parametric 3D Panel (Mouse & Rabbit + WebGL HD + Birth->Death) -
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
  // WebGL HD renderer state
  gl: null,
  glProg: null,
  glLineProg: null,
  glChecked: false,
  renderMode: "init",
  // Cutaway / X-Ray & live physiological animation state
  viewMode: "surface",
  skinOpacity: 0.28,
  showSkeleton: true,
  showOrgans: true,
  liveAnim: true,
  animRaf: null,
  animStartMs: performance.now(),
  lifespanAnatomyCache: {},
  lifespanAnatomyPending: null,
  // Birth->Death lifespan playback state
  lifespan: null,
  lifespanFrame: 0,
  lifespanPlaying: false,
  lifespanTimer: null,
  // Interactive organ/region picking & bidirectional genome-tree linking
  selectedRegion: null,
  selectedHitPoint: null,
  downX: 0,
  downY: 0,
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
    $("orgSpecies").onchange = () => { stopLifespanPlayback(true); loadOrganismSpecies($("orgSpecies").value); };
    $("orgSex").onchange = () => { stopLifespanPlayback(true); scheduleOrganismRun(true); };
    $("orgEnv").onchange = () => { stopLifespanPlayback(true); scheduleOrganismRun(true); };
    $("orgAgeSlider").oninput = () => {
      stopLifespanPlayback(true);
      $("orgAgeVal").textContent = Number($("orgAgeSlider").value).toFixed(1) + " mo";
      scheduleOrganismRun();
    };
    $("orgResetWt").onclick = () => {
      if (!ORG.meta) return;
      stopLifespanPlayback(true);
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
    document.querySelectorAll("[data-org-view]").forEach((btn) => {
      btn.onclick = () => {
        ORG.viewMode = btn.dataset.orgView || "surface";
        document.querySelectorAll("[data-org-view]").forEach((b) => b.classList.toggle("on", b === btn));
        _syncOrgAnimLoop();
        if (ORG.lifespan && ORG.viewMode !== "surface") _ensureLifespanFrameAnatomy();
        drawOrganism3D();
      };
    });
    if ($("orgSkinOpacity")) {
      $("orgSkinOpacity").oninput = () => {
        ORG.skinOpacity = Number($("orgSkinOpacity").value);
        if ($("orgSkinOpacityVal")) $("orgSkinOpacityVal").textContent = Math.round(ORG.skinOpacity * 100) + "%";
        drawOrganism3D();
      };
    }
    if ($("orgShowSkeleton")) {
      $("orgShowSkeleton").onchange = () => { ORG.showSkeleton = $("orgShowSkeleton").checked; drawOrganism3D(); };
    }
    if ($("orgShowOrgans")) {
      $("orgShowOrgans").onchange = () => { ORG.showOrgans = $("orgShowOrgans").checked; drawOrganism3D(); };
    }
    if ($("orgLiveAnim")) {
      $("orgLiveAnim").onchange = () => { ORG.liveAnim = $("orgLiveAnim").checked; _syncOrgAnimLoop(); drawOrganism3D(); };
    }
    $("orgCam34").onclick = () => { ORG.yaw = -0.58; ORG.pitch = 0.24; ORG.zoom = 1.0; drawOrganism3D(); };
    $("orgCamSide").onclick = () => { ORG.yaw = 0.0; ORG.pitch = 0.06; ORG.zoom = 1.0; drawOrganism3D(); };
    $("orgCamTop").onclick = () => { ORG.yaw = 0.0; ORG.pitch = 1.42; ORG.zoom = 1.0; drawOrganism3D(); };

    // Birth->Death lifespan controls
    if ($("orgLifespanRunBtn")) $("orgLifespanRunBtn").onclick = runOrganismLifespan;
    if ($("orgLifespanSavedSelect")) {
      $("orgLifespanSavedSelect").onchange = () => {
        const id = $("orgLifespanSavedSelect").value;
        if (id) loadSavedLifespan(id);
      };
    }
    if ($("orgLifespanPlayBtn")) $("orgLifespanPlayBtn").onclick = toggleLifespanPlay;
    if ($("orgLifespanExitBtn")) $("orgLifespanExitBtn").onclick = () => stopLifespanPlayback(true);
    if ($("orgLifespanSlider")) {
      $("orgLifespanSlider").oninput = () => {
        ORG.lifespanFrame = Number($("orgLifespanSlider").value);
        renderLifespanFrame();
      };
    }
    if ($("orgLifespanObjBtn")) {
      $("orgLifespanObjBtn").onclick = () => {
        if (!ORG.lifespan) return;
        const url = "/api/organism/lifespan/export_obj?id=" + encodeURIComponent(ORG.lifespan.id) + "&frame=" + ORG.lifespanFrame;
        window.open(url, "_blank");
      };
    }

    bindOrgCanvasEvents();
    initGenomeRefPanel();
    await loadOrganismSpecies($("orgSpecies") ? $("orgSpecies").value : "mouse");
    await refreshLifespanSavedList();
  } catch (e) {
    ORG.inited = false;
    const el = $("orgMetaInfo");
    if (el) el.textContent = "· failed to load: " + e.message;
  }
}

const ORG_VALID_SPECIES = ["mouse", "rabbit", "cat", "horse", "human"];
function _normOrgSpecies(sp) {
  return ORG_VALID_SPECIES.includes(sp) ? sp : "mouse";
}
function _orgUsesKg(sp) {
  return sp !== "mouse";
}

async function loadOrganismSpecies(species) {
  const sp = _normOrgSpecies(species);
  ORG.species = sp;
  const meta = await api("/api/organism/meta?species=" + encodeURIComponent(sp));
  ORG.meta = meta;

  const titleEl = $("orgSpeciesTitle");
  if (titleEl) {
    titleEl.innerHTML = "<i>" + esc(meta.species) + "</i> (" + esc(meta.strain) + ")";
  }
  const lociUnit = sp === "mouse" ? " MGI loci" : (" " + sp + " loci");
  $("orgMetaInfo").textContent = "· " + meta.loci.length + lociUnit + " · HD 3D Mesh";
  $("orgScopeBanner").innerHTML = "<b>Model scope &amp; provenance:</b> " + esc(meta.scope_caveat);
  const chartTitle = $("orgChartTitle");
  if (chartTitle) {
    const rng = meta.age_range;
    const u = _orgUsesKg(sp) ? "kg" : "g";
    chartTitle.textContent = "Body Mass Growth & Aging Trajectory (" + rng.min + "–" + rng.max + " mo, " + u + ", shaded ±1σ band)";
  }
  const lociTitle = $("orgLociTitle");
  if (lociTitle) {
    const ltMap = { mouse: "MGI / JAX Trait Loci", rabbit: "Rabbit Genetic Loci & Ear Carriage", cat: "Feline Genetic Loci (Felis catus)", horse: "Equine Genetic Loci (Equus caballus)", human: "Human Genetic Loci (Homo sapiens)" };
    lociTitle.textContent = ltMap[sp] || "Genetic Trait Loci";
  }

  const sexSel = $("orgSex");
  sexSel.innerHTML = meta.sexes.map((s) =>
    '<option value="' + esc(s) + '"' + (s === meta.default_sex ? " selected" : "") + ">" +
    esc(s.charAt(0).toUpperCase() + s.slice(1)) + "</option>"
  ).join("");

  const envSel = $("orgEnv");
  envSel.innerHTML = meta.environments.map((env) =>
    '<option value="' + esc(env.id) + '"' + (env.id === meta.default_environment ? " selected" : "") + ">" +
    esc(env.label) + "</option>"
  ).join("");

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
        stopLifespanPlayback(true);
        const a = Number(btn.dataset.orgAge);
        slider.value = String(a);
        $("orgAgeVal").textContent = a.toFixed(1) + " mo";
        scheduleOrganismRun(true);
      };
    });
  }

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
      stopLifespanPlayback(true);
      const sym = sel.dataset.locus;
      ORG.genotype[sym] = sel.value;
      const loc = ORG.meta.loci.find((l) => l.symbol === sym);
      sel.closest(".org-locus-item").classList.toggle("mutated", loc && sel.value !== loc.default);
      scheduleOrganismRun(true);
    };
  });

  await Promise.all([runOrganism(), loadGenomeRefSpecies(sp)]);
  if (typeof onOncologySpeciesChanged === "function") onOncologySpeciesChanged(sp);
}

function bindOrgCanvasEvents() {
  const cv = $("orgCanvas");
  if (!cv) return;
  cv.onmousedown = (e) => {
    ORG.dragging = true;
    ORG.downX = e.clientX;
    ORG.downY = e.clientY;
    ORG.lastX = e.clientX;
    ORG.lastY = e.clientY;
  };
  window.addEventListener("mousemove", (e) => {
    if (!ORG.dragging) return;
    const dx = e.clientX - ORG.lastX, dy = e.clientY - ORG.lastY;
    ORG.lastX = e.clientX; ORG.lastY = e.clientY;
    ORG.yaw += dx * 0.01;
    ORG.pitch = Math.max(-0.2, Math.min(1.48, ORG.pitch + dy * 0.01));
    drawOrganism3D();
  });
  window.addEventListener("mouseup", (e) => {
    if (!ORG.dragging) return;
    ORG.dragging = false;
    if (Math.hypot(e.clientX - ORG.downX, e.clientY - ORG.downY) < 5) {
      const rect = cv.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
        _pickOrganismAt(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
      }
    }
  });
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
  const sp = _normOrgSpecies(res.species_id || ORG.species);
  const isKg = _orgUsesKg(sp);
  const stageLbl = res.life_stage.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  $("orgStageChip").textContent = stageLbl + " · " + res.age_months.toFixed(1) + " mo";
  $("orgCoatText").textContent = res.coat_phenotype;

  const m = res.measurements;
  const rows = sp === "rabbit"
    ? [
        ["Body Mass", (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg", "90% CI: " + (m.body_mass_g.p05 / 1000).toFixed(2) + "–" + (m.body_mass_g.p95 / 1000).toFixed(2) + " kg"],
        ["Body Length", m.body_length_mm.mean.toFixed(1) + " ± " + m.body_length_mm.std.toFixed(1) + " mm", "Nose-to-rump · Hindlimb: " + m.hindlimb_length_mm.mean.toFixed(0) + " mm"],
        ["Ear Length & Lop", m.ear_length_mm.mean.toFixed(1) + " ± " + m.ear_length_mm.std.toFixed(1) + " mm", "Carriage angle: " + m.ear_lop_angle_deg.mean.toFixed(0) + "°"],
        ["Trunk Girth", m.trunk_girth_mm.mean.toFixed(1) + " ± " + m.trunk_girth_mm.std.toFixed(1) + " mm", "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%"],
        ["Lean Mass", (m.lean_mass_g.mean / 1000).toFixed(2) + " ± " + (m.lean_mass_g.std / 1000).toFixed(2) + " kg", "Fat-free mass · Tail: " + m.tail_length_mm.mean.toFixed(0) + " mm"],
        ["Kyphosis / Fur", m.kyphosis_index.mean.toFixed(3) + " / " + m.fur_length_mm.mean.toFixed(1) + " mm", "Spine curvature / pelage"],
      ]
    : sp === "cat"
    ? [
        ["Body Mass", (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg", "90% CI: " + (m.body_mass_g.p05 / 1000).toFixed(2) + "–" + (m.body_mass_g.p95 / 1000).toFixed(2) + " kg"],
        ["Body Length", m.body_length_mm.mean.toFixed(1) + " ± " + m.body_length_mm.std.toFixed(1) + " mm", "Hindlimb: " + m.hindlimb_length_mm.mean.toFixed(0) + " mm"],
        ["Tail Length", m.tail_length_mm.mean.toFixed(1) + " ± " + m.tail_length_mm.std.toFixed(1) + " mm", "Ear: " + m.ear_length_mm.mean.toFixed(0) + " mm"],
        ["Trunk Girth", m.trunk_girth_mm.mean.toFixed(1) + " ± " + m.trunk_girth_mm.std.toFixed(1) + " mm", "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%"],
        ["Lean Mass", (m.lean_mass_g.mean / 1000).toFixed(2) + " ± " + (m.lean_mass_g.std / 1000).toFixed(2) + " kg", "Fat-free mass"],
        ["Kyphosis / Coat", m.kyphosis_index.mean.toFixed(3) + " / " + m.fur_length_mm.mean.toFixed(1) + " mm", "Spine curvature / fur length"],
      ]
    : sp === "horse"
    ? [
        ["Body Mass", (m.body_mass_g.mean / 1000).toFixed(1) + " ± " + (m.body_mass_g.std / 1000).toFixed(1) + " kg", "90% CI: " + (m.body_mass_g.p05 / 1000).toFixed(0) + "–" + (m.body_mass_g.p95 / 1000).toFixed(0) + " kg"],
        ["Withers Height", (m.withers_height_mm.mean / 10).toFixed(1) + " ± " + (m.withers_height_mm.std / 10).toFixed(1) + " cm", "Body len: " + (m.body_length_mm.mean / 10).toFixed(0) + " cm"],
        ["Heart Girth", (m.trunk_girth_mm.mean / 10).toFixed(1) + " ± " + (m.trunk_girth_mm.std / 10).toFixed(1) + " cm", "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%"],
        ["Lean Mass", (m.lean_mass_g.mean / 1000).toFixed(1) + " ± " + (m.lean_mass_g.std / 1000).toFixed(1) + " kg", "Hindlimb: " + (m.hindlimb_length_mm.mean / 10).toFixed(0) + " cm"],
        ["Gait Phenotype", res.gait_phenotype || "Standard", "DMRT3 gait locus"],
        ["Kyphosis / Tail", m.kyphosis_index.mean.toFixed(3) + " / " + (m.tail_length_mm.mean / 10).toFixed(0) + " cm", "Back profile / tail length"],
      ]
    : sp === "human"
    ? [
        ["Body Mass", (m.body_mass_g.mean / 1000).toFixed(1) + " ± " + (m.body_mass_g.std / 1000).toFixed(1) + " kg", "90% CI: " + (m.body_mass_g.p05 / 1000).toFixed(1) + "–" + (m.body_mass_g.p95 / 1000).toFixed(1) + " kg"],
        ["Stature", (m.body_length_mm.mean / 10).toFixed(1) + " ± " + (m.body_length_mm.std / 10).toFixed(1) + " cm", "Leg: " + (m.hindlimb_length_mm.mean / 10).toFixed(0) + " cm · Arm: " + (m.forelimb_length_mm.mean / 10).toFixed(0) + " cm"],
        ["Chest Girth", (m.trunk_girth_mm.mean / 10).toFixed(1) + " ± " + (m.trunk_girth_mm.std / 10).toFixed(1) + " cm", "Adiposity: " + (m.adiposity_fraction.mean * 100).toFixed(0) + "%"],
        ["Lean Mass", (m.lean_mass_g.mean / 1000).toFixed(1) + " ± " + (m.lean_mass_g.std / 1000).toFixed(1) + " kg", "Fat-free mass"],
        ["Kyphosis Index", m.kyphosis_index.mean.toFixed(3), "Thoracic spine curvature"],
        ["Ear / Hair", m.ear_length_mm.mean.toFixed(0) + " mm / " + m.fur_length_mm.mean.toFixed(0) + " mm", "Pinna / scalp shaft proxy"],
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

  drawGrowthChart(res.growth_curve || [], res.age_months, m.body_mass_g.mean, sp);
  renderOrganismPhysiology(res.physiology || null);
  renderAnatomyLegend(res.anatomy || null);
  _syncOrgAnimLoop();
  drawOrganism3D();
}

function drawGrowthChart(curve, curAge, curMassG, speciesId) {
  if (!curve.length) return;
  const sp = _normOrgSpecies(speciesId || ORG.species);
  const isKg = _orgUsesKg(sp);
  const W = 460, H = 145, pl = 42, pr = 12, pt = 10, pb = 22;
  const maxAgeMap = { mouse: 30.0, rabbit: 120.0, cat: 216.0, horse: 360.0, human: 1080.0 };
  const maxAge = maxAgeMap[sp] || 30.0;
  const scaleMass = isKg ? 1 / 1000.0 : 1.0;
  const unitLbl = isKg ? "kg" : "g";
  const minMaxMassMap = { mouse: 45, rabbit: 5.2, cat: 6.5, horse: 650, human: 110 };
  const maxMass = Math.max(
    minMaxMassMap[sp] || 45,
    ...curve.map((p) => (p.mass_mean_g + p.mass_std_g) * scaleMass * 1.12)
  );
  const xOf = (a) => pl + (Math.min(a, maxAge) / maxAge) * (W - pl - pr);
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
    const txt = isKg ? (mv >= 100 ? Math.round(mv) + unitLbl : mv.toFixed(1) + unitLbl) : Math.round(mv) + unitLbl;
    svg += '<text x="' + (pl - 4) + '" y="' + (y + 3).toFixed(1) + '" text-anchor="end" fill="#8b98a5" font-size="9">' + txt + "</text>";
  }
  const xTicksMap = { mouse: [1, 6, 12, 18, 24, 30], rabbit: [1, 8, 24, 48, 72, 96, 120], cat: [1, 24, 60, 108, 156, 216], horse: [1, 48, 120, 192, 264, 360], human: [12, 180, 360, 540, 720, 900, 1080] };
  const xTicks = xTicksMap[sp] || [1, 6, 12, 18, 24, 30];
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

// -- Birth -> Death Lifespan Simulation & Playback ---------------------------

async function refreshLifespanSavedList() {
  const sel = $("orgLifespanSavedSelect");
  if (!sel) return;
  try {
    const r = await api("/api/organism/lifespan/list");
    const runs = r.runs || [];
    const cur = ORG.lifespan ? ORG.lifespan.id : "";
    sel.innerHTML = '<option value="">Load saved run (' + runs.length + ')…</option>' +
      runs.map((run) => {
        const lbl = run.species_id.toUpperCase() + " " + run.sex + " · " +
          run.simulated_lifespan_months.toFixed(1) + "mo (" + (run.file_size_bytes / 1024).toFixed(0) + " KB) · " + run.id.slice(-6);
        return '<option value="' + esc(run.id) + '"' + (run.id === cur ? " selected" : "") + ">" + esc(lbl) + "</option>";
      }).join("");
  } catch (_e) {
    // Non-fatal if list endpoint not yet populated
  }
}

async function runOrganismLifespan() {
  const btn = $("orgLifespanRunBtn");
  const chip = $("orgLifespanChip");
  if (!btn) return;
  stopLifespanPlayback(false);
  btn.disabled = true;
  btn.textContent = "Simulating Birth → Death…";
  if (chip) { chip.textContent = "Simulating…"; chip.className = "chip"; }
  try {
    const payload = {
      species: ORG.species,
      sex: $("orgSex").value,
      environment: $("orgEnv").value,
      genotype: { ...ORG.genotype },
      n_steps: 48,
      n_mc_samples: 60,
      wait: true,
    };
    const r = await api("/api/organism/lifespan/run", payload);
    if (!r.result) throw new Error("No lifespan result returned");
    enterLifespanPlayback(r.result);
    await refreshLifespanSavedList();
    toast("Saved birth-to-death lifespan (" + r.result.simulated_lifespan_months.toFixed(1) + " mo)", true);
  } catch (e) {
    if (chip) chip.textContent = "Error";
    toast("Lifespan simulation failed: " + e.message, false);
  } finally {
    btn.disabled = false;
    btn.textContent = "Simulate Birth → Death & Save";
  }
}

async function loadSavedLifespan(simId) {
  const chip = $("orgLifespanChip");
  if (chip) chip.textContent = "Loading…";
  try {
    const r = await api("/api/organism/lifespan/load?id=" + encodeURIComponent(simId));
    if (!r.result) throw new Error("Empty simulation archive");
    enterLifespanPlayback(r.result);
  } catch (e) {
    if (chip) chip.textContent = "Load failed";
    toast("Failed to load lifespan: " + e.message, false);
  }
}

function enterLifespanPlayback(sim) {
  stopLifespanPlayback(false);
  ORG.lifespan = sim;
  ORG.lifespanFrame = 0;
  const slider = $("orgLifespanSlider");
  if (slider) {
    slider.min = "0";
    slider.max = String(Math.max(0, (sim.frames || []).length - 1));
    slider.value = "0";
  }
  if ($("orgLifespanPlayer")) $("orgLifespanPlayer").hidden = false;
  if ($("orgLifespanObjBtn")) $("orgLifespanObjBtn").disabled = false;
  const chip = $("orgLifespanChip");
  if (chip) {
    chip.textContent = "Saved · " + sim.n_steps + " frames · " + sim.simulated_lifespan_months.toFixed(1) + " mo";
    chip.className = "chip modeled";
  }
  if ($("orgLifespanSavedInfo")) {
    const kb = sim.file_size_bytes ? " (" + (sim.file_size_bytes / 1024).toFixed(1) + " KB)" : "";
    $("orgLifespanSavedInfo").textContent = "Archive: " + (sim.saved_path || sim.id + ".lifespan.json.gz") + kb +
      " · Median: " + sim.median_lifespan_months.toFixed(1) + " mo · Peak: " +
      (_orgUsesKg(sim.species_id) ? (sim.peak_mass_g / 1000).toFixed(1) + " kg" : sim.peak_mass_g.toFixed(1) + " g");
  }
  renderLifespanFrame();
}

function toggleLifespanPlay() {
  if (!ORG.lifespan) return;
  if (ORG.lifespanPlaying) {
    ORG.lifespanPlaying = false;
    if (ORG.lifespanTimer) { clearInterval(ORG.lifespanTimer); ORG.lifespanTimer = null; }
    if ($("orgLifespanPlayBtn")) $("orgLifespanPlayBtn").textContent = "▶ Play";
    return;
  }
  ORG.lifespanPlaying = true;
  if ($("orgLifespanPlayBtn")) $("orgLifespanPlayBtn").textContent = "⏸ Pause";
  ORG.lifespanTimer = setInterval(() => {
    if (!ORG.lifespan || !ORG.lifespan.frames.length) return;
    ORG.lifespanFrame = (ORG.lifespanFrame + 1) % ORG.lifespan.frames.length;
    if ($("orgLifespanSlider")) $("orgLifespanSlider").value = String(ORG.lifespanFrame);
    renderLifespanFrame();
  }, 180);
}

function stopLifespanPlayback(exitMode) {
  ORG.lifespanPlaying = false;
  if (ORG.lifespanTimer) { clearInterval(ORG.lifespanTimer); ORG.lifespanTimer = null; }
  if ($("orgLifespanPlayBtn")) $("orgLifespanPlayBtn").textContent = "▶ Play";
  if (exitMode && ORG.lifespan) {
    ORG.lifespan = null;
    if ($("orgLifespanPlayer")) $("orgLifespanPlayer").hidden = true;
    if ($("orgLifespanObjBtn")) $("orgLifespanObjBtn").disabled = true;
    if ($("orgLifespanChip")) { $("orgLifespanChip").textContent = "Idle"; $("orgLifespanChip").className = "chip"; }
    if (ORG.result) {
      renderOrganismPhysiology(ORG.result.physiology || null);
      renderAnatomyLegend(ORG.result.anatomy || null);
    }
    drawOrganism3D();
  }
}

function renderLifespanFrame() {
  const sim = ORG.lifespan;
  if (!sim || !sim.frames || !sim.frames.length) return;
  const idx = Math.max(0, Math.min(sim.frames.length - 1, ORG.lifespanFrame));
  const fr = sim.frames[idx];
  const isKg = _orgUsesKg(sim.species_id);
  const fmtM = (g) => isKg ? (g >= 1000 ? (g / 1000).toFixed(1) + " kg" : g.toFixed(0) + " g") : g.toFixed(2) + " g";

  if ($("orgLifespanTime")) {
    $("orgLifespanTime").textContent =
      "Day " + Math.round(fr.age_days) + " (" + fr.age_months.toFixed(1) + " mo) · " + fr.stage_label;
  }
  if ($("orgStageChip")) {
    $("orgStageChip").textContent = "Playback · " + fr.stage_label + " · Day " + Math.round(fr.age_days);
  }

  // Stacked tissue compartment bar
  const tot = Math.max(1e-6, fr.body_mass_g);
  const pMus = (fr.lean_muscle_mass_g / tot) * 100;
  const pAdi = (fr.adipose_mass_g / tot) * 100;
  const pBon = (fr.bone_mass_g / tot) * 100;
  const pVis = (fr.visceral_organs_mass_g / tot) * 100;
  if ($("orgLifespanCompBar")) {
    $("orgLifespanCompBar").innerHTML =
      '<div class="org-ls-seg-muscle" style="width:' + pMus.toFixed(1) + '%" title="Lean muscle: ' + fmtM(fr.lean_muscle_mass_g) + ' (' + pMus.toFixed(0) + '%)"></div>' +
      '<div class="org-ls-seg-adipose" style="width:' + pAdi.toFixed(1) + '%" title="Adipose: ' + fmtM(fr.adipose_mass_g) + ' (' + pAdi.toFixed(0) + '%)"></div>' +
      '<div class="org-ls-seg-bone" style="width:' + pBon.toFixed(1) + '%" title="Bone: ' + fmtM(fr.bone_mass_g) + ' (' + pBon.toFixed(0) + '%)"></div>' +
      '<div class="org-ls-seg-viscera" style="width:' + pVis.toFixed(1) + '%" title="Visceral organs: ' + fmtM(fr.visceral_organs_mass_g) + ' (' + pVis.toFixed(0) + '%)"></div>';
  }
  if ($("orgLifespanStats")) {
    const stats = [
      ["Mass / Length", fmtM(fr.body_mass_g) + " · " + fr.body_length_mm.toFixed(0) + "mm"],
      ["Muscle / Fat", pMus.toFixed(0) + "% / " + pAdi.toFixed(0) + "%"],
      ["Bone / Organs", pBon.toFixed(0) + "% / " + pVis.toFixed(0) + "%"],
      ["BMR (M^0.75)", fr.bmr_watts.toFixed(3) + " W"],
      ["Survival S(t)", (fr.survival_probability * 100).toFixed(1) + "%"],
      ["Coat / Eyes", Math.round(fr.fur_coverage * 100) + "% · " + (fr.eye_open_fraction >= 0.5 ? "Open" : "Closed")],
    ];
    $("orgLifespanStats").innerHTML = stats.map(([k, v]) =>
      '<div class="org-ls-stat"><div class="org-ls-stat-k">' + esc(k) + '</div><div class="org-ls-stat-v">' + esc(v) + "</div></div>"
    ).join("");
  }
  if ($("orgLifespanMilestones")) {
    const reachedSet = new Set(fr.milestones_reached || []);
    $("orgLifespanMilestones").innerHTML = (sim.milestones || []).map((ms) =>
      '<span class="org-ms-pill' + (reachedSet.has(ms.id) ? " reached" : "") + '" title="' + esc(ms.description) + '">' +
      esc(ms.label) + "</span>"
    ).join("");
  }
  if (fr.physiology) renderOrganismPhysiology(fr.physiology);
  if (ORG.viewMode !== "surface") _ensureLifespanFrameAnatomy();

  drawOrganism3D();
}

// -- HD WebGL1 Blinn-Phong + Fresnel 3D Mesh Renderer (+ 2D Fallback) --------

function _mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function _mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1.0;
  m[14] = 2.0 * far * near * nf;
  return m;
}

function _mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  const m = new Float32Array(16);
  m[0] = xx; m[4] = xy; m[8] = xz;  m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[1] = yx; m[5] = yy; m[9] = yz;  m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[2] = zx; m[6] = zy; m[10] = zz; m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[3] = 0;  m[7] = 0;  m[11] = 0;  m[15] = 1;
  return m;
}

function _compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function _initOrgWebGL(cv) {
  if (ORG.glChecked) return ORG.gl;
  ORG.glChecked = true;
  try {
    const gl = cv.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: true }) ||
               cv.getContext("experimental-webgl", { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (!gl) { ORG.renderMode = "2d-mesh"; return null; }

    const vsSrc =
      "attribute vec3 aPos; attribute vec3 aNorm; attribute vec3 aCol;" +
      "uniform mat4 uMVP; uniform mat4 uModel;" +
      "varying vec3 vNorm; varying vec3 vCol; varying vec3 vWorld;" +
      "void main() {" +
      "  vec4 w = uModel * vec4(aPos, 1.0);" +
      "  vWorld = w.xyz;" +
      "  vNorm = normalize((uModel * vec4(aNorm, 0.0)).xyz);" +
      "  vCol = aCol;" +
      "  gl_Position = uMVP * vec4(aPos, 1.0);" +
      "}";
    const fsSrc =
      "precision mediump float;" +
      "varying vec3 vNorm; varying vec3 vCol; varying vec3 vWorld;" +
      "uniform vec3 uEye; uniform float uShell; uniform float uAlpha; uniform float uHighlight;" +
      "void main() {" +
      "  vec3 N = normalize(vNorm);" +
      "  if (!gl_FrontFacing) N = -N;" +
      "  vec3 V = normalize(uEye - vWorld);" +
      "  float ndv = max(dot(N, V), 0.0);" +
      "  float fresnel = pow(1.0 - ndv, 2.5);" +
      "  if (uShell > 0.5) {" +
      "    float a = clamp(0.08 + 0.34 * fresnel, 0.06, 0.42);" +
      "    gl_FragColor = vec4(0.30, 0.88, 0.82, a);" +
      "    return;" +
      "  }" +
      "  vec3 L1 = normalize(vec3(0.55, 0.82, 0.45));" +
      "  vec3 L2 = normalize(vec3(-0.68, 0.32, -0.52));" +
      "  vec3 L3 = normalize(vec3(-0.20, 0.65, -0.72));" +
      "  float d1 = max(dot(N, L1), 0.0);" +
      "  float d2 = max(dot(N, L2), 0.0);" +
      "  float d3 = max(dot(N, L3), 0.0);" +
      "  vec3 H1 = normalize(L1 + V);" +
      "  float spec = pow(max(dot(N, H1), 0.0), 28.0) * 0.24;" +
      "  float hemi = 0.5 * N.y + 0.5;" +
      "  vec3 amb = mix(vec3(0.18, 0.17, 0.20), vec3(0.32, 0.36, 0.42), hemi);" +
      "  vec3 lit = vCol * (amb + d1 * vec3(0.95, 0.92, 0.88) + d2 * vec3(0.28, 0.34, 0.44) + d3 * vec3(0.18, 0.24, 0.30));" +
      "  lit += vec3(spec) + fresnel * mix(vCol, vec3(0.82, 0.92, 0.98), 0.5) * 0.22;" +
      "  if (uHighlight > 0.5) {" +
      "    vec3 glow = vec3(0.30, 0.96, 0.86);" +
      "    lit = mix(lit * 1.28, glow, 0.24 + 0.46 * fresnel) + vec3(0.08, 0.14, 0.12);" +
      "  } else if (uHighlight > 0.1) {" +
      "    vec3 glow = vec3(0.30, 0.94, 0.86);" +
      "    lit = mix(lit, glow, 0.14 + 0.28 * fresnel);" +
      "  } else if (uHighlight < -0.5) {" +
      "    lit *= 0.48;" +
      "  }" +
      "  float outAlpha = uAlpha;" +
      "  if (outAlpha < 0.99) { outAlpha = clamp(outAlpha + fresnel * 0.30, 0.06, 0.85); }" +
      "  gl_FragColor = vec4(clamp(lit, 0.0, 1.0), outAlpha);" +
      "}";

    const vs = _compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = _compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) { ORG.renderMode = "2d-mesh"; return null; }
    const prog = gl.createProgram();
    gl.attachShader(prog, vs); gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { ORG.renderMode = "2d-mesh"; return null; }

    // Simple unlit line/grid shader
    const lvs = _compileShader(gl, gl.VERTEX_SHADER,
      "attribute vec3 aPos; uniform mat4 uMVP; void main(){ gl_Position = uMVP * vec4(aPos, 1.0); }");
    const lfs = _compileShader(gl, gl.FRAGMENT_SHADER,
      "precision mediump float; uniform vec4 uColor; void main(){ gl_FragColor = uColor; }");
    const lprog = gl.createProgram();
    gl.attachShader(lprog, lvs); gl.attachShader(lprog, lfs);
    gl.linkProgram(lprog);

    ORG.gl = gl;
    ORG.glProg = prog;
    ORG.glLineProg = lprog;
    ORG.renderMode = "webgl";
    return gl;
  } catch (_e) {
    ORG.renderMode = "2d-mesh";
    return null;
  }
}

function _getActiveMeshAndMeta() {
  if (ORG.lifespan && ORG.lifespan.frames && ORG.lifespan.frames.length) {
    const sim = ORG.lifespan;
    const idx = Math.max(0, Math.min(sim.frames.length - 1, ORG.lifespanFrame));
    const fr = sim.frames[idx];
    const kfIdx = fr.keyframe_index != null ? fr.keyframe_index : 0;
    const mesh = sim.keyframes[kfIdx] || sim.keyframes[0];
    const cacheKey = sim.id + ":" + idx;
    const cachedAnat = ORG.lifespanAnatomyCache[cacheKey] || null;
    return {
      isPlayback: true,
      speciesId: sim.species_id,
      sex: sim.sex,
      ageMonths: fr.age_months,
      ageDays: fr.age_days,
      stageLabel: fr.stage_label,
      meshMean: mesh,
      meshEnv: null,
      anatomy: cachedAnat,
      physiology: fr.physiology || null,
      frame: fr,
      sim: sim,
    };
  }
  if (!ORG.result) return null;
  const res = ORG.result;
  return {
    isPlayback: false,
    speciesId: res.species_id || ORG.species,
    sex: res.sex,
    ageMonths: res.age_months,
    ageDays: res.age_months * 30.4375,
    stageLabel: res.life_stage.replace(/_/g, " "),
    meshMean: res.mesh_mean || null,
    meshEnv: res.mesh_plus_1sigma || null,
    anatomy: res.anatomy || null,
    physiology: res.physiology || null,
    res: res,
  };
}

function _buildCamera(mesh, aspect) {
  const b = mesh.bounds || { center: [0, 20, 0], radius: 50, min: [-50, 0, -20], max: [50, 40, 20] };
  const rad = Math.max(12, b.radius || 50);
  const spanX = (b.max && b.min) ? (b.max[0] - b.min[0]) : rad * 1.6;
  const spanY = (b.max && b.min) ? (b.max[1] - b.min[1]) : rad;
  const isUpright = spanY > spanX * 1.25;
  const cx = b.center[0], cy = isUpright ? b.center[1] * 1.03 : b.center[1] * 0.92, cz = b.center[2];
  const dist = (rad * (isUpright ? 3.7 : 2.55)) / ORG.zoom;
  const pitch = ORG.pitch;
  const yaw = ORG.yaw + Math.PI * 0.5; // yaw=0 -> side profile looking from +Z
  const eye = [
    cx + dist * Math.cos(pitch) * Math.cos(yaw),
    cy + dist * Math.sin(pitch),
    cz + dist * Math.cos(pitch) * Math.sin(yaw),
  ];
  const target = [cx, cy, cz];
  const view = _mat4LookAt(eye, target, [0, 1, 0]);
  const proj = _mat4Perspective(0.62, aspect, Math.max(0.5, rad * 0.05), rad * 25.0);
  const mvp = _mat4Mul(proj, view);
  return { eye, target, mvp, rad, bounds: b };
}

function _projectWorld(mvp, W, H, pt) {
  const x = pt[0], y = pt[1], z = pt[2];
  const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
  const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (cw <= 1e-4) return null;
  return {
    sx: (cx / cw * 0.5 + 0.5) * W,
    sy: (0.5 - cy / cw * 0.5) * H,
    ndcZ: cz / cw,
  };
}

function _drawMeshGL(gl, prog, mesh, mvp, eye, isShell, alpha, modelMat, highlight) {
  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.positions), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(prog, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

  const nrmBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.normals), gl.STATIC_DRAW);
  const aNorm = gl.getAttribLocation(prog, "aNorm");
  gl.enableVertexAttribArray(aNorm);
  gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);

  const colBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.colors), gl.STATIC_DRAW);
  const aCol = gl.getAttribLocation(prog, "aCol");
  gl.enableVertexAttribArray(aCol);
  gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(mesh.indices), gl.STATIC_DRAW);

  const model = modelMat || new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const effMVP = modelMat ? _mat4Mul(mvp, modelMat) : mvp;
  const effAlpha = isShell ? 0.35 : (alpha != null ? alpha : 1.0);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, "uMVP"), false, effMVP);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, "uModel"), false, model);
  gl.uniform3fv(gl.getUniformLocation(prog, "uEye"), new Float32Array(eye));
  gl.uniform1f(gl.getUniformLocation(prog, "uShell"), isShell ? 1.0 : 0.0);
  gl.uniform1f(gl.getUniformLocation(prog, "uAlpha"), effAlpha);
  gl.uniform1f(gl.getUniformLocation(prog, "uHighlight"), highlight || 0.0);

  if (isShell || effAlpha < 0.99) {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_SHORT, 0);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  } else {
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_SHORT, 0);
  }

  gl.deleteBuffer(posBuf);
  gl.deleteBuffer(nrmBuf);
  gl.deleteBuffer(colBuf);
  gl.deleteBuffer(idxBuf);
}

function _drawGroundGridGL(gl, lprog, cam) {
  const b = cam.bounds;
  const cx = b.center[0], cz = b.center[2];
  const span = Math.max(40, cam.rad * 1.6);
  const step = span / 5.0;
  const pts = [];
  for (let i = -5; i <= 5; i++) {
    const off = i * step;
    pts.push(cx - span, 0.0, cz + off, cx + span, 0.0, cz + off);
    pts.push(cx + off, 0.0, cz - span, cx + off, 0.0, cz + span);
  }
  gl.useProgram(lprog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(lprog, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(gl.getUniformLocation(lprog, "uMVP"), false, cam.mvp);
  gl.uniform4f(gl.getUniformLocation(lprog, "uColor"), 0.24, 0.34, 0.44, 0.35);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.drawArrays(gl.LINES, 0, pts.length / 3);
  gl.disable(gl.BLEND);
  gl.deleteBuffer(buf);
}


function _scaleAroundPivotMat4(pivot, sx, sy, sz) {
  const px = pivot[0], py = pivot[1], pz = pivot[2];
  return new Float32Array([
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, sz, 0,
    px * (1 - sx), py * (1 - sy), pz * (1 - sz), 1,
  ]);
}

function _anatomyGroupModelMat(group, phys, nowMs) {
  if (!ORG.liveAnim || !group || group.anim_role === "none" || !group.pivot) return null;
  const tSec = (nowMs - ORG.animStartMs) / 1000.0;
  if (group.anim_role === "heart") {
    const hrBpm = (phys && phys.cardiovascular && phys.cardiovascular.heart_rate_bpm)
      ? phys.cardiovascular.heart_rate_bpm.value : 300;
    // Visually readable cardiac cycle (exact rate for rabbit ~3.4 Hz, gently scaled for ultra-fast mouse)
    const freqHz = Math.min(4.2, hrBpm / 60.0);
    const phase = (tSec * freqHz) % 1.0;
    const beat = Math.pow(Math.max(0, Math.sin(phase * Math.PI)), 6) * 0.11 +
                 Math.pow(Math.max(0, Math.sin(Math.max(0, phase - 0.22) * Math.PI)), 8) * 0.05;
    const s = 1.0 + beat;
    return _scaleAroundPivotMat4(group.pivot, s, s, s);
  }
  if (group.anim_role === "lungs") {
    const rrBpm = (phys && phys.respiratory && phys.respiratory.respiratory_rate_bpm)
      ? phys.respiratory.respiratory_rate_bpm.value : 60;
    const freqHz = Math.min(2.2, rrBpm / 60.0);
    const breath = 0.5 + 0.5 * Math.sin(2.0 * Math.PI * freqHz * tSec);
    const sy = 1.0 + 0.055 * breath;
    const sz = 1.0 + 0.065 * breath;
    return _scaleAroundPivotMat4(group.pivot, 1.0 + 0.02 * breath, sy, sz);
  }
  return null;
}

function _drawAnatomyGroupGL(gl, prog, group, mvp, eye, phys, nowMs) {
  if (!group || !group.verts || !group.verts.length || !group.tris || !group.tris.length) return;
  const nVerts = group.verts.length / 3;
  const colArr = new Float32Array(nVerts * 3);
  const c = group.color || [0.85, 0.85, 0.85];
  for (let i = 0; i < nVerts; i++) {
    colArr[i * 3] = c[0];
    colArr[i * 3 + 1] = c[1];
    colArr[i * 3 + 2] = c[2];
  }
  const pseudoMesh = {
    positions: group.verts,
    normals: group.normals,
    colors: colArr,
    indices: group.tris,
  };
  const modelMat = _anatomyGroupModelMat(group, phys, nowMs);
  const sel = ORG.selectedRegion;
  let hl = 0.0;
  if (sel) {
    const internalIds = ["skeleton", "ribcage", "brain", "heart", "lungs", "liver", "gi_tract", "kidneys"];
    if (group.id === sel || (sel === "skeleton" && group.id === "ribcage")) {
      hl = 1.0;
    } else if (internalIds.includes(sel)) {
      hl = -1.0;
    }
  }
  _drawMeshGL(gl, prog, pseudoMesh, mvp, eye, false, 1.0, modelMat, hl);
}

function _syncOrgAnimLoop() {
  const shouldRun = ORG.viewMode !== "surface" && ORG.liveAnim;
  if (!shouldRun) {
    if (ORG.animRaf) { cancelAnimationFrame(ORG.animRaf); ORG.animRaf = null; }
    return;
  }
  if (ORG.animRaf) return;
  const step = () => {
    ORG.animRaf = null;
    if (ORG.viewMode === "surface" || !ORG.liveAnim) return;
    const scaleView = $("scaleView");
    if (scaleView && !scaleView.hidden) {
      drawOrganism3D();
    }
    ORG.animRaf = requestAnimationFrame(step);
  };
  ORG.animRaf = requestAnimationFrame(step);
}

async function _ensureLifespanFrameAnatomy() {
  const sim = ORG.lifespan;
  if (!sim || !sim.id) return;
  const idx = Math.max(0, Math.min((sim.frames || []).length - 1, ORG.lifespanFrame));
  const key = sim.id + ":" + idx;
  if (ORG.lifespanAnatomyCache[key]) {
    renderAnatomyLegend(ORG.lifespanAnatomyCache[key]);
    return;
  }
  if (ORG.lifespanAnatomyPending === key) return;
  ORG.lifespanAnatomyPending = key;
  try {
    const r = await api("/api/organism/lifespan/anatomy?id=" + encodeURIComponent(sim.id) + "&frame=" + idx);
    if (r && r.result && r.result.anatomy) {
      ORG.lifespanAnatomyCache[key] = r.result.anatomy;
      if (ORG.lifespan && ORG.lifespan.id === sim.id && ORG.lifespanFrame === idx) {
        renderAnatomyLegend(r.result.anatomy);
        drawOrganism3D();
      }
    }
  } catch (_e) {
    // Non-fatal: fallback gracefully without internal meshes for older/unsaved runs
  } finally {
    if (ORG.lifespanAnatomyPending === key) ORG.lifespanAnatomyPending = null;
  }
}

function renderAnatomyLegend(anatomy) {
  const el = $("orgAnatomyLegend");
  if (!el) return;
  if (!anatomy || !anatomy.groups || !anatomy.groups.length) {
    el.innerHTML = "";
    return;
  }
  const fmtMass = (g) => g >= 10 ? g.toFixed(1) + "g" : (g >= 1 ? g.toFixed(2) + "g" : g.toFixed(3) + "g");
  el.innerHTML = anatomy.groups.map((g) => {
    const c = g.color || [0.8, 0.8, 0.8];
    const rgb = "rgb(" + Math.round(c[0] * 255) + "," + Math.round(c[1] * 255) + "," + Math.round(c[2] * 255) + ")";
    const isSel = ORG.selectedRegion === g.id ? " sel" : "";
    return '<button type="button" class="org-leg-item clickable' + isSel + '" data-org-region="' + esc(g.id) + '" title="Click to highlight ' + esc(g.label) + ' and responsible loci (' + fmtMass(g.mass_g) + ', ' + g.volume_cm3.toFixed(2) + ' cm³)">' +
      '<span class="org-leg-swatch" style="background:' + rgb + '"></span>' +
      '<span>' + esc(g.label) + ' ' + fmtMass(g.mass_g) + '</span></button>';
  }).join("");
  el.querySelectorAll("[data-org-region]").forEach((btn) => {
    btn.onclick = () => {
      const reg = btn.dataset.orgRegion;
      if (ORG.viewMode === "surface") {
        ORG.viewMode = "xray";
        document.querySelectorAll("[data-org-view]").forEach((b) => b.classList.toggle("on", b.dataset.orgView === "xray"));
        _syncOrgAnimLoop();
      }
      selectOrganRegion(reg, { source: "legend" });
    };
  });
}

function renderOrganismPhysiology(phys) {
  const grid = $("orgPhysGrid");
  const cav = $("orgPhysCaveat");
  if (!grid) return;
  if (!phys) {
    grid.innerHTML = '<div class="muted small">Run organism model to compute physiology &amp; biomechanics.</div>';
    if (cav) cav.textContent = "";
    return;
  }
  const fmt = (obj, d) => {
    if (!obj) return "—";
    const v = Number(obj.value);
    const s = Number(obj.std);
    const dig = d != null ? d : (Math.abs(v) >= 100 ? 0 : (Math.abs(v) >= 10 ? 1 : 2));
    return v.toFixed(dig) + ' <span class="org-phys-std">±' + s.toFixed(dig) + ' ' + esc(obj.units || "") + '</span>';
  };
  const cv = phys.cardiovascular || {};
  const rp = phys.respiratory || {};
  const th = phys.thermoregulation || {};
  const bm = phys.biomechanics || {};
  const seg = bm.segments_mm || {};

  const cards = [
    {
      title: "Cardiovascular",
      rows: [
        ["Resting HR", fmt(cv.heart_rate_bpm, 0)],
        ["Stroke vol.", fmt(cv.stroke_volume_ml, cv.stroke_volume_ml && cv.stroke_volume_ml.value < 0.5 ? 3 : 2)],
        ["Cardiac output", fmt(cv.cardiac_output_ml_min, 1)],
        ["Blood vol.", fmt(cv.blood_volume_ml, 1)],
      ],
    },
    {
      title: "Respiratory",
      rows: [
        ["Resp. rate", fmt(rp.respiratory_rate_bpm, 0)],
        ["Tidal vol.", fmt(rp.tidal_volume_ml, rp.tidal_volume_ml && rp.tidal_volume_ml.value < 1 ? 3 : 1)],
        ["Minute vent.", fmt(rp.minute_ventilation_ml_min, 1)],
        ["Resting VO₂", fmt(rp.o2_consumption_ml_min, 2)],
      ],
    },
    {
      title: "Thermoregulation",
      rows: [
        ["BMR / Active", (th.bmr_watts ? th.bmr_watts.value.toFixed(3) : "—") + " / " + (th.active_metabolic_rate_watts ? th.active_metabolic_rate_watts.value.toFixed(2) + " W" : "—")],
        ["Body SA (" + (th.bsa_source === "3d_mesh" ? "3D" : "Meeh") + ")", fmt(th.body_surface_area_cm2, 1)],
        ["SA : Vol", fmt(th.surface_area_to_volume_per_cm, 2)],
        ["Coat insul.", fmt(th.coat_insulation_index, 2)],
        ["Ear radiator", (th.ear_surface_area_cm2 ? th.ear_surface_area_cm2.value.toFixed(1) + " cm²" : "—") + " (" + ((th.ear_surface_area_fraction || 0) * 100).toFixed(1) + "%)"],
      ],
    },
    {
      title: "Biomechanics",
      rows: [
        ["Hindlimb PCSA", fmt(bm.hindlimb_pcsa_cm2, 2)],
        ["Peak force", fmt(bm.peak_isometric_force_n, 1)],
        ["Peak GRF", (bm.peak_ground_reaction_force_n ? bm.peak_ground_reaction_force_n.value.toFixed(1) + " N" : "—") + " (" + (bm.peak_grf_body_weights ? bm.peak_grf_body_weights.value.toFixed(1) + "×BW" : "—") + ")"],
        ["Jump / Takeoff", (bm.estimated_jump_height_cm ? bm.estimated_jump_height_cm.value.toFixed(1) + " cm" : "—") + " · " + (bm.takeoff_velocity_m_s ? bm.takeoff_velocity_m_s.value.toFixed(2) + " m/s" : "—")],
        ["Bone safety", fmt(bm.skeletal_safety_factor, 2)],
        ["Femur / Tibia", (seg.femur != null ? seg.femur.toFixed(1) : "—") + " / " + (seg.tibia != null ? seg.tibia.toFixed(1) : "—") + " mm"],
      ],
    },
  ];

  grid.innerHTML = cards.map((card) =>
    '<div class="org-phys-card"><div class="org-phys-card-h">' + esc(card.title) + '</div>' +
    card.rows.map(([k, v]) =>
      '<div class="org-phys-row"><span class="org-phys-k">' + esc(k) + '</span><span class="org-phys-v">' + v + '</span></div>'
    ).join("") +
    '</div>'
  ).join("");
  if (cav) cav.textContent = phys.scope_caveat || "";
}

function _renderMesh2DFallback(cv, mesh, meshEnv, cam, showEnv) {
  const ctx = cv.getContext("2d");
  if (!ctx) return;
  const W = cv.width, H = cv.height;
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#0b111a");
  bg.addColorStop(1, "#121c29");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  const drawOne = (m, isShell) => {
    const pos = m.positions, nrm = m.normals, col = m.colors, idx = m.indices;
    const tris = [];
    for (let i = 0; i < idx.length; i += 3) {
      const i0 = idx[i] * 3, i1 = idx[i + 1] * 3, i2 = idx[i + 2] * 3;
      const p0 = _projectWorld(cam.mvp, W, H, [pos[i0], pos[i0 + 1], pos[i0 + 2]]);
      const p1 = _projectWorld(cam.mvp, W, H, [pos[i1], pos[i1 + 1], pos[i1 + 2]]);
      const p2 = _projectWorld(cam.mvp, W, H, [pos[i2], pos[i2 + 1], pos[i2 + 2]]);
      if (!p0 || !p1 || !p2) continue;
      const z = (p0.ndcZ + p1.ndcZ + p2.ndcZ) / 3;
      const nx = (nrm[i0] + nrm[i1] + nrm[i2]) / 3;
      const ny = (nrm[i0 + 1] + nrm[i1 + 1] + nrm[i2 + 1]) / 3;
      const nz = (nrm[i0 + 2] + nrm[i1 + 2] + nrm[i2 + 2]) / 3;
      const nl = Math.hypot(nx, ny, nz) || 1;
      const d1 = Math.max(0, (nx * 0.55 + ny * 0.82 + nz * 0.45) / nl);
      const d2 = Math.max(0, (-nx * 0.65 + ny * 0.35 - nz * 0.5) / nl);
      const lit = 0.28 + d1 * 0.72 + d2 * 0.22;
      const r = Math.min(255, Math.round(((col[i0] + col[i1] + col[i2]) / 3) * 255 * lit));
      const g = Math.min(255, Math.round(((col[i0 + 1] + col[i1 + 1] + col[i2 + 1]) / 3) * 255 * lit));
      const b = Math.min(255, Math.round(((col[i0 + 2] + col[i1 + 2] + col[i2 + 2]) / 3) * 255 * lit));
      tris.push({ p0, p1, p2, z, r, g, b });
    }
    tris.sort((a, b) => b.z - a.z);
    for (const t of tris) {
      ctx.beginPath();
      ctx.moveTo(t.p0.sx, t.p0.sy);
      ctx.lineTo(t.p1.sx, t.p1.sy);
      ctx.lineTo(t.p2.sx, t.p2.sy);
      ctx.closePath();
      if (isShell) {
        ctx.fillStyle = "rgba(80,224,208,0.09)";
        ctx.fill();
      } else {
        ctx.fillStyle = "rgb(" + t.r + "," + t.g + "," + t.b + ")";
        ctx.fill();
      }
    }
  };
  drawOne(mesh, false);
  if (showEnv && meshEnv) drawOne(meshEnv, true);
}

function drawMouse3D() {
  return drawOrganism3D();
}

function drawOrganism3D() {
  const cv = $("orgCanvas");
  const hud = $("orgHudCanvas");
  const active = _getActiveMeshAndMeta();
  if (!cv || !active || !active.meshMean) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = cv.clientWidth || 640;
  const cssH = cv.clientHeight || 400;
  const W = Math.round(cssW * dpr);
  const H = Math.round(cssH * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  if (hud && (hud.width !== W || hud.height !== H)) { hud.width = W; hud.height = H; }

  const showEnv = $("orgShowEnvelope") ? $("orgShowEnvelope").checked : true;
  const showSpine = $("orgShowSpine") ? $("orgShowSpine").checked : true;
  const mesh = active.meshMean;
  const cam = _buildCamera(mesh, W / Math.max(1, H));

  const gl = _initOrgWebGL(cv);
  if (gl) {
    gl.viewport(0, 0, W, H);
    gl.clearColor(0.048, 0.070, 0.105, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    _drawGroundGridGL(gl, ORG.glLineProg, cam);

    gl.useProgram(ORG.glProg);
    const nowMs = performance.now();
    const viewMode = ORG.viewMode || "surface";
    const showInternal = viewMode !== "surface" && active.anatomy && active.anatomy.groups;

    // 1. Opaque internal skeleton & organs first (depth-tested)
    if (showInternal) {
      for (const g of active.anatomy.groups) {
        if (g.category === "skeleton" && !ORG.showSkeleton) continue;
        if (g.category === "organ" && !ORG.showOrgans) continue;
        _drawAnatomyGroupGL(gl, ORG.glProg, g, cam.mvp, cam.eye, active.physiology, nowMs);
      }
    }

    // 2. Outer skin mesh: opaque in Surface mode, translucent alpha-blended in X-Ray mode, hidden in Organs mode
    const outerRegions = ["coat", "ears", "tail", "limbs_muscle", "body_frame"];
    const outerHl = (ORG.selectedRegion && outerRegions.includes(ORG.selectedRegion)) ? 0.35 : 0.0;
    if (viewMode === "surface") {
      _drawMeshGL(gl, ORG.glProg, mesh, cam.mvp, cam.eye, false, 1.0, null, outerHl);
    } else if (viewMode === "xray") {
      _drawMeshGL(gl, ORG.glProg, mesh, cam.mvp, cam.eye, false, ORG.skinOpacity, null, outerHl);
    }

    // 2b. Computational oncology tumor lesion overlay (drawn on top for visibility in X-Ray/Organs)
    if (typeof drawOncologyLesionGL === "function") drawOncologyLesionGL(gl, cam);

    // 3. Optional +1 sigma uncertainty envelope shell
    if (showEnv && active.meshEnv && viewMode !== "organs") {
      _drawMeshGL(gl, ORG.glProg, active.meshEnv, cam.mvp, cam.eye, true, 0.35);
    }
  } else {
    _renderMesh2DFallback(cv, mesh, active.meshEnv, cam, showEnv);
  }

  // 2D HUD overlay: whiskers, spine centerline, scale bar & scientific HUD
  if (!hud) return;
  const ctx = hud.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.scale(dpr, dpr);

  // Whiskers
  if (mesh.whiskers && mesh.whiskers.length) {
    ctx.strokeStyle = "rgba(225,235,245,0.55)";
    ctx.lineWidth = 1.0;
    for (const line of mesh.whiskers) {
      ctx.beginPath();
      let started = false;
      for (const pt of line) {
        const p = _projectWorld(cam.mvp, cssW, cssH, pt);
        if (!p) continue;
        if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
    }
  }

  // Optional spine centerline
  if (showSpine && mesh.spine_points && mesh.spine_points.length) {
    ctx.save();
    ctx.strokeStyle = "rgba(240,192,96,0.82)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let started = false;
    for (const pt of mesh.spine_points) {
      const p = _projectWorld(cam.mvp, cssW, cssH, pt);
      if (!p) continue;
      if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
      else ctx.lineTo(p.sx, p.sy);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Scale bar (projected at target center)
  const spId = active.speciesId;
  const isKgSp = _orgUsesKg(spId);
  const sbMm = (spId === "horse" || spId === "human") ? (cam.rad < 400 ? 200 : 500) : (isKgSp ? (cam.rad < 60 ? 25 : 100) : (cam.rad < 25 ? 10 : 50));
  const pA = _projectWorld(cam.mvp, cssW, cssH, cam.target);
  const pB = _projectWorld(cam.mvp, cssW, cssH, [cam.target[0] + sbMm, cam.target[1], cam.target[2]]);
  const sbPx = (pA && pB) ? Math.max(18, Math.min(180, Math.hypot(pB.sx - pA.sx, pB.sy - pA.sy))) : 60;
  ctx.strokeStyle = "#8b98a5";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(16, cssH - 18); ctx.lineTo(16 + sbPx, cssH - 18);
  ctx.moveTo(16, cssH - 22); ctx.lineTo(16, cssH - 14);
  ctx.moveTo(16 + sbPx, cssH - 22); ctx.lineTo(16 + sbPx, cssH - 14);
  ctx.stroke();
  ctx.fillStyle = "#c2d0dc";
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.fillText(sbMm + " mm", 16 + sbPx + 6, cssH - 14);

  // Selected organ/region 3D target ring & HUD pill
  if (ORG.selectedRegion) {
    let focusPt = ORG.selectedHitPoint;
    if (!focusPt && active.anatomy && active.anatomy.groups) {
      const grp = active.anatomy.groups.find((g) => g.id === ORG.selectedRegion);
      if (grp && grp.pivot) focusPt = grp.pivot;
    }
    if (focusPt) {
      const sp = _projectWorld(cam.mvp, cssW, cssH, focusPt);
      if (sp && sp.sx >= 0 && sp.sx <= cssW && sp.sy >= 0 && sp.sy <= cssH) {
        ctx.save();
        ctx.strokeStyle = "rgba(94, 242, 223, 0.92)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 11, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "rgba(94, 242, 223, 0.25)";
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }
    const rLbl = GREF.regionLabels[ORG.selectedRegion] || ORG.selectedRegion;
    const pillTxt = "Selected: " + rLbl;
    ctx.save();
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    const tw = ctx.measureText(pillTxt).width;
    ctx.fillStyle = "rgba(10, 26, 30, 0.86)";
    ctx.strokeStyle = "rgba(94, 242, 223, 0.72)";
    ctx.lineWidth = 1;
    const px = Math.max(12, cssW - tw - 30);
    ctx.beginPath();
    ctx.roundRect(px, 12, tw + 18, 22, 11);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#c9fff7";
    ctx.fillText(pillTxt, px + 9, 26);
    ctx.restore();
  }

  if (typeof drawOncologyLesionHud === "function") drawOncologyLesionHud(ctx, cam, cssW, cssH);

  // Renderer quality badge (bottom-right)
  const modeLbl = ORG.renderMode === "webgl"
    ? "WebGL HD · " + mesh.face_count + " tris"
    : "2D Shaded · " + mesh.face_count + " tris";
  ctx.fillStyle = "rgba(100,226,210,0.85)";
  ctx.font = "10.5px JetBrains Mono, monospace";
  ctx.textAlign = "right";
  ctx.fillText(modeLbl, cssW - 14, cssH - 14);
  ctx.textAlign = "left";

  // Top-left title & telemetry HUD
  ctx.fillStyle = "#e6eef5";
  ctx.font = "600 12px Inter, system-ui, sans-serif";
  const spNames = { mouse: "Mus musculus (C57BL/6J)", rabbit: "Oryctolagus cuniculus (Rabbit)", cat: "Felis catus (Cat)", horse: "Equus caballus (Horse)", human: "Homo sapiens (Human)" };
  const spName = spNames[spId] || spId;
  const ageTxt = active.isPlayback
    ? "Day " + Math.round(active.ageDays) + " (" + active.ageMonths.toFixed(1) + " mo) · " + active.stageLabel
    : active.ageMonths.toFixed(1) + " mo";
  ctx.fillText(spName + " · " + active.sex + " · " + ageTxt, 14, 21);

  ctx.fillStyle = "#95a4b3";
  ctx.font = "11px JetBrains Mono, monospace";
  if (active.isPlayback) {
    const fr = active.frame;
    const mStr = isKgSp && fr.body_mass_g >= 1000
      ? (fr.body_mass_g / 1000).toFixed(2) + " kg"
      : fr.body_mass_g.toFixed(1) + " g";
    ctx.fillText(
      "Mass: " + mStr + "  |  L: " + fr.body_length_mm.toFixed(0) + " mm  |  BMR: " +
      fr.bmr_watts.toFixed(3) + " W  |  S(t): " + (fr.survival_probability * 100).toFixed(0) + "%",
      14, 38
    );
  } else {
    const m = active.res.measurements;
    const hudLine = spId === "rabbit"
      ? "Mass: " + (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg  |  L: " +
        m.body_length_mm.mean.toFixed(0) + " mm  |  Ears: " + m.ear_length_mm.mean.toFixed(0) + " mm (" + m.ear_lop_angle_deg.mean.toFixed(0) + "°)"
      : spId === "cat"
      ? "Mass: " + (m.body_mass_g.mean / 1000).toFixed(2) + " ± " + (m.body_mass_g.std / 1000).toFixed(2) + " kg  |  L: " +
        m.body_length_mm.mean.toFixed(0) + " mm  |  Tail: " + m.tail_length_mm.mean.toFixed(0) + " mm"
      : spId === "horse"
      ? "Mass: " + (m.body_mass_g.mean / 1000).toFixed(0) + " ± " + (m.body_mass_g.std / 1000).toFixed(0) + " kg  |  Withers: " +
        (m.withers_height_mm.mean / 10).toFixed(0) + " cm  |  L: " + (m.body_length_mm.mean / 10).toFixed(0) + " cm"
      : spId === "human"
      ? "Mass: " + (m.body_mass_g.mean / 1000).toFixed(1) + " ± " + (m.body_mass_g.std / 1000).toFixed(1) + " kg  |  Stature: " +
        (m.body_length_mm.mean / 10).toFixed(1) + " cm"
      : "Mass: " + m.body_mass_g.mean.toFixed(1) + " ± " + m.body_mass_g.std.toFixed(1) + " g  |  L: " +
        m.body_length_mm.mean.toFixed(1) + " mm  |  Tail: " + m.tail_length_mm.mean.toFixed(1) + " mm";
    ctx.fillText(hudLine, 14, 38);
    if (showEnv && active.meshEnv) {
      ctx.fillStyle = "rgba(100,226,210,0.85)";
      ctx.fillText("Translucent cyan shell: +1σ biological + genetic uncertainty envelope", 14, 54);
    }
  }
  ctx.restore();
}


// -- Reference Genome Index Tree & Interactive 3D Organ/Region Picking -------
const GREF = {
  inited: false,
  species: "mouse",
  status: null,
  childrenCache: {},
  nodeById: {},
  expanded: new Set(["root"]),
  highlightedNodeIds: new Set(),
  selectedNodeId: null,
  searchQuery: "",
  searchResults: null,
  searchTimer: null,
  regionLabels: {
    brain: "Brain & CNS",
    heart: "Heart & Cardiovascular",
    lungs: "Lungs & Respiratory",
    liver: "Liver & Metabolism",
    gi_tract: "GI Tract & Cecum",
    kidneys: "Kidneys & Renal",
    skeleton: "Skeleton & Bone",
    ribcage: "Ribcage & Thorax",
    coat: "Coat & Pigmentation",
    ears: "Ears & Pinna",
    tail: "Tail & Caudal Axis",
    limbs_muscle: "Limbs & Skeletal Muscle",
    body_frame: "Body Frame & Growth",
  },
};

function initGenomeRefPanel() {
  if (GREF.inited) return;
  GREF.inited = true;

  const loadToggle = $("orgRefLoadToggle");
  const loadDrawer = $("orgRefLoadDrawer");
  if (loadToggle && loadDrawer) {
    loadToggle.onclick = () => { loadDrawer.hidden = !loadDrawer.hidden; };
  }

  const loadBtn = $("orgRefLoadBtn");
  if (loadBtn) {
    loadBtn.onclick = async () => {
      const gffPath = ($("orgRefGffPath") ? $("orgRefGffPath").value : "").trim();
      const fastaPath = ($("orgRefFastaPath") ? $("orgRefFastaPath").value : "").trim();
      if (!gffPath) { toast("Enter a local .gff3 / .gtf path first", false); return; }
      loadBtn.disabled = true;
      loadBtn.textContent = "Indexing…";
      try {
        await api("/api/genome/ref/load", {
          species: ORG.species,
          gff_path: gffPath,
          fasta_path: fastaPath || undefined,
        });
        toast("Indexed local reference genome", true);
        if (loadDrawer) loadDrawer.hidden = true;
        await loadGenomeRefSpecies(ORG.species);
      } catch (e) {
        toast("Genome index error: " + e.message, false);
      } finally {
        loadBtn.disabled = false;
        loadBtn.textContent = "Index & Load";
      }
    };
  }

  const builtinBtn = $("orgRefBuiltinBtn");
  if (builtinBtn) {
    builtinBtn.onclick = async () => {
      try {
        await api("/api/genome/ref/load", { species: ORG.species, preset: "builtin" });
        toast("Restored built-in reference preset", true);
        if (loadDrawer) loadDrawer.hidden = true;
        await loadGenomeRefSpecies(ORG.species);
      } catch (e) {
        toast("Preset restore error: " + e.message, false);
      }
    };
  }

  const searchIn = $("orgRefSearch");
  const searchClear = $("orgRefSearchClear");
  if (searchIn) {
    searchIn.oninput = () => {
      const val = searchIn.value.trim();
      if (searchClear) searchClear.hidden = !val;
      if (GREF.searchTimer) clearTimeout(GREF.searchTimer);
      GREF.searchTimer = setTimeout(() => runGenomeRefSearch(val), 180);
    };
  }
  if (searchClear) {
    searchClear.onclick = () => {
      if (searchIn) searchIn.value = "";
      searchClear.hidden = true;
      GREF.searchQuery = "";
      GREF.searchResults = null;
      renderGenomeRefTree();
    };
  }

  const clearSel = $("orgRefClearSel");
  if (clearSel) clearSel.onclick = () => clearOrganSelection();

  document.querySelectorAll("#orgRegionBar [data-org-region]").forEach((btn) => {
    btn.onclick = () => {
      const reg = btn.dataset.orgRegion;
      if (reg === "skeleton" && ORG.viewMode === "surface") {
        ORG.viewMode = "xray";
        document.querySelectorAll("[data-org-view]").forEach((b) => b.classList.toggle("on", b.dataset.orgView === "xray"));
        _syncOrgAnimLoop();
      }
      selectOrganRegion(reg, { source: "region-pill" });
    };
  });
}

async function loadGenomeRefSpecies(species) {
  const sp = _normOrgSpecies(species);
  GREF.species = sp;
  GREF.childrenCache = {};
  GREF.nodeById = {};
  GREF.expanded = new Set(["root"]);
  GREF.highlightedNodeIds = new Set();
  GREF.selectedNodeId = null;
  GREF.searchQuery = "";
  GREF.searchResults = null;
  ORG.selectedRegion = null;
  ORG.selectedHitPoint = null;
  _syncRegionSelectionUI();

  const searchIn = $("orgRefSearch");
  if (searchIn) searchIn.value = "";
  const searchClear = $("orgRefSearchClear");
  if (searchClear) searchClear.hidden = true;
  const banner = $("orgRefSelBanner");
  if (banner) banner.hidden = true;

  try {
    const [st, rootData] = await Promise.all([
      api("/api/genome/ref/status?species=" + encodeURIComponent(sp)),
      api("/api/genome/ref/tree?species=" + encodeURIComponent(sp) + "&node_id=root"),
    ]);
    GREF.status = st;
    GREF.childrenCache["root"] = rootData.children || [];
    for (const ch of GREF.childrenCache["root"]) GREF.nodeById[ch.id] = ch;

    const asmChip = $("orgRefAssemblyChip");
    const asmDefault = { mouse: "GRCm39", rabbit: "mOryCun1.1", cat: "F.catus_Fca126_mat1.0", horse: "EquCab3.0", human: "GRCh38" };
    if (asmChip) asmChip.textContent = st.assembly || asmDefault[sp] || "GRCm39";
    const metaLine = $("orgRefMetaLine");
    if (metaLine) {
      metaLine.textContent =
        st.chromosome_count + " chrs · " + st.gene_count + " loci (" +
        st.coupled_gene_count + " MODEL)" + (st.fasta_loaded ? " · .fai FASTA" : " · preset");
    }
    const insp = $("orgRefInspector");
    if (insp) {
      insp.innerHTML = '<div class="muted small">Click any organ in 3D, an organ badge, or a gene above to inspect responsible loci.</div>';
    }
    renderGenomeRefTree();
  } catch (e) {
    const metaLine = $("orgRefMetaLine");
    if (metaLine) metaLine.textContent = "Index load error: " + e.message;
  }
}

async function _ensureTreeNodeLoaded(nodeId) {
  if (GREF.childrenCache[nodeId]) return GREF.childrenCache[nodeId];
  const data = await api(
    "/api/genome/ref/tree?species=" + encodeURIComponent(GREF.species) +
    "&node_id=" + encodeURIComponent(nodeId)
  );
  const children = data.children || [];
  GREF.childrenCache[nodeId] = children;
  for (const ch of children) GREF.nodeById[ch.id] = ch;
  return children;
}

async function toggleGenomeRefNode(nodeId) {
  if (GREF.expanded.has(nodeId)) {
    GREF.expanded.delete(nodeId);
    renderGenomeRefTree();
    return;
  }
  GREF.expanded.add(nodeId);
  if (!GREF.childrenCache[nodeId]) {
    try {
      await _ensureTreeNodeLoaded(nodeId);
    } catch (e) {
      toast("Tree expand error: " + e.message, false);
    }
  }
  renderGenomeRefTree();
}

async function runGenomeRefSearch(q) {
  GREF.searchQuery = q;
  if (!q) {
    GREF.searchResults = null;
    renderGenomeRefTree();
    return;
  }
  try {
    const data = await api(
      "/api/genome/ref/search?species=" + encodeURIComponent(GREF.species) +
      "&q=" + encodeURIComponent(q)
    );
    GREF.searchResults = data.results || [];
    for (const r of GREF.searchResults) GREF.nodeById[r.id] = r;
    renderGenomeRefTree();
  } catch (e) {
    toast("Genome search error: " + e.message, false);
  }
}

function _syncRegionSelectionUI() {
  const reg = ORG.selectedRegion;
  document.querySelectorAll("#orgRegionBar [data-org-region]").forEach((btn) => {
    btn.classList.toggle("sel", btn.dataset.orgRegion === reg);
  });
  document.querySelectorAll("#orgAnatomyLegend [data-org-region]").forEach((btn) => {
    btn.classList.toggle("sel", btn.dataset.orgRegion === reg);
  });
}

function clearOrganSelection() {
  ORG.selectedRegion = null;
  ORG.selectedHitPoint = null;
  GREF.highlightedNodeIds = new Set();
  const banner = $("orgRefSelBanner");
  if (banner) banner.hidden = true;
  _syncRegionSelectionUI();
  renderGenomeRefTree();
  drawOrganism3D();
}

async function selectOrganRegion(regionId, opts) {
  const options = opts || {};
  ORG.selectedRegion = regionId;
  ORG.selectedHitPoint = options.hitPoint || null;
  _syncRegionSelectionUI();
  drawOrganism3D();

  // Clear active text search so the full tree auto-expands cleanly to highlighted loci
  if (GREF.searchQuery) {
    GREF.searchQuery = "";
    GREF.searchResults = null;
    const searchIn = $("orgRefSearch");
    if (searchIn) searchIn.value = "";
    const searchClear = $("orgRefSearchClear");
    if (searchClear) searchClear.hidden = true;
  }

  try {
    const data = await api(
      "/api/genome/ref/organ_loci?species=" + encodeURIComponent(GREF.species) +
      "&region=" + encodeURIComponent(regionId)
    );
    const loci = data.loci || [];
    GREF.highlightedNodeIds = new Set(loci.map((l) => l.id));

    const banner = $("orgRefSelBanner");
    const bannerTxt = $("orgRefSelText");
    if (banner && bannerTxt) {
      banner.hidden = false;
      bannerTxt.textContent =
        "Selected: " + (data.region_label || regionId) + " — " + loci.length +
        " loci (" + (data.coupled_count || 0) + " MODEL · " + (data.reference_count || 0) + " REF)";
    }

    // Load and expand every ancestor along path_ids for all responsible loci
    const ancestorsToLoad = new Set();
    for (const loc of loci) {
      GREF.nodeById[loc.id] = loc;
      const path = loc.path_ids || [];
      for (let i = 0; i < path.length - 1; i++) {
        ancestorsToLoad.add(path[i]);
        GREF.expanded.add(path[i]);
      }
    }
    await Promise.all(Array.from(ancestorsToLoad).map((aid) => _ensureTreeNodeLoaded(aid)));
    renderGenomeRefTree();

    // Scroll first highlighted gene into view
    const treeEl = $("orgRefTree");
    if (treeEl) {
      const firstHl = treeEl.querySelector(".gref-row.hl");
      if (firstHl && firstHl.scrollIntoView) {
        firstHl.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }

    if (!options.keepInspector && loci.length > 0) {
      GREF.selectedNodeId = loci[0].id;
      await inspectGenomeRefNode(loci[0]);
      renderGenomeRefTree();
    }
  } catch (e) {
    toast("Organ-loci lookup error: " + e.message, false);
  }
}

async function inspectGenomeRefNode(node) {
  const insp = $("orgRefInspector");
  if (!insp || !node) return;
  const badge = node.coupled_to_model
    ? '<span class="gref-badge model" title="Actively coupled to the 3D organism &amp; physiology simulator">MODEL</span>'
    : '<span class="gref-badge ref" title="Reference-annotated organ/region locus (not kinetically simulated in 3D)">REF</span>';
  const organsHtml = (node.organs || []).map((o) =>
    '<button type="button" class="gref-organ-tag' + (ORG.selectedRegion === o ? " active" : "") +
    '" data-insp-organ="' + esc(o) + '">' + esc(GREF.regionLabels[o] || o) + "</button>"
  ).join("");
  const countsTxt = (node.transcript_count != null)
    ? (" · " + node.transcript_count + " tx · " + (node.exon_count || 0) + " exons")
    : "";
  const jumpBtn = (node.coupled_to_model && node.model_locus)
    ? '<button type="button" class="btn primary small" id="grefJumpLocusBtn" data-jump-locus="' + esc(node.model_locus) + '">Jump to ' + esc(node.model_locus) + ' Allele Control →</button>'
    : "";

  insp.innerHTML =
    '<div class="gref-insp-head">' +
      '<span class="gref-insp-sym">' + esc(node.symbol || node.label) + "</span>" +
      badge +
      '<span class="gref-insp-coord">' + esc(node.contig || "") + ":" + Number(node.start || 0).toLocaleString() + "–" + Number(node.end || 0).toLocaleString() + " (" + esc(node.strand || "+") + ")" + esc(countsTxt) + "</span>" +
    "</div>" +
    (node.name && node.name !== node.symbol ? '<div class="muted small">' + esc(node.name) + "</div>" : "") +
    (node.role ? '<div class="gref-insp-role">' + esc(node.role) + "</div>" : "") +
    (organsHtml ? '<div class="gref-insp-tags">' + organsHtml + "</div>" : "") +
    '<div id="grefSliceBox" class="muted small"></div>' +
    (jumpBtn ? '<div class="gref-insp-actions">' + jumpBtn + "</div>" : "");

  insp.querySelectorAll("[data-insp-organ]").forEach((b) => {
    b.onclick = () => {
      const reg = b.dataset.inspOrgan;
      const internalIds = ["skeleton", "ribcage", "brain", "heart", "lungs", "liver", "gi_tract", "kidneys"];
      if (internalIds.includes(reg) && ORG.viewMode === "surface") {
        ORG.viewMode = "xray";
        document.querySelectorAll("[data-org-view]").forEach((x) => x.classList.toggle("on", x.dataset.orgView === "xray"));
        _syncOrgAnimLoop();
      }
      selectOrganRegion(reg, { source: "inspector", keepInspector: true });
    };
  });

  const jBtn = $("grefJumpLocusBtn");
  if (jBtn) {
    jBtn.onclick = () => {
      const sym = jBtn.dataset.jumpLocus;
      const sel = document.querySelector('#orgLociGrid select[data-locus="' + CSS.escape(sym) + '"]');
      if (sel) {
        const card = sel.closest(".org-locus-item");
        if (card) {
          card.scrollIntoView({ block: "center", behavior: "smooth" });
          card.classList.add("flash");
          setTimeout(() => card.classList.remove("flash"), 1400);
        }
        sel.focus();
      }
    };
  }

  // Fetch sequence slice preview (when local FASTA is loaded) or patch/coordinate summary
  if (node.contig && node.start && node.end) {
    try {
      const sl = await api(
        "/api/genome/ref/slice?species=" + encodeURIComponent(GREF.species) +
        "&contig=" + encodeURIComponent(node.contig) +
        "&start=" + encodeURIComponent(node.start) +
        "&end=" + encodeURIComponent(Math.min(node.end, node.start + 499))
      );
      const sb = $("grefSliceBox");
      if (!sb) return;
      if (sl.has_sequence && sl.sequence) {
        sb.innerHTML =
          '<div class="gref-insp-seq" title="FASTA .fai byte-offset slice (' + sl.length + ' bp)">' +
          esc(sl.sequence.slice(0, 180)) + (sl.sequence.length > 180 ? "…" : "") + "</div>";
      } else if (sl.applied_patches && sl.applied_patches.length) {
        sb.textContent = sl.applied_patches.length + " copy-on-write patch(es) active on this locus.";
      } else {
        sb.textContent = "Span: " + (node.end - node.start + 1).toLocaleString() + " bp · Load local FASTA (.fai) to view base pairs.";
      }
    } catch (_e) {
      // Non-fatal
    }
  }
}

function renderGenomeRefTree() {
  const container = $("orgRefTree");
  if (!container) return;

  if (GREF.searchResults !== null) {
    if (!GREF.searchResults.length) {
      container.innerHTML = '<div class="muted small" style="padding:10px">No loci matched "' + esc(GREF.searchQuery) + '".</div>';
      return;
    }
    container.innerHTML = GREF.searchResults.map((node) => _renderTreeRowHtml(node, 0, true)).join("");
    _bindTreeRowEvents(container);
    return;
  }

  const rootChildren = GREF.childrenCache["root"] || [];
  if (!rootChildren.length) {
    container.innerHTML = '<div class="muted small" style="padding:10px">No chromosomes indexed.</div>';
    return;
  }

  const parts = [];
  const renderBranch = (nodes, depth) => {
    for (const node of nodes) {
      parts.push('<div class="gref-node-wrap">');
      parts.push(_renderTreeRowHtml(node, depth, false));
      if (node.has_children && GREF.expanded.has(node.id)) {
        const ch = GREF.childrenCache[node.id];
        parts.push('<div class="gref-children">');
        if (ch && ch.length) {
          renderBranch(ch, depth + 1);
        } else {
          parts.push('<div class="muted small" style="padding:2px 8px 2px ' + (14 + (depth + 1) * 14) + 'px">Loading…</div>');
        }
        parts.push("</div>");
      }
      parts.push("</div>");
    }
  };
  renderBranch(rootChildren, 0);
  container.innerHTML = parts.join("");
  _bindTreeRowEvents(container);
}

function _renderTreeRowHtml(node, depth, isSearchResult) {
  const padLeft = 8 + depth * 13;
  const isExp = GREF.expanded.has(node.id);
  const isHl = GREF.highlightedNodeIds.has(node.id);
  const isSel = GREF.selectedNodeId === node.id;
  const caret = (!isSearchResult && node.has_children) ? (isExp ? "▾" : "▸") : "·";

  let kindBadge = "";
  if (node.kind === "chromosome" || node.kind === "scaffold") {
    kindBadge = '<span class="gref-kind chrom">chr</span>';
  } else if (node.kind === "bin") {
    kindBadge = '<span class="gref-kind bin">bin</span>';
  } else if (node.kind === "transcript") {
    kindBadge = '<span class="gref-kind tx">mRNA</span>';
  } else if (node.kind !== "gene" && node.kind !== "folder") {
    kindBadge = '<span class="gref-kind sub">' + esc(node.kind) + "</span>";
  }

  let scopeBadge = "";
  if (node.kind === "gene") {
    scopeBadge = node.coupled_to_model
      ? '<span class="gref-badge model">MODEL</span>'
      : '<span class="gref-badge ref">REF</span>';
  }

  let rightMeta = "";
  if (node.kind === "chromosome" || node.kind === "scaffold" || node.kind === "bin" || node.kind === "folder") {
    rightMeta = '<span class="gref-cnt">' + (node.count || 0) + "</span>";
  } else if (isSearchResult && node.contig) {
    rightMeta = '<span class="gref-cnt">' + esc(node.contig) + "</span>";
  }

  return (
    '<div class="gref-row' + (isHl ? " hl" : "") + (isSel ? " sel" : "") + '" ' +
      'data-gref-id="' + esc(node.id) + '" data-gref-kind="' + esc(node.kind) + '" ' +
      'style="padding-left:' + padLeft + 'px" title="' + esc(node.role || node.label) + '">' +
      '<span class="gref-caret" data-gref-toggle="' + esc(node.id) + '">' + caret + "</span>" +
      kindBadge +
      '<span class="gref-lbl">' + esc(node.label) + "</span>" +
      scopeBadge +
      rightMeta +
    "</div>"
  );
}

function _bindTreeRowEvents(container) {
  container.querySelectorAll(".gref-row").forEach((row) => {
    row.onclick = async (e) => {
      const nid = row.dataset.grefId;
      const kind = row.dataset.grefKind;
      const node = GREF.nodeById[nid];
      if (e.target && e.target.dataset && e.target.dataset.grefToggle && node && node.has_children) {
        await toggleGenomeRefNode(nid);
        return;
      }
      if (kind === "chromosome" || kind === "scaffold" || kind === "bin" || kind === "folder" || kind === "transcript") {
        if (node && node.has_children) await toggleGenomeRefNode(nid);
        return;
      }
      if (kind === "gene" && node) {
        GREF.selectedNodeId = nid;
        await inspectGenomeRefNode(node);
        // Highlight primary organ in 3D when clicking a gene in the tree
        if (node.organs && node.organs.length) {
          const primary = node.organs[0];
          const internalIds = ["skeleton", "ribcage", "brain", "heart", "lungs", "liver", "gi_tract", "kidneys"];
          if (internalIds.includes(primary) && ORG.viewMode === "surface") {
            ORG.viewMode = "xray";
            document.querySelectorAll("[data-org-view]").forEach((b) => b.classList.toggle("on", b.dataset.orgView === "xray"));
            _syncOrgAnimLoop();
          }
          ORG.selectedRegion = primary;
          ORG.selectedHitPoint = null;
          _syncRegionSelectionUI();
          drawOrganism3D();
        }
        renderGenomeRefTree();
      }
    };
  });
}

// -- 3D Ray-Casting Click Picker (Inverse MVP + Moller-Trumbore) -------------

function _mat4Invert(m) {
  const out = new Float32Array(16);
  const m00 = m[0], m01 = m[1], m02 = m[2], m03 = m[3];
  const m10 = m[4], m11 = m[5], m12 = m[6], m13 = m[7];
  const m20 = m[8], m21 = m[9], m22 = m[10], m23 = m[11];
  const m30 = m[12], m31 = m[13], m32 = m[14], m33 = m[15];

  const b00 = m00 * m11 - m01 * m10, b01 = m00 * m12 - m02 * m10;
  const b02 = m00 * m13 - m03 * m10, b03 = m01 * m12 - m02 * m11;
  const b04 = m01 * m13 - m03 * m11, b05 = m02 * m13 - m03 * m12;
  const b06 = m20 * m31 - m21 * m30, b07 = m20 * m32 - m22 * m30;
  const b08 = m20 * m33 - m23 * m30, b09 = m21 * m32 - m22 * m31;
  const b10 = m21 * m33 - m23 * m31, b11 = m22 * m33 - m23 * m32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  out[0] = (m11 * b11 - m12 * b10 + m13 * b09) * det;
  out[1] = (m02 * b10 - m01 * b11 - m03 * b09) * det;
  out[2] = (m31 * b05 - m32 * b04 + m33 * b03) * det;
  out[3] = (m22 * b04 - m21 * b05 - m23 * b03) * det;
  out[4] = (m12 * b08 - m10 * b11 - m13 * b07) * det;
  out[5] = (m00 * b11 - m02 * b08 + m03 * b07) * det;
  out[6] = (m32 * b02 - m30 * b05 - m33 * b01) * det;
  out[7] = (m20 * b05 - m22 * b02 + m23 * b01) * det;
  out[8] = (m10 * b10 - m11 * b08 + m13 * b06) * det;
  out[9] = (m01 * b08 - m00 * b10 - m03 * b06) * det;
  out[10] = (m30 * b04 - m31 * b02 + m33 * b00) * det;
  out[11] = (m21 * b02 - m20 * b04 - m23 * b00) * det;
  out[12] = (m11 * b07 - m10 * b09 - m12 * b06) * det;
  out[13] = (m00 * b09 - m01 * b07 + m02 * b06) * det;
  out[14] = (m31 * b01 - m30 * b03 - m32 * b00) * det;
  out[15] = (m20 * b03 - m21 * b01 + m22 * b00) * det;
  return out;
}

function _unprojectPoint(invM, nx, ny, nz) {
  const x = invM[0] * nx + invM[4] * ny + invM[8] * nz + invM[12];
  const y = invM[1] * nx + invM[5] * ny + invM[9] * nz + invM[13];
  const z = invM[2] * nx + invM[6] * ny + invM[10] * nz + invM[14];
  const w = invM[3] * nx + invM[7] * ny + invM[11] * nz + invM[15];
  if (Math.abs(w) < 1e-8) return null;
  return [x / w, y / w, z / w];
}

function _rayIntersectsMesh(orig, dir, verts, tris) {
  if (!verts || !tris || !tris.length) return null;
  let bestT = Infinity;
  let bestPt = null;
  const ox = orig[0], oy = orig[1], oz = orig[2];
  const dx = dir[0], dy = dir[1], dz = dir[2];
  const EPS = 1e-6;

  for (let i = 0; i < tris.length; i += 3) {
    const i0 = tris[i] * 3, i1 = tris[i + 1] * 3, i2 = tris[i + 2] * 3;
    const v0x = verts[i0], v0y = verts[i0 + 1], v0z = verts[i0 + 2];
    const e1x = verts[i1] - v0x, e1y = verts[i1 + 1] - v0y, e1z = verts[i1 + 2] - v0z;
    const e2x = verts[i2] - v0x, e2y = verts[i2 + 1] - v0y, e2z = verts[i2 + 2] - v0z;

    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;
    const a = e1x * hx + e1y * hy + e1z * hz;
    if (a > -EPS && a < EPS) continue;
    const f = 1.0 / a;
    const sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
    const u = f * (sx * hx + sy * hy + sz * hz);
    if (u < 0.0 || u > 1.0) continue;
    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v = f * (dx * qx + dy * qy + dz * qz);
    if (v < 0.0 || u + v > 1.0) continue;
    const t = f * (e2x * qx + e2y * qy + e2z * qz);
    if (t > EPS && t < bestT) {
      bestT = t;
      bestPt = [ox + dx * t, oy + dy * t, oz + dz * t];
    }
  }
  return bestPt ? { t: bestT, point: bestPt } : null;
}

function _classifyOuterHitRegion(pt, bounds, isRabbit) {
  const mn = bounds.min || [-50, 0, -20];
  const mx = bounds.max || [50, 40, 20];
  const nx = (pt[0] - mn[0]) / Math.max(1e-3, mx[0] - mn[0]);
  const ny = (pt[1] - mn[1]) / Math.max(1e-3, mx[1] - mn[1]);
  if (nx > 0.58 && ny > (isRabbit ? 0.58 : 0.66)) return "ears";
  if (nx < (isRabbit ? 0.14 : 0.24)) return "tail";
  if (ny < 0.28) return "limbs_muscle";
  return ORG.viewMode === "surface" ? "coat" : "body_frame";
}

function _pickOrganismAt(relX, relY, cssW, cssH) {
  const active = _getActiveMeshAndMeta();
  if (!active || !active.meshMean) return;
  const mesh = active.meshMean;
  const cam = _buildCamera(mesh, cssW / Math.max(1, cssH));
  const invM = _mat4Invert(cam.mvp);
  if (!invM) return;

  const ndcX = (relX / Math.max(1, cssW)) * 2.0 - 1.0;
  const ndcY = 1.0 - (relY / Math.max(1, cssH)) * 2.0;
  const nearPt = _unprojectPoint(invM, ndcX, ndcY, -1.0);
  const farPt = _unprojectPoint(invM, ndcX, ndcY, 1.0);
  if (!nearPt || !farPt) return;

  const vx = farPt[0] - nearPt[0], vy = farPt[1] - nearPt[1], vz = farPt[2] - nearPt[2];
  const vlen = Math.hypot(vx, vy, vz) || 1.0;
  const dir = [vx / vlen, vy / vlen, vz / vlen];

  const viewMode = ORG.viewMode || "surface";
  // 1. In X-Ray or Organs mode, test visible internal organs & skeleton first
  if (viewMode !== "surface" && active.anatomy && active.anatomy.groups) {
    let bestGroup = null;
    let bestHit = null;
    for (const g of active.anatomy.groups) {
      if (g.category === "skeleton" && !ORG.showSkeleton) continue;
      if (g.category === "organ" && !ORG.showOrgans) continue;
      const hit = _rayIntersectsMesh(nearPt, dir, g.verts, g.tris);
      if (hit && (!bestHit || hit.t < bestHit.t)) {
        bestHit = hit;
        bestGroup = g;
      }
    }
    if (bestGroup && bestHit) {
      selectOrganRegion(bestGroup.id, { source: "canvas-3d", hitPoint: bestHit.point });
      return;
    }
  }

  // 2. Test outer body mesh (Surface or X-Ray fallback)
  if (viewMode !== "organs") {
    const hit = _rayIntersectsMesh(nearPt, dir, mesh.positions, mesh.indices);
    if (hit) {
      const region = _classifyOuterHitRegion(hit.point, cam.bounds, active.speciesId);
      selectOrganRegion(region, { source: "canvas-3d", hitPoint: hit.point });
      return;
    }
  }

  // 3. Clicked empty space -> clear selection
  if (ORG.selectedRegion) clearOrganSelection();
}

// -- Oncology & PK/PD (educational in-silico ODE + allometric PK/PD model) -----
const ONC = {
  inited: false,
  species: null,
  presets: null,
  result: null,
  day: 0,
  showLesion: true,
  sphere: null,
  reqSeq: 0,
};

function _oncFmt(x, d) {
  if (x == null || !isFinite(x)) return "—";
  const a = Math.abs(x);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return Number(x).toExponential(2);
  return Number(x).toLocaleString(undefined, { maximumFractionDigits: d == null ? 1 : d });
}

function initOncologyPanel() {
  if (ONC.inited || !$("oncRunBtn")) return;
  ONC.inited = true;
  $("oncRunBtn").onclick = () => guarded(runOncologySimulation);
  $("oncDriverBtn").onclick = () => guarded(highlightOncologyDrivers);
  $("oncCancer").onchange = () => { _oncSyncPresetNote(); };
  $("oncDrug").onchange = () => {
    const d = _oncDrugPreset($("oncDrug").value);
    if (d) {
      $("oncDose").value = d.default_dose_mg_kg;
      const iv = String(d.default_interval_h);
      if (Array.from($("oncInterval").options).some((o) => o.value === iv)) $("oncInterval").value = iv;
    }
  };
  $("oncShowLesion").onchange = () => {
    ONC.showLesion = $("oncShowLesion").checked;
    if (ONC.showLesion) _oncEnterXray();
    drawOrganism3D();
  };
  $("oncDaySlider").oninput = () => {
    ONC.day = Number($("oncDaySlider").value);
    $("oncDayVal").textContent = String(ONC.day);
    drawOrganism3D();
  };
}

function _oncCancerPreset(id) {
  return ONC.presets ? ONC.presets.cancer_presets.find((c) => c.id === id) : null;
}
function _oncDrugPreset(id) {
  return ONC.presets ? ONC.presets.drug_presets.find((d) => d.id === id) : null;
}

function _oncSyncPresetNote() {
  const c = _oncCancerPreset($("oncCancer").value);
  const el = $("oncPresetNote");
  if (!c || !el) return;
  const matched = ONC.presets.matched_drug_for_cancer[c.id];
  const md = _oncDrugPreset(matched);
  el.textContent = c.description + " Target anatomy: " + c.target_organ + " · driver gene(s): " +
    (c.driver_symbols || c.drivers).join(", ") + (md ? " · matched preset: " + md.label : "");
}

async function onOncologySpeciesChanged(species) {
  initOncologyPanel();
initTsolPanel();
  if (!ONC.inited) return;
  const sp = species || ORG.species || "mouse";
  try {
    const data = await api("/api/organism/oncology/presets?species=" + encodeURIComponent(sp));
    ONC.presets = data.result;
    ONC.species = sp;
    const cSel = $("oncCancer");
    const dSel = $("oncDrug");
    const prevC = cSel.value;
    const prevD = dSel.value;
    cSel.innerHTML = ONC.presets.cancer_presets.map((c) =>
      '<option value="' + esc(c.id) + '">' + esc(c.label) + "</option>").join("");
    dSel.innerHTML = ONC.presets.drug_presets.map((d) =>
      '<option value="' + esc(d.id) + '">' + esc(d.label) + "</option>").join("");
    if (prevC && _oncCancerPreset(prevC)) cSel.value = prevC;
    if (prevD && _oncDrugPreset(prevD)) dSel.value = prevD;
    else {
      dSel.value = ONC.presets.matched_drug_for_cancer[cSel.value] || "none";
      const d = _oncDrugPreset(dSel.value);
      if (d) {
        $("oncDose").value = d.default_dose_mg_kg;
        if (Array.from($("oncInterval").options).some((o) => o.value === String(d.default_interval_h))) {
          $("oncInterval").value = String(d.default_interval_h);
        }
      }
    }
    const names = { mouse: "Mouse", rabbit: "Rabbit", cat: "Cat", horse: "Horse", human: "Human" };
    $("oncSpeciesLabel").textContent = "· " + (names[sp] || sp) + " · " +
      (ONC.presets.body_mass_kg >= 1 ? ONC.presets.body_mass_kg.toFixed(2) + " kg" : (ONC.presets.body_mass_g).toFixed(1) + " g");
    _oncSyncPresetNote();
    // Species changed: clear stale results from the previous species
    if (ONC.result && ONC.result.species !== sp) {
      ONC.result = null;
      $("oncCharts").hidden = true;
      $("oncLesionBar").hidden = true;
      $("oncKpis").innerHTML = '<div class="muted small">Species changed — run the simulation for ' + esc(names[sp] || sp) + " to refresh PK scaling and tumor dynamics.</div>";
      $("oncStatusChip").textContent = "Idle";
      drawOrganism3D();
    }
  } catch (e) {
    $("oncStatusChip").textContent = "Preset error";
  }
}

async function runOncologySimulation() {
  initOncologyPanel();
  const sp = ORG.species || "mouse";
  const chip = $("oncStatusChip");
  chip.textContent = "Running…";
  const initRaw = $("oncInitVol").value;
  const body = {
    species: sp,
    cancer_id: $("oncCancer").value,
    drug_id: $("oncDrug").value,
    dose_mg_kg: Number($("oncDose").value || 0),
    dosing_interval_h: Number($("oncInterval").value || 24),
    treatment_start_day: Number($("oncStart").value || 0),
    horizon_days: Number($("oncHorizon").value || 90),
    resistant_fraction: Math.max(0, Number($("oncResistant").value || 0)) / 100,
    compare_untreated: $("oncCompare").checked,
    genotype_overrides: Object.assign({}, ORG.genotype || {}),
    sex: $("orgSex") ? $("orgSex").value : undefined,
  };
  if (initRaw !== "" && isFinite(Number(initRaw))) body.initial_volume_mm3 = Number(initRaw);
  const seq = ++ONC.reqSeq;
  try {
    const data = await api("/api/organism/oncology/simulate", body);
    if (seq !== ONC.reqSeq) return;
    ONC.result = data.result;
    renderOncologyResult(ONC.result);
    chip.textContent = "Simulated · " + ONC.result.summary.recist_category;
  } catch (e) {
    chip.textContent = "Error";
    throw e;
  }
}

function renderOncologyResult(res) {
  const s = res.summary;
  const sc = res.species_scaling_summary || {};
  const kpis = [
    ['Computational RECIST-like', '<span class="onc-recist ' + esc(s.recist_category) + '">' + esc(s.recist_category) + '</span>', "approximation from simulated diameters"],
    ["Nadir volume change", (s.percent_change_nadir > 0 ? "+" : "") + _oncFmt(s.percent_change_nadir, 1) + "%", "nadir " + _oncFmt(s.nadir_volume_mm3, 1) + " mm³ on day " + _oncFmt(s.nadir_day, 0)],
    ["Final volume", _oncFmt(s.final_volume_mm3, 1) + " mm³", (s.percent_change_final > 0 ? "+" : "") + _oncFmt(s.percent_change_final, 1) + "% vs baseline" +
      (s.final_volume_vs_untreated_pct != null ? " · " + (s.final_volume_vs_untreated_pct > 0 ? "+" : "") + _oncFmt(s.final_volume_vs_untreated_pct, 1) + "% vs untreated" : "")],
    ["Progression-free", _oncFmt(s.progression_free_days, 0) + " days", "until ≥20% diameter increase"],
    ["Species t½ / Cmax", (s.half_life_h != null ? _oncFmt(s.half_life_h, 1) + " h" : "—") + " · " + _oncFmt(s.cmax_uM, 3) + " µM", "AUC₀₋₂₄ₕ " + _oncFmt(s.auc_24h_uM_h, 3) + " µM·h · M " + _oncFmt(sc.body_mass_kg, 3) + " kg"],
    ["Driver match", s.driver_match ? "Matched" : (res.drug_ids.indexOf("none") >= 0 && res.drug_ids.length === 1 ? "Untreated" : "Not matched"),
      "drivers: " + (res.cancer.driver_symbols || res.driver_genes).join(", ")],
    ["Toxicity proxy", _oncFmt(s.toxicity_ratio, 2) + "× MTD", s.toxicity_warning ? "⚠ dose exceeds illustrative MTD proxy" : "dose / illustrative MTD proxy", s.toxicity_warning],
    ["Resistant fraction", _oncFmt(s.resistant_fraction_final * 100, 1) + "%", "of final tumor volume"],
  ];
  $("oncKpis").innerHTML = kpis.map((k) =>
    '<div class="onc-kpi"><span class="k">' + k[0] + '</span><span class="v' + (k[3] ? " onc-warn" : "") + '">' + k[1] +
    '</span><span class="s' + (k[3] ? " onc-warn" : "") + '">' + esc(k[2]) + "</span></div>").join("");
  $("oncCharts").hidden = false;
  $("oncTumorChart").innerHTML = _oncTumorSvg(res);
  $("oncPkChart").innerHTML = _oncPkSvg(res);
  $("oncLesionBar").hidden = false;
  const last = res.series[res.series.length - 1];
  const slider = $("oncDaySlider");
  slider.max = String(Math.round(last.day));
  ONC.day = Math.round(last.day);
  slider.value = String(ONC.day);
  $("oncDayVal").textContent = String(ONC.day);
  const L = res.lesion_3d;
  $("oncLesionInfo").textContent = "Lesion anchored in " + L.organ_label + " at [" + L.center_mm.map((v) => v.toFixed(1)).join(", ") +
    "] mm · display radius baseline " + L.baseline_radius_mm.toFixed(2) + " → final " + L.final_radius_mm.toFixed(2) + " mm";
  $("oncCaveat").textContent = res.scope_caveat + " " + s.recist_note;
  ONC.showLesion = $("oncShowLesion").checked;
  if (ONC.showLesion) {
    _oncEnterXray();
    if (typeof selectOrganRegion === "function") {
      selectOrganRegion(res.cancer.target_organ, { keepInspector: true }).catch(() => {});
    }
  }
  drawOrganism3D();
}

function _oncEnterXray() {
  if (ORG.viewMode === "surface") {
    ORG.viewMode = "xray";
    document.querySelectorAll("[data-org-view]").forEach((b) => b.classList.toggle("on", b.dataset.orgView === "xray"));
    if (typeof _syncOrgAnimLoop === "function") _syncOrgAnimLoop();
  }
}

function _oncScale(vals, logScale) {
  let lo = Math.min.apply(null, vals);
  let hi = Math.max.apply(null, vals);
  if (logScale) {
    lo = Math.log10(Math.max(lo, 1e-3));
    hi = Math.log10(Math.max(hi, 1e-2));
  }
  if (!isFinite(lo) || !isFinite(hi)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-12) hi = lo + 1;
  const pad = (hi - lo) * 0.06;
  return { lo: logScale ? lo : Math.max(0, lo - pad), hi: hi + pad };
}

function _oncTumorSvg(res) {
  const W = 560, H = 250, ml = 64, mr = 14, mt = 12, mb = 40;
  const series = res.series;
  const unt = res.untreated ? res.untreated.series : null;
  const all = [];
  series.forEach((p) => all.push(p.total_volume_mm3, p.sensitive_volume_mm3, p.resistant_volume_mm3));
  if (unt) unt.forEach((p) => all.push(p.total_volume_mm3));
  const sc = _oncScale(all.map((v) => Math.max(v, 1e-3)), true);
  const dmax = series[series.length - 1].day || 1;
  const X = (d) => ml + (d / dmax) * (W - ml - mr);
  const Y = (v) => mt + (1 - (Math.log10(Math.max(v, 1e-3)) - sc.lo) / (sc.hi - sc.lo)) * (H - mt - mb);
  const path = (arr, key) => arr.map((p, i) => (i ? "L" : "M") + X(p.day).toFixed(1) + "," + Y(p[key]).toFixed(1)).join(" ");
  let g = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Tumor volume over time">';
  g += '<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
  for (let e = Math.ceil(sc.lo); e <= Math.floor(sc.hi); e++) {
    const y = Y(Math.pow(10, e));
    g += '<line x1="' + ml + '" x2="' + (W - mr) + '" y1="' + y.toFixed(1) + '" y2="' + y.toFixed(1) + '" stroke="#22303c"/>';
    g += '<text x="' + (ml - 6) + '" y="' + (y + 3).toFixed(1) + '" fill="#8b98a5" font-size="10" text-anchor="end">10^' + e + "</text>";
  }
  const ticks = 6;
  for (let i = 0; i <= ticks; i++) {
    const d = (dmax * i) / ticks;
    g += '<text x="' + X(d).toFixed(1) + '" y="' + (H - mb + 15) + '" fill="#8b98a5" font-size="10" text-anchor="middle">' + Math.round(d) + "</text>";
  }
  g += '<text x="' + ((ml + W - mr) / 2) + '" y="' + (H - 6) + '" fill="#95a4b3" font-size="10.5" text-anchor="middle">Day</text>';
  const st = res.inputs.treatment_start_day;
  if (st > 0 && st < dmax && res.drug_ids.indexOf("none") < 0) {
    g += '<line x1="' + X(st).toFixed(1) + '" x2="' + X(st).toFixed(1) + '" y1="' + mt + '" y2="' + (H - mb) + '" stroke="#f0c060" stroke-dasharray="3,3"/>';
    g += '<text x="' + (X(st) + 3).toFixed(1) + '" y="' + (mt + 10) + '" fill="#f0c060" font-size="9.5">treatment start</text>';
  }
  if (unt) g += '<path d="' + path(unt, "total_volume_mm3") + '" fill="none" stroke="#9aa7b3" stroke-width="1.6" stroke-dasharray="6,4"/>';
  g += '<path d="' + path(series, "sensitive_volume_mm3") + '" fill="none" stroke="#5ef2df" stroke-width="1.6"/>';
  g += '<path d="' + path(series, "resistant_volume_mm3") + '" fill="none" stroke="#f0a050" stroke-width="1.6"/>';
  g += '<path d="' + path(series, "total_volume_mm3") + '" fill="none" stroke="#ff5fa2" stroke-width="2.4"/>';
  const legend = [["#ff5fa2", "Total"], ["#5ef2df", "Sensitive"], ["#f0a050", "Resistant"]];
  if (unt) legend.push(["#9aa7b3", "Untreated total"]);
  let lx = ml;
  legend.forEach((l) => {
    g += '<line x1="' + lx + '" x2="' + (lx + 16) + '" y1="' + (H - mb + 27) + '" y2="' + (H - mb + 27) + '" stroke="' + l[0] + '" stroke-width="2.2"' + (l[1] === "Untreated total" ? ' stroke-dasharray="5,3"' : "") + "/>";
    g += '<text x="' + (lx + 20) + '" y="' + (H - mb + 30) + '" fill="#c2d0dc" font-size="10">' + l[1] + "</text>";
    lx += 26 + l[1].length * 6;
  });
  g += "</svg>";
  return g;
}

function _oncPkSvg(res) {
  const W = 560, H = 250, ml = 60, mr = 52, mt = 12, mb = 40;
  const pk = res.pk_series;
  const series = res.series;
  const cmax = Math.max(1e-9, Math.max.apply(null, pk.map((p) => p.plasma_conc_uM)));
  const imax = Math.max(1e-6, Math.max.apply(null, series.map((p) => p.immune_activity)));
  const hmax = pk[pk.length - 1].time_h || 1;
  const X = (h) => ml + (h / hmax) * (W - ml - mr);
  const Yc = (v) => mt + (1 - v / (cmax * 1.08)) * (H - mt - mb);
  const Yi = (v) => mt + (1 - v / (imax * 1.15)) * (H - mt - mb);
  let g = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Plasma concentration and immune activity">';
  g += '<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
  for (let i = 0; i <= 4; i++) {
    const y = mt + (i / 4) * (H - mt - mb);
    g += '<line x1="' + ml + '" x2="' + (W - mr) + '" y1="' + y.toFixed(1) + '" y2="' + y.toFixed(1) + '" stroke="#22303c"/>';
    g += '<text x="' + (ml - 6) + '" y="' + (y + 3).toFixed(1) + '" fill="#8fb8ff" font-size="10" text-anchor="end">' + _oncFmt(cmax * 1.08 * (1 - i / 4), 3) + "</text>";
    g += '<text x="' + (W - mr + 6) + '" y="' + (y + 3).toFixed(1) + '" fill="#c9a0ff" font-size="10">' + (imax * 1.15 * (1 - i / 4)).toFixed(2) + "</text>";
  }
  for (let i = 0; i <= 6; i++) {
    const d = (hmax / 24) * i / 6;
    g += '<text x="' + X(d * 24).toFixed(1) + '" y="' + (H - mb + 15) + '" fill="#8b98a5" font-size="10" text-anchor="middle">' + Math.round(d) + "</text>";
  }
  g += '<text x="' + ((ml + W - mr) / 2) + '" y="' + (H - 6) + '" fill="#95a4b3" font-size="10.5" text-anchor="middle">Day</text>';
  g += '<path d="' + pk.map((p, i) => (i ? "L" : "M") + X(p.time_h).toFixed(1) + "," + Yc(p.plasma_conc_uM).toFixed(1)).join(" ") + '" fill="none" stroke="#6aa8ff" stroke-width="1.5"/>';
  g += '<path d="' + series.map((p, i) => (i ? "L" : "M") + X(p.day * 24).toFixed(1) + "," + Yi(p.immune_activity).toFixed(1)).join(" ") + '" fill="none" stroke="#c9a0ff" stroke-width="2"/>';
  g += '<line x1="' + ml + '" x2="' + (ml + 16) + '" y1="' + (H - mb + 27) + '" y2="' + (H - mb + 27) + '" stroke="#6aa8ff" stroke-width="2.2"/>';
  g += '<text x="' + (ml + 20) + '" y="' + (H - mb + 30) + '" fill="#c2d0dc" font-size="10">Plasma conc. (µM)</text>';
  g += '<line x1="' + (ml + 140) + '" x2="' + (ml + 156) + '" y1="' + (H - mb + 27) + '" y2="' + (H - mb + 27) + '" stroke="#c9a0ff" stroke-width="2.2"/>';
  g += '<text x="' + (ml + 160) + '" y="' + (H - mb + 30) + '" fill="#c2d0dc" font-size="10">Immune effector (normalized)</text>';
  g += "</svg>";
  return g;
}

async function highlightOncologyDrivers() {
  initOncologyPanel();
initTsolPanel();
  const c = _oncCancerPreset($("oncCancer").value);
  if (!c) return;
  const symbols = (c.driver_symbols || c.drivers).map((s) => s.toLowerCase());
  if (GREF.searchQuery) {
    GREF.searchQuery = "";
    GREF.searchResults = null;
    if ($("orgRefSearch")) $("orgRefSearch").value = "";
  }
  const found = [];
  for (const sym of symbols) {
    const data = await api("/api/genome/ref/search?species=" + encodeURIComponent(GREF.species) + "&q=" + encodeURIComponent(sym));
    for (const r of data.results || []) {
      const rs = String(r.gene_symbol || r.symbol || r.label || "").toLowerCase();
      if (rs === sym && !found.some((f) => f.id === r.id)) found.push(r);
    }
  }
  GREF.highlightedNodeIds = new Set(found.map((l) => l.id));
  const ancestors = new Set();
  for (const loc of found) {
    GREF.nodeById[loc.id] = loc;
    const path = loc.path_ids || [];
    for (let i = 0; i < path.length - 1; i++) {
      ancestors.add(path[i]);
      GREF.expanded.add(path[i]);
    }
  }
  await Promise.all(Array.from(ancestors).map((aid) => _ensureTreeNodeLoaded(aid)));
  renderGenomeRefTree();
  const banner = $("orgRefSelBanner");
  const bannerTxt = $("orgRefSelText");
  if (banner && bannerTxt) {
    banner.hidden = false;
    bannerTxt.textContent = "Oncology preset: " + c.label + " — driver gene(s) " +
      found.map((f) => f.gene_symbol || f.symbol || f.label).join(", ") + " highlighted (computational)";
  }
  const treeEl = $("orgRefTree");
  if (treeEl) {
    const firstHl = treeEl.querySelector(".gref-row.hl");
    if (firstHl && firstHl.scrollIntoView) firstHl.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  if (found.length) {
    GREF.selectedNodeId = found[0].id;
    await inspectGenomeRefNode(found[0]);
    renderGenomeRefTree();
  }
}

function _oncSphereMesh() {
  if (ONC.sphere) return ONC.sphere;
  const nLat = 14, nLon = 20;
  const pos = [], nrm = [], idx = [];
  for (let i = 0; i <= nLat; i++) {
    const th = (Math.PI * i) / nLat;
    for (let j = 0; j <= nLon; j++) {
      const ph = (2 * Math.PI * j) / nLon;
      const x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph);
      pos.push(x, y, z);
      nrm.push(x, y, z);
    }
  }
  for (let i = 0; i < nLat; i++) {
    for (let j = 0; j < nLon; j++) {
      const a = i * (nLon + 1) + j, b = a + nLon + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const col = [];
  for (let i = 0; i < pos.length / 3; i++) col.push(0.98, 0.25, 0.55);
  ONC.sphere = { positions: pos, normals: nrm, colors: col, indices: idx };
  return ONC.sphere;
}

function _oncLesionState() {
  const res = ONC.result;
  if (!res || !ONC.showLesion || !res.lesion_3d) return null;
  if (res.species !== (ORG.species || res.species)) return null;
  const L = res.lesion_3d;
  const s = res.series;
  let p = s[0];
  for (const q of s) { if (q.day <= ONC.day + 1e-9) p = q; }
  const v = Math.max(p.total_volume_mm3, 0);
  const rPhys = Math.pow((3 * v) / (4 * Math.PI), 1 / 3);
  let r = rPhys * (L.display_scale || 1);
  r = Math.min(r, L.max_radius_mm || r);
  return { L, r, day: p.day, vol: v, point: p };
}

function drawOncologyLesionGL(gl, cam) {
  const st = _oncLesionState();
  if (!st || !gl || !ORG.glProg || st.r <= 0.01) return;
  if (ORG.viewMode === "surface") return;
  const L = st.L;
  const ax = L.axes_ratio || [1, 1, 1];
  const c = L.center_mm;
  const sx = st.r * ax[0], sy = st.r * ax[1], sz = st.r * ax[2];
  // Column-major translate * scale
  const model = new Float32Array([
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, sz, 0,
    c[0], c[1], c[2], 1,
  ]);
  gl.disable(gl.DEPTH_TEST);
  _drawMeshGL(gl, ORG.glProg, _oncSphereMesh(), cam.mvp, cam.eye, false, 0.92, model, 0.55);
  gl.enable(gl.DEPTH_TEST);
}

function drawOncologyLesionHud(ctx, cam, cssW, cssH) {
  const st = _oncLesionState();
  if (!st || ORG.viewMode === "surface") return;
  const p = _projectWorld(cam.mvp, cssW, cssH, st.L.center_mm);
  if (!p) return;
  const txt = "Tumor lesion · " + st.L.organ_label + " · day " + Math.round(st.day) + " · " + _oncFmt(st.vol, 1) + " mm³";
  ctx.save();
  ctx.font = "600 10.5px Inter, system-ui, sans-serif";
  const tw = ctx.measureText(txt).width;
  const x = Math.max(8, Math.min(cssW - tw - 20, p.sx + 12));
  const y = Math.max(44, Math.min(cssH - 30, p.sy - 26));
  ctx.strokeStyle = "rgba(255, 95, 162, 0.9)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(p.sx, p.sy);
  ctx.lineTo(x + 6, y + 16);
  ctx.stroke();
  ctx.fillStyle = "rgba(40, 8, 24, 0.86)";
  ctx.strokeStyle = "rgba(255, 95, 162, 0.85)";
  ctx.beginPath();
  ctx.roundRect(x, y, tw + 14, 20, 10);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#ffd1e4";
  ctx.fillText(txt, x + 7, y + 14);
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Translational & Systems Oncology Lab (PhD-aligned 5-feature suite)
// ---------------------------------------------------------------------------
let TSOL_INIT = false;

function initTsolPanel() {
  if (TSOL_INIT || !$("tsolPanel")) return;
  TSOL_INIT = true;
  document.querySelectorAll(".tsol-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tsol-tab");
      document.querySelectorAll(".tsol-tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tsol-pane").forEach((p) => {
        p.hidden = p.id !== "tsolPane-" + target;
      });
    });
  });
  if ($("tsolRunSynergyBtn")) $("tsolRunSynergyBtn").addEventListener("click", runTsolSynergyAndSl);
  if ($("tsolRunMutBtn")) $("tsolRunMutBtn").addEventListener("click", runTsolMutationSweep);
  if ($("tsolRunOmicsBtn")) $("tsolRunOmicsBtn").addEventListener("click", runTsolOmicsPersonalize);
  if ($("tsolRunPlasBtn")) $("tsolRunPlasBtn").addEventListener("click", runTsolPlasticity);
  if ($("tsolRunDdgBtn")) $("tsolRunDdgBtn").addEventListener("click", runTsolDdgPropagate);
  if ($("tsolExportBtn")) $("tsolExportBtn").addEventListener("click", runTsolInteropExport);
  if ($("tsolImportBtn")) $("tsolImportBtn").addEventListener("click", runTsolInteropImport);
  if ($("tsolRunAuditBtn")) $("tsolRunAuditBtn").addEventListener("click", runTsolAplAudit);
}

function _tsolStatus(txt) {
  const el = $("tsolStatusChip");
  if (el) el.textContent = txt;
}

function _renderSynergyHeatmapSvg(res) {
  const mat = res.bliss_matrix || [];
  const n = mat.length;
  if (!n) return "";
  const cell = 44, ml = 62, mt = 24, W = ml + n * cell + 16, H = mt + n * cell + 46;
  let g = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Bliss synergy heatmap">';
  g += '<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
  for (let i = 0; i < n; i++) {
    g += '<text x="' + (ml - 6) + '" y="' + (mt + i * cell + 26) + '" fill="#9fb0c0" font-size="10" text-anchor="end">' + res.dose_multipliers[i] + "x</text>";
    g += '<text x="' + (ml + i * cell + 22) + '" y="' + (mt - 6) + '" fill="#9fb0c0" font-size="10" text-anchor="middle">' + res.dose_multipliers[i] + "x</text>";
    for (let j = 0; j < n; j++) {
      const v = mat[i][j];
      const resp = res.response_matrix[i][j];
      let fill = "#1a2430";
      if (i > 0 && j > 0) {
        const clamped = Math.max(-20, Math.min(20, v)) / 20;
        fill = clamped >= 0
          ? "rgba(63,193,176," + (0.18 + 0.65 * clamped).toFixed(2) + ")"
          : "rgba(230,90,90," + (0.18 + 0.65 * (-clamped)).toFixed(2) + ")";
      }
      const x = ml + j * cell, y = mt + i * cell;
      g += '<rect x="' + x + '" y="' + y + '" width="' + (cell - 2) + '" height="' + (cell - 2) + '" rx="4" fill="' + fill + '" stroke="#243342"/>';
      g += '<text x="' + (x + cell / 2 - 1) + '" y="' + (y + 19) + '" fill="#e8f1f8" font-size="10" font-weight="600" text-anchor="middle">' + (i === 0 || j === 0 ? Math.round(resp * 100) + "%" : (v >= 0 ? "+" : "") + v.toFixed(1)) + "</text>";
      g += '<text x="' + (x + cell / 2 - 1) + '" y="' + (y + 33) + '" fill="#8fa2b2" font-size="8.5" text-anchor="middle">E=' + Math.round(resp * 100) + "%</text>";
    }
  }
  const s = res.summary;
  g += '<text x="' + ml + '" y="' + (H - 18) + '" fill="#c9d7e3" font-size="10.5">Bliss mean ' + s.mean_bliss + " (peak " + s.peak_bliss + ") · Loewe " + s.mean_loewe + " · HSA " + s.mean_hsa + " · [" + s.classification + "]</text>";
  g += "</svg>";
  return g;
}

async function runTsolSynergyAndSl() {
  _tsolStatus("Running Synergy & SL...");
  try {
    const [synRes, slRes] = await Promise.all([
      api("/api/oncology/synergy", {
        cancer: $("tsolSynCancer").value,
        drug_a: $("tsolSynDrugA").value,
        drug_b: $("tsolSynDrugB").value,
        species: GREF.species || "human",
      }),
      api("/api/oncology/synthetic-lethality", { mode: $("tsolSlMode").value }),
    ]);
    const syn = synRes.result;
    const sl = slRes.result;
    $("tsolSynergyOut").innerHTML = _renderSynergyHeatmapSvg(syn);
    let rows = '<table class="tsol-table"><thead><tr><th>Pair</th><th>V_A</th><th>V_B</th><th>V_AB</th><th>S_AB</th><th>Pathway</th></tr></thead><tbody>';
    for (const p of (sl.pairs || []).slice(0, 8)) {
      const cls = p.sl_score <= -0.3 ? "ok" : (p.sl_score <= -0.1 ? "warn" : "");
      rows += "<tr><td><b>" + esc(p.gene_a) + "</b> + <b>" + esc(p.gene_b) + "</b></td><td>" + p.viability_a + "</td><td>" + p.viability_b + "</td><td>" + p.viability_ab + '</td><td><span class="tsol-badge ' + cls + '">' + p.sl_score + '</span></td><td class="muted">' + esc(p.pathway) + "</td></tr>";
    }
    rows += "</tbody></table>";
    $("tsolSlOut").innerHTML = rows;
    _tsolStatus("Synergy & SL ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolSynergyOut").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}

async function runTsolMutationSweep() {
  _tsolStatus("Running Mutation Sweep...");
  try {
    const data = await api("/api/oncology/mutation-sweep", {
      family: $("tsolMutFamily").value,
      species: GREF.species || "human",
    });
    const r = data.result;
    let h = '<table class="tsol-table"><thead><tr><th>Drug</th>' + r.variants.map((v) => "<th>" + esc(v) + "</th>").join("") + "</tr></thead><tbody>";
    for (const d of r.drugs) {
      h += "<tr><td><b>" + esc(d.drug_label) + "</b></td>";
      for (const c of d.cells) {
        h += '<td><span class="onc-recist ' + c.recist + '">' + c.recist + '</span><div class="muted" style="font-size:9.5px">' + c.ec50_fold_shift + "x · PFS " + c.pfs_day + "d</div></td>";
      }
      h += "</tr>";
    }
    h += "</tbody></table>";
    $("tsolMutOut").innerHTML = h;
    _tsolStatus("Mutation sweep ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolMutOut").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}

async function runTsolOmicsPersonalize() {
  _tsolStatus("Personalizing Omics...");
  try {
    const data = await api("/api/oncology/personalize", {
      cohort: $("tsolOmicsCohort").value,
      sample_count: 500,
    });
    const r = data.result;
    const sel = r.selected;
    let h = '<div class="small" style="margin-bottom:6px"><b>' + esc(sel.label) + "</b> (" + esc(sel.network) + ") — Prolif: <b>" + Math.round(sel.phenotypes.proliferation * 100) + "%</b>, Apop: <b>" + Math.round(sel.phenotypes.apoptosis * 100) + "%</b>, Diff: <b>" + Math.round(sel.phenotypes.differentiation * 100) + "%</b>, Quiesc: <b>" + Math.round(sel.phenotypes.quiescence * 100) + "%</b></div>";
    h += '<table class="tsol-table"><thead><tr><th>Cohort Profile</th><th>Prolif</th><th>Apop</th><th>Diff</th><th>Quiesc</th></tr></thead><tbody>';
    for (const c of r.cohort_comparison || []) {
      h += "<tr><td>" + esc(c.label) + "</td><td>" + Math.round(c.phenotypes.proliferation * 100) + "%</td><td>" + Math.round(c.phenotypes.apoptosis * 100) + "%</td><td>" + Math.round(c.phenotypes.differentiation * 100) + "%</td><td>" + Math.round(c.phenotypes.quiescence * 100) + "%</td></tr>";
    }
    h += "</tbody></table>";
    $("tsolOmicsOut").innerHTML = h;
    _tsolStatus("Omics ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolOmicsOut").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}

async function runTsolPlasticity() {
  _tsolStatus("Simulating Plasticity...");
  try {
    const data = await api("/api/oncology/plasticity", {
      drug: $("tsolPlasDrug").value,
      n_cells: Number($("tsolPlasCells").value || 250),
      plasticity_rate: Number($("tsolPlasRate").value || 0.08),
      noise_sigma: Number($("tsolPlasNoise").value || 0.45),
    });
    const r = data.result;
    const s = r.summary, dr = r.dose_response, tr = r.trajectories;
    $("tsolPlasKpis").innerHTML = [
      ["Persister Escape", s.persister_escape_day != null ? "Day " + s.persister_escape_day : "> " + r.horizon_days + "d", "Adapted ≥ 50%"],
      ["IC50 Fold Shift", dr.ic50_fold_shift + "x", dr.naive_ic50_uM + " → " + dr.adapted_ic50_uM + " µM"],
      ["Final Adapted", s.final_adapted_pct + "%", "DTP " + s.final_dtp_pct + "% · Sens " + s.final_sensitive_pct + "%"],
      ["Heterogeneity", "H=" + s.peak_shannon_entropy, "CV=" + s.final_cv_heterogeneity],
    ].map(([k, v, sub]) => '<div class="onc-kpi"><span class="k">' + k + '</span><span class="v">' + v + '</span><span class="s">' + sub + "</span></div>").join("");

    const W = 440, H = 190, ml = 40, mr = 14, mt = 14, mb = 32;
    const dmax = Math.max(1, tr.days[tr.days.length - 1]);
    const X = (d) => ml + (d / dmax) * (W - ml - mr);
    const Y = (v) => mt + (1 - v) * (H - mt - mb);
    let g = '<svg viewBox="0 0 ' + W + " " + H + '"><rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
    const drawLine = (arr, col) => '<path d="' + tr.days.map((d, i) => (i ? "L" : "M") + X(d).toFixed(1) + "," + Y(arr[i]).toFixed(1)).join(" ") + '" fill="none" stroke="' + col + '" stroke-width="2"/>';
    g += drawLine(tr.sensitive_fraction, "#3fc1b0");
    g += drawLine(tr.dtp_fraction, "#f0c060");
    g += drawLine(tr.adapted_fraction, "#ff7b7b");
    g += '<text x="' + ml + '" y="' + (H - 8) + '" fill="#3fc1b0" font-size="10">■ Sensitive</text>';
    g += '<text x="' + (ml + 78) + '" y="' + (H - 8) + '" fill="#f0c060" font-size="10">■ DTP</text>';
    g += '<text x="' + (ml + 126) + '" y="' + (H - 8) + '" fill="#ff7b7b" font-size="10">■ Adapted</text></svg>';
    $("tsolPlasTraj").innerHTML = g;

    const concs = dr.concentrations_uM.map((c) => Math.log10(Math.max(1e-6, c)));
    const cmin = concs[0], cmax = concs[concs.length - 1];
    const Xc = (lv) => ml + ((lv - cmin) / Math.max(0.1, cmax - cmin)) * (W - ml - mr);
    let g2 = '<svg viewBox="0 0 ' + W + " " + H + '"><rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
    g2 += '<path d="' + concs.map((lv, i) => (i ? "L" : "M") + Xc(lv).toFixed(1) + "," + Y(dr.naive_viability[i]).toFixed(1)).join(" ") + '" fill="none" stroke="#3fc1b0" stroke-width="2"/>';
    g2 += '<path d="' + concs.map((lv, i) => (i ? "L" : "M") + Xc(lv).toFixed(1) + "," + Y(dr.adapted_viability[i]).toFixed(1)).join(" ") + '" fill="none" stroke="#ff7b7b" stroke-width="2" stroke-dasharray="4 3"/>';
    g2 += '<text x="' + ml + '" y="' + (H - 8) + '" fill="#3fc1b0" font-size="10">— Naive (IC50 ' + dr.naive_ic50_uM + ' µM)</text>';
    g2 += '<text x="' + (ml + 170) + '" y="' + (H - 8) + '" fill="#ff7b7b" font-size="10">--- Adapted (IC50 ' + dr.adapted_ic50_uM + ' µM)</text></svg>';
    $("tsolPlasDr").innerHTML = g2;
    _tsolStatus("Plasticity ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolPlasTraj").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}

async function runTsolDdgPropagate() {
  _tsolStatus("Propagating ddG...");
  try {
    const data = await api("/api/oncology/ddg-propagate", {
      ddg_kcal: Number($("tsolDdgVal").value || 1.6),
      ddg_sigma: Number($("tsolDdgSig").value || 0.6),
      n_draws: Number($("tsolDdgDraws").value || 60),
      species: GREF.species || "human",
    });
    const r = data.result;
    const pk = r.organism_pkpd;
    const W = 460, H = 190, ml = 46, mr = 14, mt = 14, mb = 32;
    const dmax = Math.max(1, pk.days[pk.days.length - 1]);
    const vmax = Math.max(1, ...pk.volume_p95);
    const X = (d) => ml + (d / dmax) * (W - ml - mr);
    const Y = (v) => mt + (1 - v / (vmax * 1.08)) * (H - mt - mb);
    const poly = pk.days.map((d, i) => X(d).toFixed(1) + "," + Y(pk.volume_p95[i]).toFixed(1)).join(" ") + " " +
      pk.days.slice().reverse().map((d, ri) => {
        const i = pk.days.length - 1 - ri;
        return X(d).toFixed(1) + "," + Y(pk.volume_p05[i]).toFixed(1);
      }).join(" ");
    let g = '<svg viewBox="0 0 ' + W + " " + H + '"><rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#0f1419"/>';
    g += '<polygon points="' + poly + '" fill="rgba(63,193,176,0.22)"/>';
    g += '<path d="' + pk.days.map((d, i) => (i ? "L" : "M") + X(d).toFixed(1) + "," + Y(pk.volume_median[i]).toFixed(1)).join(" ") + '" fill="none" stroke="#5ef2df" stroke-width="2.2"/>';
    g += '<text x="' + ml + '" y="' + (H - 8) + '" fill="#c9d7e3" font-size="10">Kd ratio med ' + r.boltzmann_kd_ratio.median + "x (5–95%: " + r.boltzmann_kd_ratio.p05 + "–" + r.boltzmann_kd_ratio.p95 + "x) · RECIST: CR " + Math.round(pk.recist_probabilities.CR * 100) + "% PR " + Math.round(pk.recist_probabilities.PR * 100) + "% SD " + Math.round(pk.recist_probabilities.SD * 100) + "% PD " + Math.round(pk.recist_probabilities.PD * 100) + "%</text></svg>";
    if (r.logical_network) {
      const lp = r.logical_network.proliferative;
      g += '<div class="muted small" style="margin-top:4px">Cell-scale APL (' + esc(r.logical_network.target_node) + '): P(prolif) median ' + lp.median + " [5–95%: " + lp.p05 + "–" + lp.p95 + "]</div>";
    }
    $("tsolDdgOut").innerHTML = g;
    _tsolStatus("ddG propagation ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolDdgOut").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}

async function runTsolInteropExport() {
  _tsolStatus("Exporting model...");
  try {
    const fmt = $("tsolInteropFmt").value;
    const data = await api("/api/logical/interop/export", { model: "apl", format: fmt });
    const r = data.result;
    if (r.format === "sbml-qual") {
      $("tsolInteropText").value = r.content;
      $("tsolInteropOut").textContent = "Exported " + r.filename + " (" + r.n_species + " species, " + r.n_rules + " rules).";
    } else if (r.format === "maboss") {
      $("tsolInteropText").value = r.bnd;
      $("tsolInteropOut").textContent = "Exported " + r.filename_bnd + " + " + r.filename_cfg + " (" + r.n_species + " species).";
    } else {
      $("tsolInteropText").value = r.base64.slice(0, 600) + "...";
      $("tsolInteropOut").textContent = "Exported " + r.filename + " (" + r.bytes + " bytes base64 ZIP).";
    }
    _tsolStatus("Export ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolInteropOut").textContent = String(e);
  }
}

async function runTsolInteropImport() {
  _tsolStatus("Importing model...");
  try {
    const fmt = $("tsolInteropFmt").value === "maboss" ? "maboss" : "sbml";
    const text = $("tsolInteropText").value;
    const data = await api("/api/logical/interop/import", { format: fmt, content: text, bnd: text });
    const r = data.result;
    $("tsolInteropOut").textContent = "Imported " + r.model_id + " (" + r.format + "): " + r.n_species + " species, " + r.n_rules + " rules, " + r.n_fixed_points + " exact fixed points.";
    _tsolStatus("Import verified");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolInteropOut").textContent = String(e);
  }
}

async function runTsolAplAudit() {
  _tsolStatus("Running APL Audit...");
  try {
    const data = await api("/api/logical/apl-audit?sample_count=1200");
    const r = data.result;
    const exc = r.exclusive_protocol, pub = r.published_marginal_protocol;
    let h = '<div class="small" style="margin-bottom:8px;line-height:1.45">' + esc(r.root_cause_summary) + "</div>";
    h += '<table class="tsol-table"><thead><tr><th>Protocol</th><th>Blocks Diff</th><th>Blocks Prolif</th><th>Extra</th><th>Published Match</th></tr></thead><tbody>';
    h += '<tr><td><b>Strict Exclusive</b></td><td>' + exc.blocking_differentiation.length + "</td><td>" + exc.blocking_proliferation.length + "</td><td>" + esc([...exc.extra_blocking_differentiation, ...exc.extra_blocking_proliferation].join(", ")) + '</td><td><span class="tsol-badge warn">Hybrid in "other"</span></td></tr>';
    h += '<tr><td><b>Published Marginal</b></td><td>' + pub.blocking_differentiation.length + "/3</td><td>" + pub.blocking_proliferation.length + '/10</td><td>None</td><td><span class="tsol-badge ok">100% Exact Match</span></td></tr>';
    h += "</tbody></table>";
    const e2 = r.spotlight_perturbations["E2F1 OE"], sp = r.spotlight_perturbations["SPI1 OE"];
    if (e2 && sp) {
      h += '<div class="muted small" style="margin-top:6px"><b>E2F1 OE:</b> hybrid (E2F1=1, SPI1=1, CDKN1A=1) P=' + e2.exclusive_other_hybrid_prob + ", marginal P(SPI1=1)=" + e2.marginal_spi1_prob + " · <b>SPI1 OE:</b> hybrid (E2F1=1, SPI1=1, CDKN1A=0) P=" + sp.exclusive_other_hybrid_prob + ", marginal P(E2F1=1)=" + sp.marginal_e2f1_prob + "</div>";
    }
    $("tsolAuditOut").innerHTML = h;
    _tsolStatus("APL Audit ready");
  } catch (e) {
    _tsolStatus("Error");
    $("tsolAuditOut").innerHTML = '<div class="onc-warn small">' + esc(String(e)) + "</div>";
  }
}
