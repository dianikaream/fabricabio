"""CoLoMoTo logical network backend wrapping GINsim, bioLQM, MaBoSS, cmaboss, and mpbn.

Supported CoLoMoTo components (reported honestly by colomoto_toolchain_status()):
- GINsim (Java GINsim.jar + Python ginsim via py4j): native .zginml / .ginml
  model loading and conversion to bioLQM (ginsim.to_biolqm).
- bioLQM (Java GINsim.jar + Python biolqm + clingo CLI): exact fixed points
  (biolqm.fixpoints), minimal trap spaces (biolqm.trapspaces), node and edgetic
  perturbations (biolqm.perturbation), and format conversions between .zginml,
  SBML-qual, .bnet, and MaBoSS (biolqm.save, biolqm.to_maboss).
- MaBoSS (MaBoSS CLI + Python maboss / pymaboss) and cmaboss (C++ MaBoSS Python
  bindings): continuous-time Markov chain stochastic simulations.
- mpbn (clingo ASP solver): fast exact fixed points and minimal trap spaces
  under most-permissive / asynchronous semantics.

When Java/GINsim/bioLQM are not installed on a host, the backend degrades cleanly
to mpbn + cmaboss or to the pure-Python PythonLogicalBackend.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..engine.control import checkpoint
from .logical_base import (
    AttractorResult,
    LogicalModelData,
    LogicalPerturbation,
    StochasticResult,
    compile_perturbed_rules,
    parse_sbml_qual,
)
from .logical_python import PythonLogicalBackend

_CLI_VERSION_CACHE: dict[tuple[str, str], str | None] = {}
_LQM_CACHE: dict[tuple[str, int, int], Any] = {}


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cli_version(exe_path: str | None, args: Sequence[str], *, tool_key: str) -> str | None:
    if not exe_path:
        return None
    cache_key = (tool_key, exe_path)
    if cache_key in _CLI_VERSION_CACHE:
        return _CLI_VERSION_CACHE[cache_key]
    try:
        proc = subprocess.run(
            [exe_path, *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        first_line = out.splitlines()[0].strip() if out else None
    except Exception:
        first_line = None
    _CLI_VERSION_CACHE[cache_key] = first_line
    return first_line


def _has_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


def colomoto_toolchain_status() -> dict[str, Any]:
    """Report live availability and versions of CoLoMoTo components on this host.

    Does not spawn the GINsim/Java gateway merely to probe availability, so it is
    safe and fast to call from API endpoints and when Java/GINsim are absent.
    """
    java_path = shutil.which("java")
    ginsim_cli_path = shutil.which("GINsim")
    biolqm_cli_path = shutil.which("bioLQM")
    maboss_cli_path = shutil.which("MaBoSS")
    clingo_cli_path = shutil.which("clingo")

    has_java = java_path is not None
    has_ginsim_cli = ginsim_cli_path is not None
    has_biolqm_cli = biolqm_cli_path is not None
    has_maboss_cli = maboss_cli_path is not None
    has_clingo_cli = clingo_cli_path is not None

    has_mpbn = _has_module("mpbn")
    has_clingo = _has_module("clingo")
    has_cmaboss = _has_module("cmaboss")
    has_maboss_py = _has_module("maboss")
    has_ginsim_py = _has_module("ginsim")
    has_biolqm_py = _has_module("biolqm")
    has_pyboolnet = _has_module("pyboolnet")

    # Python ginsim & biolqm require both the Python package and the Java GINsim launcher.
    ginsim_ready = bool(has_ginsim_py and has_java and has_ginsim_cli)
    biolqm_ready = bool(has_biolqm_py and has_java and has_ginsim_cli)
    # pymaboss works with either MaBoSS CLI or cmaboss backend.
    maboss_ready = bool(has_maboss_py and (has_maboss_cli or has_cmaboss))

    versions: dict[str, str | None] = {
        "java": _cli_version(java_path, ["-version"], tool_key="java"),
        "ginsim": _pkg_version("ginsim") if has_ginsim_py else None,
        "biolqm": _pkg_version("ginsim") if has_biolqm_py else None,
        "maboss": _pkg_version("maboss") if has_maboss_py else None,
        "maboss_cli": _cli_version(maboss_cli_path, ["--version"], tool_key="maboss_cli"),
        "cmaboss": _pkg_version("cmaboss") if has_cmaboss else None,
        "mpbn": _pkg_version("mpbn") if has_mpbn else None,
        "clingo": _pkg_version("clingo") if has_clingo else None,
        "clingo_cli": _cli_version(clingo_cli_path, ["--version"], tool_key="clingo_cli"),
    }

    full_ready = bool(
        has_java and ginsim_ready and biolqm_ready and maboss_ready and has_cmaboss and has_mpbn
    )

    return {
        "mpbn": has_mpbn,
        "clingo": has_clingo,
        "clingo_cli": has_clingo_cli,
        "cmaboss": has_cmaboss,
        "maboss": maboss_ready,
        "maboss_cli": has_maboss_cli,
        "biolqm": biolqm_ready,
        "biolqm_cli": has_biolqm_cli,
        "ginsim": ginsim_ready,
        "ginsim_cli": has_ginsim_cli,
        "pyboolnet": has_pyboolnet,
        "java": has_java,
        "full_colomoto_ready": full_ready,
        "versions": versions,
        "paths": {
            "java": java_path,
            "GINsim": ginsim_cli_path,
            "bioLQM": biolqm_cli_path,
            "MaBoSS": maboss_cli_path,
            "clingo": clingo_cli_path,
        },
    }


# Backwards-compatible alias
toolchain_status = colomoto_toolchain_status


def _require_ginsim_biolqm() -> tuple[Any, Any]:
    st = colomoto_toolchain_status()
    if not (st["ginsim"] and st["biolqm"]):
        raise RuntimeError(
            "GINsim and bioLQM require Java, the 'GINsim' launcher, and the 'ginsim' "
            "Python package. See environment-colomoto.yml or scripts/setup_colomoto.sh."
        )
    import biolqm
    import ginsim

    return ginsim, biolqm


def _load_biolqm_object(path: Path) -> Any:
    """Load a .zginml/.ginml/.sbml/.bnet file into a bioLQM Java object (cached by mtime)."""
    ginsim, biolqm = _require_ginsim_biolqm()
    resolved = path.resolve()
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    if cache_key in _LQM_CACHE:
        return _LQM_CACHE[cache_key]

    suffix = resolved.suffix.lower()
    if suffix in (".zginml", ".ginml"):
        lrg = ginsim.load(str(resolved))
        lqm = ginsim.to_biolqm(lrg)
    else:
        lqm = biolqm.load(str(resolved))
    _LQM_CACHE[cache_key] = lqm
    return lqm


def load_zginml(path: str | Path) -> LogicalModelData:
    """Load a GINsim .zginml / .ginml model natively via GINsim + bioLQM."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GINsim model not found: {p}")
    _ginsim, biolqm = _require_ginsim_biolqm()
    raw_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    lqm = _load_biolqm_object(p)

    with tempfile.TemporaryDirectory(prefix="fabricabio_zginml_") as tmpdir:
        tmp_sbml = Path(tmpdir) / f"{p.stem}.sbml"
        ok = biolqm.save(lqm, str(tmp_sbml), "sbml")
        if not ok or not tmp_sbml.is_file():
            raise RuntimeError(f"bioLQM failed to export {p} to SBML-qual")
        parsed = parse_sbml_qual(tmp_sbml)

    meta = tuple(
        sorted(
            {
                **dict(parsed.metadata),
                "source_format": p.suffix.lower().lstrip("."),
                "loaded_via": "ginsim+biolqm",
            }.items()
        )
    )
    return LogicalModelData(
        model_id=parsed.model_id,
        species=parsed.species,
        boolean_rules=parsed.boolean_rules,
        source_path=str(p),
        source_sha256=raw_sha,
        metadata=meta,
    )


def _format_biolqm_perturbation_spec(
    model: LogicalModelData,
    *,
    inputs: Mapping[str, int] | None = None,
    perturbations: Sequence[LogicalPerturbation] = (),
) -> str:
    """Translate Fabricabio inputs and LogicalPerturbations into bioLQM perturbation syntax."""
    tokens: list[str] = []
    if inputs:
        for node_id, lvl in inputs.items():
            if node_id not in model.species_map:
                raise KeyError(f"Unknown species {node_id!r} in model {model.model_id!r}")
            tokens.append(f"{node_id}%{int(lvl)}")
    for pert in perturbations:
        sp = model.species_map.get(pert.node)
        if sp is None:
            raise KeyError(f"Perturbation node {pert.node!r} not in model {model.model_id!r}")
        if pert.mode == "KO":
            tokens.append(f"{pert.node}%0")
        elif pert.mode == "OE":
            tokens.append(f"{pert.node}%{sp.max_level}")
        elif pert.mode == "clamp":
            assert pert.value is not None
            tokens.append(f"{pert.node}%{int(pert.value)}")
        elif pert.mode == "edgetic":
            assert pert.target is not None and pert.value is not None
            if pert.target not in model.species_map:
                raise KeyError(
                    f"Edgetic target {pert.target!r} not in model {model.model_id!r}"
                )
            tokens.append(f"{pert.node}:{pert.target}%{int(pert.value)}")
    return " ".join(tokens)


def convert_logical_model(
    src: str | Path,
    dst: str | Path,
    *,
    target_format: str | None = None,
) -> Path:
    """Convert a logical model between .zginml, SBML-qual (.sbml), .bnet, and MaBoSS via bioLQM."""
    src_p = Path(src)
    dst_p = Path(dst)
    if not src_p.is_file():
        raise FileNotFoundError(f"Source logical model not found: {src_p}")
    _ginsim, biolqm = _require_ginsim_biolqm()

    fmt = target_format
    if fmt is None:
        ext = dst_p.suffix.lower().lstrip(".")
        fmt_map = {
            "sbml": "sbml",
            "xml": "sbml",
            "bnet": "bnet",
            "bnd": "maboss",
            "maboss": "maboss",
            "ginml": "ginml",
            "zginml": "zginml",
        }
        fmt = fmt_map.get(ext, ext)

    lqm = _load_biolqm_object(src_p)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    ok = biolqm.save(lqm, str(dst_p), fmt)
    if not ok:
        raise RuntimeError(f"bioLQM failed to convert {src_p} to format {fmt!r} at {dst_p}")
    return dst_p


def export_to_maboss(
    model_or_path: LogicalModelData | str | Path,
    *,
    inputs: Mapping[str, int] | None = None,
    perturbations: Sequence[LogicalPerturbation] = (),
) -> Any:
    """Convert a logical model (.zginml, .sbml, or LogicalModelData) to a pymaboss Simulation."""
    _ginsim, biolqm = _require_ginsim_biolqm()
    if isinstance(model_or_path, LogicalModelData):
        lqm = _lqm_from_model_data(model_or_path)
        spec = _format_biolqm_perturbation_spec(
            model_or_path, inputs=inputs, perturbations=perturbations
        )
    else:
        p = Path(model_or_path)
        lqm = _load_biolqm_object(p)
        tokens: list[str] = []
        if inputs:
            tokens.extend(f"{k}%{int(v)}" for k, v in inputs.items())
        for pert in perturbations:
            if pert.mode == "KO":
                tokens.append(f"{pert.node}%0")
            elif pert.mode == "OE":
                tokens.append(f"{pert.node}%1")
            elif pert.mode == "clamp" and pert.value is not None:
                tokens.append(f"{pert.node}%{int(pert.value)}")
            elif pert.mode == "edgetic" and pert.target and pert.value is not None:
                tokens.append(f"{pert.node}:{pert.target}%{int(pert.value)}")
        spec = " ".join(tokens)

    if spec:
        lqm = biolqm.perturbation(lqm, spec)
    return biolqm.to_maboss(lqm)


def _lqm_from_model_data(model: LogicalModelData) -> Any:
    """Obtain a bioLQM Java object for a LogicalModelData (file-backed or in-memory .bnet)."""
    _ginsim, biolqm = _require_ginsim_biolqm()
    if model.source_path:
        p = Path(model.source_path)
        if p.is_file():
            return _load_biolqm_object(p)

    # In-memory model fallback: serialize Booleanized rules to a temporary .bnet file.
    lines = ["targets, factors"]
    for node, expr in model.boolean_rules:
        lines.append(f"{node}, {expr}")
    with tempfile.TemporaryDirectory(prefix="fabricabio_bnet_") as tmpdir:
        bnet_path = Path(tmpdir) / f"{model.model_id or 'model'}.bnet"
        bnet_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return biolqm.load(str(bnet_path))


def _build_maboss_strings(
    model: LogicalModelData,
    *,
    inputs: Mapping[str, int] | None = None,
    perturbations: Sequence[LogicalPerturbation] = (),
    initial_state: Mapping[str, int] | None = None,
    output_nodes: Sequence[str] = (),
    rate_multipliers: Mapping[str, tuple[float, float]] | None = None,
    max_time: float = 30.0,
    sample_count: int = 2000,
    seed: int = 42,
    threads: int = 4,
) -> tuple[str, str, list[tuple[str, float, float]]]:
    """Compile LogicalModelData + perturbations into MaBoSS .bnd and .cfg text."""
    ctx = compile_perturbed_rules(model, inputs=inputs, perturbations=perturbations)
    nodes = list(ctx.rules.keys())

    init_map: dict[str, int] = {n: 0 for n in nodes}
    if initial_state:
        for sp_id, lvl in initial_state.items():
            if sp_id in init_map:
                init_map[sp_id] = int(lvl)
            elif sp_id in model.species_map:
                for bnode, bval in model.booleanize_level(sp_id, int(lvl)).items():
                    init_map[bnode] = bval
    for n, expr in ctx.rules.items():
        if expr == "0":
            init_map[n] = 0
        elif expr == "1":
            init_map[n] = 1

    out_set = (
        set(output_nodes)
        if output_nodes
        else {s.id for s in model.species if not s.constant}
    )

    bnd_lines: list[str] = []
    cfg_lines: list[str] = []
    rate_mult_tuples: list[tuple[str, float, float]] = []
    rmap = rate_multipliers or {}

    for n in nodes:
        expr = ctx.rules[n]
        bnd_lines.append(
            f"Node {n} {{\n"
            f"  logic = ({expr});\n"
            f"  rate_up = @logic ? $u_{n} : 0;\n"
            f"  rate_down = @logic ? 0 : $d_{n};\n"
            f"}}"
        )
        u_m, d_m = rmap.get(n, (1.0, 1.0))
        if n in rmap:
            rate_mult_tuples.append((n, float(u_m), float(d_m)))
        cfg_lines.append(f"$u_{n} = {float(u_m):.8g};")
        cfg_lines.append(f"$d_{n} = {float(d_m):.8g};")
        cfg_lines.append(f"{n}.istate = {init_map[n]};")
        cfg_lines.append(f"{n}.is_internal = {0 if n in out_set else 1};")

    time_tick = max(0.5, float(max_time) / 60.0)
    cfg_lines.extend(
        [
            f"time_tick = {time_tick:.6g};",
            f"max_time = {float(max_time):.6g};",
            f"sample_count = {int(sample_count)};",
            "discrete_time = 0;",
            "use_physrandgen = 0;",
            f"seed_pseudorandom = {int(seed)};",
            f"thread_count = {int(threads)};",
        ]
    )
    return "\n".join(bnd_lines) + "\n", "\n".join(cfg_lines) + "\n", rate_mult_tuples


def _normalize_biolqm_state(
    model: LogicalModelData, raw: Mapping[str, Any]
) -> dict[str, int | str]:
    """Normalize a bioLQM fixpoint or trap-space dict into original species levels."""
    norm: dict[str, int | str] = {}
    for k, v in raw.items():
        if v in ("-", "*", None):
            norm[str(k)] = "*"
        else:
            norm[str(k)] = int(v)

    # bioLQM fixpoints use original species IDs directly, whereas trapspaces use Booleanized bits.
    if all(sp.id in norm for sp in model.species):
        return {sp.id: norm[sp.id] for sp in model.species}

    if not model.is_valid_boolean_state(norm):
        return {}
    return model.collapse_state(norm)


class ColomotoLogicalBackend:
    """Logical network backend wrapping CoLoMoTo's GINsim, bioLQM, MaBoSS, cmaboss, and mpbn.

    Parameters
    ----------
    engine:
        Exact attractor solver: "auto" (uses mpbn when installed, else biolqm),
        "biolqm" (Java bioLQM via GINsim gateway), or "mpbn" (clingo ASP).
    stochastic_engine:
        Stochastic CTMC engine: "auto" (uses cmaboss when installed, else maboss),
        "maboss" (pymaboss + MaBoSS CLI/cmaboss), or "cmaboss" (C++ MaBoSS).
    threads:
        Thread count for MaBoSS / cmaboss stochastic simulation.
    """

    supports_exact_attractors = True
    supports_stochastic = True

    def __init__(
        self,
        *,
        engine: str = "auto",
        stochastic_engine: str = "auto",
        threads: int = 4,
    ) -> None:
        if engine not in ("auto", "biolqm", "mpbn"):
            raise ValueError(f"engine must be 'auto', 'biolqm', or 'mpbn', got {engine!r}")
        if stochastic_engine not in ("auto", "maboss", "cmaboss"):
            raise ValueError(
                "stochastic_engine must be 'auto', 'maboss', or 'cmaboss', "
                f"got {stochastic_engine!r}"
            )
        self.engine = engine
        self.stochastic_engine = stochastic_engine
        self.threads = max(1, int(threads))

    @property
    def resolved_engine(self) -> str:
        st = colomoto_toolchain_status()
        if self.engine != "auto":
            return self.engine
        if st["mpbn"]:
            return "mpbn"
        if st["biolqm"]:
            return "biolqm"
        return "mpbn"

    @property
    def resolved_stochastic_engine(self) -> str:
        st = colomoto_toolchain_status()
        if self.stochastic_engine != "auto":
            return self.stochastic_engine
        if st["cmaboss"]:
            return "cmaboss"
        if st["maboss"]:
            return "maboss"
        return "cmaboss"

    @property
    def name(self) -> str:
        return f"colomoto-{self.resolved_engine}-{self.resolved_stochastic_engine}"

    @staticmethod
    def is_available() -> bool:
        st = colomoto_toolchain_status()
        has_attractor = bool(st["mpbn"] or st["biolqm"])
        has_stochastic = bool(st["cmaboss"] or st["maboss"])
        return has_attractor and has_stochastic

    def _find_attractors_biolqm(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        update_scheme: str = "asynchronous",
    ) -> AttractorResult:
        checkpoint("logical-colomoto-biolqm")
        _ginsim, biolqm = _require_ginsim_biolqm()
        st = colomoto_toolchain_status()

        lqm = _lqm_from_model_data(model)
        spec = _format_biolqm_perturbation_spec(
            model, inputs=inputs, perturbations=perturbations
        )
        if spec:
            lqm = biolqm.perturbation(lqm, spec)

        fps: list[tuple[tuple[str, int], ...]] = []
        for raw_fp in biolqm.fixpoints(lqm):
            checkpoint("logical-colomoto-biolqm")
            collapsed = _normalize_biolqm_state(model, raw_fp)
            if not collapsed:
                continue
            fps.append(tuple(sorted((k, int(v)) for k, v in collapsed.items())))

        tspaces: list[tuple[tuple[str, int | str], ...]] = []
        cyclic = False
        meta: list[tuple[str, Any]] = [("attractor_engine", "biolqm")]
        if st["clingo_cli"]:
            for raw_ts in biolqm.trapspaces(lqm):
                checkpoint("logical-colomoto-biolqm")
                collapsed = _normalize_biolqm_state(model, raw_ts)
                if not collapsed:
                    continue
                if any(v == "*" for v in collapsed.values()):
                    cyclic = True
                tspaces.append(tuple(sorted(collapsed.items())))
        else:
            tspaces = [tuple((k, v) for k, v in fp) for fp in fps]
            meta.append(("trapspaces_note", "clingo CLI unavailable; reported fixpoints only"))

        if update_scheme == "synchronous":
            ctx = compile_perturbed_rules(model, inputs=inputs, perturbations=perturbations)
            py_be = PythonLogicalBackend()
            sync_cyclic, n_cycles = py_be._probe_synchronous_cycles(model, ctx.rules)
            cyclic = cyclic or sync_cyclic
            meta.append(("synchronous_cycles_sampled", n_cycles))

        fps.sort()
        tspaces.sort()
        return AttractorResult(
            fixed_points=tuple(fps),
            minimal_trap_spaces=tuple(tspaces),
            cyclic_attractors_detected=cyclic,
            update_scheme=update_scheme,
            backend_name=self.name,
            metadata=tuple(meta),
        )

    def _find_attractors_mpbn(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        update_scheme: str = "asynchronous",
    ) -> AttractorResult:
        checkpoint("logical-colomoto")
        import mpbn

        ctx = compile_perturbed_rules(model, inputs=inputs, perturbations=perturbations)
        net = mpbn.MPBooleanNetwork(ctx.rules)

        fps: list[tuple[tuple[str, int], ...]] = []
        for s in net.fixedpoints():
            checkpoint("logical-colomoto")
            if not model.is_valid_boolean_state(s):
                continue
            collapsed = model.collapse_state(s)
            fps.append(tuple(sorted((k, int(v)) for k, v in collapsed.items())))

        tspaces: list[tuple[tuple[str, int | str], ...]] = []
        cyclic = False
        for ts in net.attractors():
            checkpoint("logical-colomoto")
            if not model.is_valid_boolean_state(ts):
                continue
            if any(v == "*" for v in ts.values()):
                cyclic = True
            collapsed = model.collapse_state(ts)
            tspaces.append(tuple(sorted(collapsed.items())))

        meta: list[tuple[str, Any]] = [("attractor_engine", "mpbn")]
        if update_scheme == "synchronous":
            py_be = PythonLogicalBackend()
            sync_cyclic, n_cycles = py_be._probe_synchronous_cycles(model, ctx.rules)
            cyclic = cyclic or sync_cyclic
            meta.append(("synchronous_cycles_sampled", n_cycles))

        fps.sort()
        tspaces.sort()
        return AttractorResult(
            fixed_points=tuple(fps),
            minimal_trap_spaces=tuple(tspaces),
            cyclic_attractors_detected=cyclic,
            update_scheme=update_scheme,
            backend_name=self.name,
            metadata=tuple(meta),
        )

    def find_attractors(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        update_scheme: str = "asynchronous",
    ) -> AttractorResult:
        if self.resolved_engine == "biolqm":
            return self._find_attractors_biolqm(
                model,
                inputs=inputs,
                perturbations=perturbations,
                update_scheme=update_scheme,
            )
        return self._find_attractors_mpbn(
            model,
            inputs=inputs,
            perturbations=perturbations,
            update_scheme=update_scheme,
        )

    def _simulate_stochastic_maboss(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        initial_state: Mapping[str, int] | None = None,
        output_nodes: Sequence[str] = (),
        rate_multipliers: Mapping[str, tuple[float, float]] | None = None,
        max_time: float = 30.0,
        sample_count: int = 2000,
        seed: int = 42,
    ) -> StochasticResult:
        checkpoint("logical-colomoto-maboss")
        import maboss

        st = colomoto_toolchain_status()
        bnd_str, cfg_str, rate_mult_tuples = _build_maboss_strings(
            model,
            inputs=inputs,
            perturbations=perturbations,
            initial_state=initial_state,
            output_nodes=output_nodes,
            rate_multipliers=rate_multipliers,
            max_time=max_time,
            sample_count=sample_count,
            seed=seed,
            threads=self.threads,
        )

        with tempfile.TemporaryDirectory(prefix="fabricabio_maboss_") as tmpdir:
            bnd_path = Path(tmpdir) / "model.bnd"
            cfg_path = Path(tmpdir) / "model.cfg"
            bnd_path.write_text(bnd_str, encoding="utf-8")
            cfg_path.write_text(cfg_str, encoding="utf-8")
            sim = maboss.load(str(bnd_path), str(cfg_path))
            checkpoint("logical-colomoto-maboss")
            use_cmaboss = not bool(st["maboss_cli"])
            res = sim.run(cmaboss=use_cmaboss)
            checkpoint("logical-colomoto-maboss")

            states_df = res.get_last_states_probtraj()
            nodes_df = res.get_last_nodes_probtraj()

        state_probs = tuple(
            sorted((str(col), float(states_df.iloc[-1][col])) for col in states_df.columns)
        )
        node_probs = tuple(
            sorted((str(col), float(nodes_df.iloc[-1][col])) for col in nodes_df.columns)
        )

        return StochasticResult(
            state_probabilities=state_probs,
            node_probabilities=node_probs,
            max_time=float(max_time),
            sample_count=int(sample_count),
            seed=int(seed),
            backend_name=self.name,
            rate_multipliers=tuple(sorted(rate_mult_tuples)),
        )

    def _simulate_stochastic_cmaboss(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        initial_state: Mapping[str, int] | None = None,
        output_nodes: Sequence[str] = (),
        rate_multipliers: Mapping[str, tuple[float, float]] | None = None,
        max_time: float = 30.0,
        sample_count: int = 2000,
        seed: int = 42,
    ) -> StochasticResult:
        checkpoint("logical-colomoto")
        import cmaboss

        bnd_str, cfg_str, rate_mult_tuples = _build_maboss_strings(
            model,
            inputs=inputs,
            perturbations=perturbations,
            initial_state=initial_state,
            output_nodes=output_nodes,
            rate_multipliers=rate_multipliers,
            max_time=max_time,
            sample_count=sample_count,
            seed=seed,
            threads=self.threads,
        )

        checkpoint("logical-colomoto")
        sim = cmaboss.MaBoSSSim(network_str=bnd_str, config_str=cfg_str)
        res = sim.run()
        checkpoint("logical-colomoto")

        probs, _times, states, _ = res.get_last_probtraj()
        state_probs = tuple(
            sorted((str(s), float(p)) for s, p in zip(states, probs[0], strict=True))
        )

        nprobs, _ntimes, nnames, _ = res.get_last_nodes_probtraj()
        node_probs = tuple(
            sorted((str(n), float(p)) for n, p in zip(nnames, nprobs[0], strict=True))
        )

        return StochasticResult(
            state_probabilities=state_probs,
            node_probabilities=node_probs,
            max_time=float(max_time),
            sample_count=int(sample_count),
            seed=int(seed),
            backend_name=self.name,
            rate_multipliers=tuple(sorted(rate_mult_tuples)),
        )

    def simulate_stochastic(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        initial_state: Mapping[str, int] | None = None,
        output_nodes: Sequence[str] = (),
        rate_multipliers: Mapping[str, tuple[float, float]] | None = None,
        max_time: float = 30.0,
        sample_count: int = 2000,
        seed: int = 42,
    ) -> StochasticResult:
        if self.resolved_stochastic_engine == "maboss":
            return self._simulate_stochastic_maboss(
                model,
                inputs=inputs,
                perturbations=perturbations,
                initial_state=initial_state,
                output_nodes=output_nodes,
                rate_multipliers=rate_multipliers,
                max_time=max_time,
                sample_count=sample_count,
                seed=seed,
            )
        return self._simulate_stochastic_cmaboss(
            model,
            inputs=inputs,
            perturbations=perturbations,
            initial_state=initial_state,
            output_nodes=output_nodes,
            rate_multipliers=rate_multipliers,
            max_time=max_time,
            sample_count=sample_count,
            seed=seed,
        )


def default_logical_backend(
    *,
    engine: str = "auto",
    stochastic_engine: str = "auto",
    threads: int = 4,
) -> ColomotoLogicalBackend | PythonLogicalBackend:
    """Return ColomotoLogicalBackend when CoLoMoTo engines are installed, else Python fallback."""
    if ColomotoLogicalBackend.is_available():
        return ColomotoLogicalBackend(
            engine=engine,
            stochastic_engine=stochastic_engine,
            threads=threads,
        )
    return PythonLogicalBackend()
