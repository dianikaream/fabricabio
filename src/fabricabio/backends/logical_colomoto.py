"""CoLoMoTo logical network backend wrapping mpbn (clingo ASP) and cmaboss (C++ MaBoSS).

Tooling honesty note:
- mpbn (clingo ASP solver) computes exact fixed points and minimal trap spaces
  under most-permissive / asynchronous semantics.
- cmaboss (C++ MaBoSS Python bindings) runs continuous-time Markov chain
  stochastic simulations with identical semantics to the MaBoSS CLI.
- Java-based CoLoMoTo tools (GINsim, bioLQM) and NuSMV (PyBoolNet commitment
  diagrams) are NOT required by this backend and are reported honestly in
  toolchain_status().
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from typing import Any

from ..engine.control import checkpoint
from .logical_base import (
    AttractorResult,
    LogicalModelData,
    LogicalPerturbation,
    StochasticResult,
    compile_perturbed_rules,
)
from .logical_python import PythonLogicalBackend


def toolchain_status() -> dict[str, Any]:
    """Report which CoLoMoTo logical-modeling components are installed on this host."""
    status: dict[str, Any] = {}
    for mod in ("mpbn", "clingo", "cmaboss", "maboss", "biolqm", "ginsim", "pyboolnet"):
        try:
            __import__(mod)
            status[mod] = True
        except ImportError:
            status[mod] = False
    status["java"] = shutil.which("java") is not None
    return status


class ColomotoLogicalBackend:
    """Logical network backend using CoLoMoTo's mpbn (clingo) + cmaboss (C++ MaBoSS)."""

    name = "colomoto-mpbn-cmaboss"
    supports_exact_attractors = True
    supports_stochastic = True

    def __init__(self, *, threads: int = 4) -> None:
        self.threads = max(1, int(threads))

    @staticmethod
    def is_available() -> bool:
        st = toolchain_status()
        return bool(st["mpbn"] and st["cmaboss"])

    def find_attractors(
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

        meta: list[tuple[str, Any]] = []
        if update_scheme == "synchronous":
            py_be = PythonLogicalBackend()
            sync_cyclic, n_cycles = py_be._probe_synchronous_cycles(
                model, ctx.rules
            )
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
        checkpoint("logical-colomoto")
        import cmaboss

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
                f"thread_count = {self.threads};",
            ]
        )

        checkpoint("logical-colomoto")
        sim = cmaboss.MaBoSSSim(
            network_str="\n".join(bnd_lines),
            config_str="\n".join(cfg_lines),
        )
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


def default_logical_backend(*, threads: int = 4) -> ColomotoLogicalBackend | PythonLogicalBackend:
    """Return ColomotoLogicalBackend when mpbn + cmaboss are installed, else Python fallback."""
    if ColomotoLogicalBackend.is_available():
        return ColomotoLogicalBackend(threads=threads)
    return PythonLogicalBackend()
