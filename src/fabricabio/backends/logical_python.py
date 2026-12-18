"""Pure-Python logical network backend (zero external dependencies).

Provides:
- Exact fixed-point enumeration via constraint propagation + backtracking
  (exact for Boolean & Booleanized multivalued networks; handles 37-node
  networks like the APL model in milliseconds).
- Synchronous and asynchronous trajectory sampling for update-scheme checks.
- Gillespie continuous-time Markov chain (CTMC) asynchronous stochastic
  simulator (same mathematical semantics as MaBoSS), clearly labelled
  "python-ctmc".
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..engine.control import checkpoint
from .logical_base import (
    AttractorResult,
    LogicalModelData,
    LogicalPerturbation,
    StochasticResult,
    compile_perturbed_rules,
)

_TOKEN_RE = re.compile(r"\s*(?:([()!&|])|([A-Za-z_][A-Za-z0-9_]*)|([01]))")


def _parse_bool_ast(expr: str) -> Any:
    """Parse a Boolean expression (!, &, |, 0, 1, identifiers) into a tuple AST."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token at position {pos} in expression: {expr!r}")
        if m.group(1):
            tokens.append(("OP", m.group(1)))
        elif m.group(2):
            tokens.append(("VAR", m.group(2)))
        else:
            tokens.append(("CONST", m.group(3)))
        pos = m.end()

    idx = 0

    def parse_or() -> Any:
        nonlocal idx
        node = parse_and()
        items = [node]
        while idx < len(tokens) and tokens[idx] == ("OP", "|"):
            idx += 1
            items.append(parse_and())
        return items[0] if len(items) == 1 else ("or", tuple(items))

    def parse_and() -> Any:
        nonlocal idx
        node = parse_not()
        items = [node]
        while idx < len(tokens) and tokens[idx] == ("OP", "&"):
            idx += 1
            items.append(parse_not())
        return items[0] if len(items) == 1 else ("and", tuple(items))

    def parse_not() -> Any:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] == ("OP", "!"):
            idx += 1
            return ("not", parse_not())
        return parse_atom()

    def parse_atom() -> Any:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"Unexpected end of expression: {expr!r}")
        kind, val = tokens[idx]
        if kind == "OP" and val == "(":
            idx += 1
            node = parse_or()
            if idx >= len(tokens) or tokens[idx] != ("OP", ")"):
                raise ValueError(f"Missing closing ')' in expression: {expr!r}")
            idx += 1
            return node
        if kind == "VAR":
            idx += 1
            return ("var", val)
        if kind == "CONST":
            idx += 1
            return ("const", int(val))
        raise ValueError(f"Unexpected token {tokens[idx]!r} in expression: {expr!r}")

    tree = parse_or()
    if idx != len(tokens):
        raise ValueError(f"Trailing tokens in expression: {expr!r}")
    return tree


def _eval_kleene(node: Any, env: Mapping[str, int | None]) -> int | None:
    """3-valued Kleene logic evaluation: 0, 1, or None (unknown)."""
    kind = node[0]
    if kind == "const":
        return node[1]
    if kind == "var":
        return env.get(node[1])
    if kind == "not":
        v = _eval_kleene(node[1], env)
        return None if v is None else (1 - v)
    if kind == "and":
        has_unknown = False
        for child in node[1]:
            v = _eval_kleene(child, env)
            if v == 0:
                return 0
            if v is None:
                has_unknown = True
        return None if has_unknown else 1
    if kind == "or":
        has_unknown = False
        for child in node[1]:
            v = _eval_kleene(child, env)
            if v == 1:
                return 1
            if v is None:
                has_unknown = True
        return None if has_unknown else 0
    raise ValueError(f"Unknown AST node: {node!r}")


def _ast_vars(node: Any, out: set[str]) -> None:
    kind = node[0]
    if kind == "var":
        out.add(node[1])
    elif kind == "not":
        _ast_vars(node[1], out)
    elif kind in ("and", "or"):
        for c in node[1]:
            _ast_vars(c, out)


def _compile_fast_evaluator(
    expr: str, node_to_idx: Mapping[str, int]
) -> Callable[[list[int]], int]:
    """Compile a Boolean rule string into a fast Python callable over a list[int] state."""
    py_expr = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\b",
        lambda m: f"s[{node_to_idx[m.group(1)]}]",
        expr,
    )
    py_expr = py_expr.replace("!", " not ").replace("&", " and ").replace("|", " or ")
    code = compile(ast.parse(f"1 if ({py_expr}) else 0", mode="eval"), "<bnet>", "eval")

    def fn(s: list[int]) -> int:
        return int(eval(code, {"__builtins__": {}}, {"s": s}))

    return fn


def _enumerate_fixed_points(
    model: LogicalModelData,
    rules: Mapping[str, str],
) -> list[dict[str, int]]:
    """Exact fixed-point enumeration via Kleene propagation + branching."""
    nodes = list(rules.keys())
    asts = {n: _parse_bool_ast(rules[n]) for n in nodes}
    dependents: dict[str, int] = {n: 0 for n in nodes}
    for _n, tree in asts.items():
        vs: set[str] = set()
        _ast_vars(tree, vs)
        for v in vs:
            if v in dependents:
                dependents[v] += 1

    mono_pairs: list[tuple[str, str]] = []
    for sp in model.species:
        if sp.max_level > 1:
            for k in range(2, sp.max_level + 1):
                mono_pairs.append((f"{sp.id}_b{k - 1}", f"{sp.id}_b{k}"))

    solutions: list[dict[str, int]] = []

    def propagate(env: dict[str, int | None]) -> bool:
        changed = True
        while changed:
            changed = False
            for lo, hi in mono_pairs:
                v_lo, v_hi = env.get(lo), env.get(hi)
                if v_lo == 0 and v_hi == 1:
                    return False
                if v_lo == 0 and v_hi is None:
                    env[hi] = 0
                    changed = True
                elif v_hi == 1 and v_lo is None:
                    env[lo] = 1
                    changed = True
            for n in nodes:
                rhs = _eval_kleene(asts[n], env)
                cur = env[n]
                if rhs is not None:
                    if cur is None:
                        env[n] = rhs
                        changed = True
                    elif cur != rhs:
                        return False
        return True

    def search(env: dict[str, int | None]) -> None:
        checkpoint("logical-python")
        if not propagate(env):
            return
        unassigned = [n for n in nodes if env[n] is None]
        if not unassigned:
            solutions.append({k: int(v) for k, v in env.items() if v is not None})
            return
        var = max(unassigned, key=lambda n: dependents[n])
        for val in (0, 1):
            nxt = dict(env)
            nxt[var] = val
            search(nxt)

    search({n: None for n in nodes})
    return solutions


class PythonLogicalBackend:
    """Pure-Python logical network backend (exact fixed points + Gillespie CTMC)."""

    name = "python-ctmc"
    supports_exact_attractors = True
    supports_stochastic = True

    def find_attractors(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        update_scheme: str = "asynchronous",
    ) -> AttractorResult:
        ctx = compile_perturbed_rules(model, inputs=inputs, perturbations=perturbations)
        raw_fps = _enumerate_fixed_points(model, ctx.rules)
        collapsed_fps = tuple(
            sorted(
                tuple(sorted((k, int(v)) for k, v in model.collapse_state(fp).items()))
                for fp in raw_fps
                if model.is_valid_boolean_state(fp)
            )
        )
        cyclic = False
        meta: list[tuple[str, Any]] = []
        if update_scheme == "synchronous":
            cyclic, n_cycles = self._probe_synchronous_cycles(model, ctx.rules)
            meta.append(("synchronous_cycles_sampled", n_cycles))
        return AttractorResult(
            fixed_points=collapsed_fps,
            minimal_trap_spaces=collapsed_fps,
            cyclic_attractors_detected=cyclic,
            update_scheme=update_scheme,
            backend_name=self.name,
            metadata=tuple(meta),
        )

    def _probe_synchronous_cycles(
        self,
        model: LogicalModelData,
        rules: Mapping[str, str],
        *,
        n_starts: int = 64,
        max_steps: int = 200,
        seed: int = 0,
    ) -> tuple[bool, int]:
        nodes = list(rules.keys())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        fns = [_compile_fast_evaluator(rules[n], node_to_idx) for n in nodes]
        rng = np.random.default_rng(seed)
        cycles: set[tuple[int, ...]] = set()
        for _ in range(n_starts):
            checkpoint("logical-python")
            s = [int(x) for x in rng.integers(0, 2, size=len(nodes))]
            for sp in model.species:
                if sp.max_level > 1:
                    lvl = int(rng.integers(0, sp.max_level + 1))
                    for k in range(1, sp.max_level + 1):
                        s[node_to_idx[f"{sp.id}_b{k}"]] = 1 if lvl >= k else 0
            for n, expr in rules.items():
                if expr == "0":
                    s[node_to_idx[n]] = 0
                elif expr == "1":
                    s[node_to_idx[n]] = 1
            seen: dict[tuple[int, ...], int] = {}
            for step in range(max_steps):
                t = tuple(s)
                if t in seen:
                    if step - seen[t] > 1:
                        cycles.add(t)
                    break
                seen[t] = step
                s = [fn(s) for fn in fns]
        return (len(cycles) > 0, len(cycles))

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
        ctx = compile_perturbed_rules(model, inputs=inputs, perturbations=perturbations)
        nodes = list(ctx.rules.keys())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        fns = [_compile_fast_evaluator(ctx.rules[n], node_to_idx) for n in nodes]

        init_vec = [0] * len(nodes)
        if initial_state:
            for sp_id, lvl in initial_state.items():
                if sp_id in node_to_idx:
                    init_vec[node_to_idx[sp_id]] = int(lvl)
                elif sp_id in model.species_map:
                    for bnode, bval in model.booleanize_level(sp_id, int(lvl)).items():
                        init_vec[node_to_idx[bnode]] = bval
        for n, expr in ctx.rules.items():
            if expr == "0":
                init_vec[node_to_idx[n]] = 0
            elif expr == "1":
                init_vec[node_to_idx[n]] = 1

        up_rates = [1.0] * len(nodes)
        dn_rates = [1.0] * len(nodes)
        rate_mult_tuples: list[tuple[str, float, float]] = []
        if rate_multipliers:
            for sp_id, (u_m, d_m) in sorted(rate_multipliers.items()):
                rate_mult_tuples.append((sp_id, float(u_m), float(d_m)))
                if sp_id in node_to_idx:
                    up_rates[node_to_idx[sp_id]] = float(u_m)
                    dn_rates[node_to_idx[sp_id]] = float(d_m)

        out_nodes = (
            list(output_nodes)
            if output_nodes
            else [s.id for s in model.species if not s.constant][:4]
        )
        out_indices = [node_to_idx[n] for n in out_nodes if n in node_to_idx]
        out_names = [n for n in out_nodes if n in node_to_idx]

        rng = np.random.default_rng(seed)
        state_counts: dict[str, int] = {}
        node_counts = [0] * len(nodes)

        for traj in range(sample_count):
            if traj % 100 == 0:
                checkpoint("logical-python")
            s = list(init_vec)
            t = 0.0
            while t < max_time:
                prop_idx: list[int] = []
                prop_rate: list[float] = []
                total_rate = 0.0
                for i, fn in enumerate(fns):
                    target = fn(s)
                    cur = s[i]
                    if target != cur:
                        r = up_rates[i] if target == 1 else dn_rates[i]
                        if r > 0.0:
                            prop_idx.append(i)
                            prop_rate.append(r)
                            total_rate += r
                if total_rate <= 0.0:
                    break
                u1 = float(rng.random())
                dt = -math.log(max(u1, 1e-15)) / total_rate
                if t + dt > max_time:
                    break
                t += dt
                r_draw = float(rng.random()) * total_rate
                acc = 0.0
                chosen = prop_idx[-1]
                for i, r in zip(prop_idx, prop_rate, strict=True):
                    acc += r
                    if r_draw <= acc:
                        chosen = i
                        break
                s[chosen] = 1 - s[chosen]

            for i, v in enumerate(s):
                node_counts[i] += v
            active = [name for name, idx in zip(out_names, out_indices, strict=True) if s[idx] == 1]
            key = " -- ".join(active) if active else "<nil>"
            state_counts[key] = state_counts.get(key, 0) + 1

        inv_n = 1.0 / max(sample_count, 1)
        state_probs = tuple(sorted((k, v * inv_n) for k, v in state_counts.items()))
        node_probs = tuple(sorted((nodes[i], node_counts[i] * inv_n) for i in range(len(nodes))))
        return StochasticResult(
            state_probabilities=state_probs,
            node_probabilities=node_probs,
            max_time=float(max_time),
            sample_count=int(sample_count),
            seed=int(seed),
            backend_name=self.name,
            rate_multipliers=tuple(rate_mult_tuples),
        )
