"""Backend protocol, pickle-free data models, and SBML-qual parser for logical networks.

Supports Boolean and multivalued logical regulatory networks imported from
SBML-qual (Level 3 Version 1). Multivalued variables with maxLevel k > 1 are
Booleanized into monotonic indicator bits <id>_b1, ..., <id>_bk (matching
bioLQM / PyBoolNet / MaBoSS conventions), with invalid non-monotonic bit
combinations filtered out during attractor enumeration.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

SBML_QUAL_NS = "http://www.sbml.org/sbml/level3/version1/qual/version1"
MATHML_NS = "http://www.w3.org/1998/Math/MathML"
_QUAL = f"{{{SBML_QUAL_NS}}}"
_MATH = f"{{{MATHML_NS}}}"


@dataclass(frozen=True)
class LogicalSpecies:
    """A qualitative species (node) in a logical regulatory network."""

    id: str
    max_level: int = 1
    constant: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("LogicalSpecies.id must be non-empty")
        if self.max_level < 1:
            raise ValueError(f"max_level must be >= 1, got {self.max_level}")


@dataclass(frozen=True)
class LogicalPerturbation:
    """In-silico perturbation of a logical network node or edge.

    Modes:
    - "KO": loss-of-function (fixes node to 0)
    - "OE": gain-of-function / overexpression (fixes node to max_level)
    - "clamp": fixes node to explicit integer value in [0, max_level]
    - "edgetic": blocks or fixes the influence of node on target
      (e.g. EZH2:PRC2%0 -> node="EZH2", mode="edgetic", target="PRC2", value=0)
    """

    node: str
    mode: str  # "KO" | "OE" | "clamp" | "edgetic"
    value: int | None = None
    target: str | None = None

    def __post_init__(self) -> None:
        valid = ("KO", "OE", "clamp", "edgetic")
        if self.mode not in valid:
            raise ValueError(f"perturbation mode must be one of {valid}, got {self.mode!r}")
        if self.mode == "clamp" and self.value is None:
            raise ValueError("clamp perturbation requires an integer value")
        if self.mode == "edgetic":
            if not self.target:
                raise ValueError("edgetic perturbation requires a target node")
            if self.value is None:
                raise ValueError("edgetic perturbation requires an integer value (e.g. 0)")

    def label(self) -> str:
        if self.mode == "KO":
            return f"{self.node} KO"
        if self.mode == "OE":
            return f"{self.node} OE"
        if self.mode == "clamp":
            return f"{self.node}={self.value}"
        return f"{self.node}:{self.target}%{self.value}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "mode": self.mode,
            "value": self.value,
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LogicalPerturbation:
        return cls(
            node=str(d["node"]),
            mode=str(d["mode"]),
            value=None if d.get("value") is None else int(d["value"]),
            target=None if d.get("target") is None else str(d["target"]),
        )


@dataclass(frozen=True)
class LogicalModelData:
    """Pickle-free logical regulatory network specification."""

    model_id: str
    species: tuple[LogicalSpecies, ...]
    # Booleanized transition rules: bnet_node -> Boolean expression using !, &, |, 0, 1
    boolean_rules: tuple[tuple[str, str], ...]
    source_path: str = ""
    source_sha256: str = ""
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def species_map(self) -> dict[str, LogicalSpecies]:
        return {s.id: s for s in self.species}

    @property
    def rules_dict(self) -> dict[str, str]:
        return dict(self.boolean_rules)

    @property
    def input_nodes(self) -> tuple[str, ...]:
        return tuple(s.id for s in self.species if s.constant)

    @property
    def multivalued_nodes(self) -> tuple[str, ...]:
        return tuple(s.id for s in self.species if s.max_level > 1)

    @property
    def boolean_nodes(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.boolean_rules)

    def booleanize_level(self, node_id: str, level: int) -> dict[str, int]:
        """Convert a species level (0..max_level) to Booleanized bit assignments."""
        sp = self.species_map.get(node_id)
        if sp is None:
            raise KeyError(f"Unknown species {node_id!r} in model {self.model_id!r}")
        if level < 0 or level > sp.max_level:
            raise ValueError(
                f"Level {level} out of range [0, {sp.max_level}] for species {node_id!r}"
            )
        if sp.max_level == 1:
            return {node_id: int(level)}
        return {f"{node_id}_b{k}": (1 if level >= k else 0) for k in range(1, sp.max_level + 1)}

    def is_valid_boolean_state(self, state: Mapping[str, int | str]) -> bool:
        """Check monotonicity for Booleanized multivalued nodes (e.g. RA_b2 <= RA_b1)."""
        for sp in self.species:
            if sp.max_level <= 1:
                continue
            for k in range(2, sp.max_level + 1):
                lo = state.get(f"{sp.id}_b{k - 1}")
                hi = state.get(f"{sp.id}_b{k}")
                if lo == 0 and hi == 1:
                    return False
        return True

    def collapse_state(self, bstate: Mapping[str, int | str]) -> dict[str, int | str]:
        """Collapse Booleanized bits back into original species levels (or '*' if free)."""
        out: dict[str, int | str] = {}
        for sp in self.species:
            if sp.max_level == 1:
                if sp.id in bstate:
                    out[sp.id] = bstate[sp.id]
            else:
                bits = [bstate.get(f"{sp.id}_b{k}") for k in range(1, sp.max_level + 1)]
                if any(b == "*" or b is None for b in bits):
                    out[sp.id] = "*"
                else:
                    out[sp.id] = sum(int(b) for b in bits)
        return out


@dataclass(frozen=True)
class AttractorResult:
    """Result of exact fixed-point / minimal trap-space / attractor analysis."""

    fixed_points: tuple[tuple[tuple[str, int], ...], ...]
    minimal_trap_spaces: tuple[tuple[tuple[str, int | str], ...], ...]
    cyclic_attractors_detected: bool
    update_scheme: str
    backend_name: str
    metadata: tuple[tuple[str, Any], ...] = ()

    @property
    def n_fixed_points(self) -> int:
        return len(self.fixed_points)

    @property
    def n_minimal_trap_spaces(self) -> int:
        return len(self.minimal_trap_spaces)

    def fixed_point_dicts(self) -> list[dict[str, int]]:
        return [dict(fp) for fp in self.fixed_points]

    def trap_space_dicts(self) -> list[dict[str, int | str]]:
        return [dict(ts) for ts in self.minimal_trap_spaces]


@dataclass(frozen=True)
class StochasticResult:
    """Result of continuous-time Markov chain stochastic simulation."""

    state_probabilities: tuple[tuple[str, float], ...]
    node_probabilities: tuple[tuple[str, float], ...]
    max_time: float
    sample_count: int
    seed: int
    backend_name: str
    rate_multipliers: tuple[tuple[str, float, float], ...] = ()  # (node, up_mult, down_mult)

    def state_prob_dict(self) -> dict[str, float]:
        return dict(self.state_probabilities)

    def node_prob_dict(self) -> dict[str, float]:
        return dict(self.node_probabilities)


@dataclass(frozen=True)
class LogicalEvaluationContext:
    """Compiled Boolean rules + fixed inputs ready for a logical backend."""

    model: LogicalModelData
    rules: dict[str, str]
    fixed_inputs: dict[str, int] = field(default_factory=dict)


class LogicalNetworkBackend(Protocol):
    """Protocol implemented by CoLoMoTo (mpbn/cmaboss) and pure-Python logical backends."""

    name: str
    supports_exact_attractors: bool
    supports_stochastic: bool

    def find_attractors(
        self,
        model: LogicalModelData,
        *,
        inputs: Mapping[str, int] | None = None,
        perturbations: Sequence[LogicalPerturbation] = (),
        update_scheme: str = "asynchronous",
    ) -> AttractorResult: ...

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
    ) -> StochasticResult: ...


# ---------------------------------------------------------------------------
# SBML-qual Level 3 Version 1 parser & rule compiler
# ---------------------------------------------------------------------------


def _parse_mathml(el: ET.Element) -> Any:
    tag = el.tag.replace(_MATH, "")
    if tag == "math":
        children = list(el)
        if not children:
            return ("const", 0)
        return _parse_mathml(children[0])
    if tag == "ci":
        return ("var", (el.text or "").strip())
    if tag == "cn":
        return ("const", int(float((el.text or "0").strip())))
    if tag == "true":
        return ("const", 1)
    if tag == "false":
        return ("const", 0)
    if tag == "apply":
        children = list(el)
        op = children[0].tag.replace(_MATH, "")
        args = [_parse_mathml(c) for c in children[1:]]
        return (op, args)
    raise ValueError(f"Unsupported MathML element: {tag!r}")


def _comparison_to_bnet(op: str, var: str, val: int, max_level: int) -> str:
    """Translate var <op> val over integer domain [0, max_level] to Boolean expr."""
    if max_level == 1:
        if op == "eq":
            return var if val == 1 else (f"!{var}" if val == 0 else "0")
        if op == "neq":
            return f"!{var}" if val == 1 else (var if val == 0 else "1")
        if op == "geq":
            return "1" if val <= 0 else (var if val == 1 else "0")
        if op == "gt":
            return var if val == 0 else ("1" if val < 0 else "0")
        if op == "leq":
            return "0" if val < 0 else (f"!{var}" if val == 0 else "1")
        if op == "lt":
            return f"!{var}" if val == 1 else ("0" if val <= 0 else "1")
        raise ValueError(f"Unsupported comparison operator: {op!r}")

    def geq(k: int) -> str:
        if k <= 0:
            return "1"
        if k > max_level:
            return "0"
        return f"{var}_b{k}"

    def lt(k: int) -> str:
        if k <= 0:
            return "0"
        if k > max_level:
            return "1"
        return f"!{var}_b{k}"

    if op == "geq":
        return geq(val)
    if op == "gt":
        return geq(val + 1)
    if op == "lt":
        return lt(val)
    if op == "leq":
        return lt(val + 1)
    if op == "eq":
        if val < 0 or val > max_level:
            return "0"
        if val == 0:
            return lt(1)
        if val == max_level:
            return geq(max_level)
        return f"({geq(val)} & {lt(val + 1)})"
    if op == "neq":
        eq_expr = _comparison_to_bnet("eq", var, val, max_level)
        return "1" if eq_expr == "0" else ("0" if eq_expr == "1" else f"(!{eq_expr})")
    raise ValueError(f"Unsupported comparison operator: {op!r}")


def _ast_to_bnet(node: Any, max_levels: Mapping[str, int]) -> str:
    kind = node[0]
    if kind == "var":
        return str(node[1])
    if kind == "const":
        return "1" if int(node[1]) != 0 else "0"
    op, args = node
    if op == "and":
        return "(" + " & ".join(_ast_to_bnet(a, max_levels) for a in args) + ")"
    if op == "or":
        return "(" + " | ".join(_ast_to_bnet(a, max_levels) for a in args) + ")"
    if op == "not":
        return "(!" + _ast_to_bnet(args[0], max_levels) + ")"
    if op in ("eq", "neq", "geq", "gt", "leq", "lt"):
        if len(args) != 2:
            raise ValueError(f"Expected 2 args for {op}, got {len(args)}")
        lhs, rhs = args
        if lhs[0] == "var" and rhs[0] == "const":
            return _comparison_to_bnet(op, lhs[1], int(rhs[1]), max_levels[lhs[1]])
        if lhs[0] == "const" and rhs[0] == "var":
            flip = {"eq": "eq", "neq": "neq", "geq": "leq", "gt": "lt", "leq": "geq", "lt": "gt"}
            return _comparison_to_bnet(flip[op], rhs[1], int(lhs[1]), max_levels[rhs[1]])
        raise ValueError(f"Unsupported comparison operands: {lhs}, {rhs}")
    raise ValueError(f"Unsupported MathML operator: {op!r}")


def parse_sbml_qual(source: str | Path) -> LogicalModelData:
    """Parse an SBML-qual Level 3 Version 1 file or XML string into LogicalModelData."""
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.lstrip().startswith("<")
    ):
        path = Path(source)
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        root = ET.fromstring(raw_bytes)
        source_path = str(path)
    else:
        raw_bytes = source.encode("utf-8")
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        root = ET.fromstring(raw_bytes)
        source_path = "<xml>"

    model_el = root.find(".//{http://www.sbml.org/sbml/level3/version1/core}model")
    model_id = (
        model_el.attrib.get("id", "logical_model") if model_el is not None else "logical_model"
    )

    species_list: list[LogicalSpecies] = []
    for s in root.findall(f".//{_QUAL}qualitativeSpecies"):
        sid = s.attrib[f"{_QUAL}id"]
        max_lvl = int(s.attrib.get(f"{_QUAL}maxLevel", "1"))
        const = s.attrib.get(f"{_QUAL}constant", "false").lower() == "true"
        name = s.attrib.get(f"{_QUAL}name", sid)
        species_list.append(LogicalSpecies(id=sid, max_level=max_lvl, constant=const, name=name))

    max_levels = {s.id: s.max_level for s in species_list}
    boolean_rules: dict[str, str] = {}

    for sp in species_list:
        if sp.constant:
            if sp.max_level == 1:
                boolean_rules[sp.id] = sp.id
            else:
                for k in range(1, sp.max_level + 1):
                    bk = f"{sp.id}_b{k}"
                    boolean_rules[bk] = bk

    for t in root.findall(f".//{_QUAL}transition"):
        out_el = t.find(f".//{_QUAL}output")
        if out_el is None:
            continue
        oid = out_el.attrib[f"{_QUAL}qualitativeSpecies"]
        max_lvl = max_levels[oid]
        dt_el = t.find(f".//{_QUAL}defaultTerm")
        default_level = int(dt_el.attrib[f"{_QUAL}resultLevel"]) if dt_el is not None else 0

        terms_by_level: dict[int, list[str]] = {}
        for ft in t.findall(f".//{_QUAL}functionTerm"):
            rl = int(ft.attrib[f"{_QUAL}resultLevel"])
            math_el = ft.find(f"{_MATH}math")
            if math_el is not None:
                terms_by_level.setdefault(rl, []).append(
                    _ast_to_bnet(_parse_mathml(math_el), max_levels)
                )

        if max_lvl == 1:
            if default_level == 1:
                neg = terms_by_level.get(0, [])
                boolean_rules[oid] = f"!({' | '.join(neg)})" if neg else "1"
            else:
                pos = terms_by_level.get(1, [])
                boolean_rules[oid] = " | ".join(pos) if pos else "0"
        else:
            for k in range(1, max_lvl + 1):
                bk = f"{oid}_b{k}"
                if default_level >= k:
                    below = [
                        expr for lvl, exprs in terms_by_level.items() if lvl < k for expr in exprs
                    ]
                    boolean_rules[bk] = f"!({' | '.join(below)})" if below else "1"
                else:
                    at_or_above = [
                        expr for lvl, exprs in terms_by_level.items() if lvl >= k for expr in exprs
                    ]
                    boolean_rules[bk] = " | ".join(at_or_above) if at_or_above else "0"

    for sp in species_list:
        if not sp.constant:
            if sp.max_level == 1 and sp.id not in boolean_rules:
                boolean_rules[sp.id] = "0"
            elif sp.max_level > 1:
                for k in range(1, sp.max_level + 1):
                    boolean_rules.setdefault(f"{sp.id}_b{k}", "0")

    return LogicalModelData(
        model_id=model_id,
        species=tuple(species_list),
        boolean_rules=tuple(boolean_rules.items()),
        source_path=source_path,
        source_sha256=sha256,
    )


def compile_perturbed_rules(
    model: LogicalModelData,
    *,
    inputs: Mapping[str, int] | None = None,
    perturbations: Sequence[LogicalPerturbation] = (),
) -> LogicalEvaluationContext:
    """Apply fixed input assignments and node/edgetic perturbations to Booleanized rules."""
    rules = dict(model.rules_dict)
    fixed_inputs: dict[str, int] = {}

    if inputs:
        for node_id, lvl in inputs.items():
            bits = model.booleanize_level(node_id, int(lvl))
            for bnode, bval in bits.items():
                rules[bnode] = str(bval)
                fixed_inputs[bnode] = bval

    for pert in perturbations:
        sp = model.species_map.get(pert.node)
        if sp is None:
            raise KeyError(f"Perturbation node {pert.node!r} not in model {model.model_id!r}")
        if pert.mode == "KO":
            for bnode, bval in model.booleanize_level(pert.node, 0).items():
                rules[bnode] = str(bval)
        elif pert.mode == "OE":
            for bnode, bval in model.booleanize_level(pert.node, sp.max_level).items():
                rules[bnode] = str(bval)
        elif pert.mode == "clamp":
            assert pert.value is not None
            for bnode, bval in model.booleanize_level(pert.node, pert.value).items():
                rules[bnode] = str(bval)
        elif pert.mode == "edgetic":
            assert pert.target is not None and pert.value is not None
            tsp = model.species_map.get(pert.target)
            if tsp is None:
                raise KeyError(
                    f"Edgetic target {pert.target!r} not in model {model.model_id!r}"
                )
            src_bits = model.booleanize_level(pert.node, pert.value)
            target_bnodes = (
                [tsp.id]
                if tsp.max_level == 1
                else [f"{tsp.id}_b{k}" for k in range(1, tsp.max_level + 1)]
            )
            for tb in target_bnodes:
                expr = rules[tb]
                for sb, sval in src_bits.items():
                    expr = re.sub(rf"\b{re.escape(sb)}\b", str(sval), expr)
                rules[tb] = expr

    return LogicalEvaluationContext(model=model, rules=rules, fixed_inputs=fixed_inputs)


def load_logical_model(path: str | Path) -> LogicalModelData:
    """Load a logical regulatory network from SBML-qual (.sbml/.xml) or GINsim (.zginml/.ginml)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".zginml", ".ginml"):
        from .logical_colomoto import load_zginml

        return load_zginml(p)
    return parse_sbml_qual(p)
