"""Direct standards interoperability for logical regulatory networks.

Supports pure-Python, zero-external-dependency import and export for:
- SBML-qual Level 3 Version 1 (.sbml / .xml) with MathML transitions
- MaBoSS (.bnd Boolean network definition + .cfg simulation configuration)
- GINsim (.zginml archive containing regulatoryGraph.ginml)

All imported models return a standard FabricaBio LogicalModelData instance that can
immediately run exact attractor search, stochastic simulation, synthetic-lethality
scans, omics personalization, and cross-scale ddG propagation.
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..backends.logical_base import (
    MATHML_NS,
    SBML_QUAL_NS,
    LogicalModelData,
    LogicalSpecies,
    parse_sbml_qual,
)

SBML_CORE_NS = "http://www.sbml.org/sbml/level3/version1/core"
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TOKEN_RE = re.compile(r"\s*(?:([()!&|])|([A-Za-z_][A-Za-z0-9_]*)|([01]))")


# ---------------------------------------------------------------------------
# Boolean expression AST <-> MathML / MaBoSS / GINsim helpers
# ---------------------------------------------------------------------------


def _tokenize_bnet(expr: str) -> list[str]:
    norm = (
        expr.replace("&&", "&")
        .replace("||", "|")
        .replace("~", "!")
        .replace(" AND ", " & ")
        .replace(" OR ", " | ")
        .replace(" NOT ", " !")
        .replace("TRUE", "1")
        .replace("True", "1")
        .replace("true", "1")
        .replace("FALSE", "0")
        .replace("False", "0")
        .replace("false", "0")
        .strip()
    )
    if not norm:
        return ["0"]
    tokens: list[str] = []
    pos = 0
    while pos < len(norm):
        if norm[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(norm, pos)
        if not m:
            raise ValueError(f"Unexpected token in Boolean expression at {pos}: {norm[pos:pos+16]!r}")
        tok = m.group(1) or m.group(2) or m.group(3)
        tokens.append(tok)
        pos = m.end()
    return tokens


class _BnetParser:
    """Recursive-descent parser for Boolean expressions (!, &, |, (), 0, 1, vars)."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of Boolean expression")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> Any:
        node = self._parse_or()
        if self.peek() is not None:
            raise ValueError(f"Trailing token {self.peek()!r} in Boolean expression")
        return node

    def _parse_or(self) -> Any:
        items = [self._parse_and()]
        while self.peek() == "|":
            self.consume("|")
            items.append(self._parse_and())
        return items[0] if len(items) == 1 else ("or", items)

    def _parse_and(self) -> Any:
        items = [self._parse_not()]
        while self.peek() == "&":
            self.consume("&")
            items.append(self._parse_not())
        return items[0] if len(items) == 1 else ("and", items)

    def _parse_not(self) -> Any:
        if self.peek() == "!":
            self.consume("!")
            return ("not", [self._parse_not()])
        return self._parse_atom()

    def _parse_atom(self) -> Any:
        tok = self.peek()
        if tok == "(":
            self.consume("(")
            inner = self._parse_or()
            self.consume(")")
            return inner
        if tok in ("0", "1"):
            self.consume()
            return ("const", int(tok))
        if tok is not None and _IDENT_RE.fullmatch(tok):
            self.consume()
            return ("var", tok)
        raise ValueError(f"Unexpected token {tok!r} in Boolean expression")


def _ast_to_mathml(node: Any, parent: ET.Element, bit_to_species: Mapping[str, tuple[str, int]]) -> None:
    kind = node[0]
    if kind == "const":
        ET.SubElement(parent, f"{{{MATHML_NS}}}{'true' if int(node[1]) else 'false'}")
        return
    if kind == "var":
        name = str(node[1])
        sp_id, threshold = bit_to_species.get(name, (name, 1))
        apply_el = ET.SubElement(parent, f"{{{MATHML_NS}}}apply")
        ET.SubElement(apply_el, f"{{{MATHML_NS}}}geq")
        ci = ET.SubElement(apply_el, f"{{{MATHML_NS}}}ci")
        ci.text = f" {sp_id} "
        cn = ET.SubElement(apply_el, f"{{{MATHML_NS}}}cn", {"type": "integer"})
        cn.text = f" {threshold} "
        return
    op, args = node
    apply_el = ET.SubElement(parent, f"{{{MATHML_NS}}}apply")
    ET.SubElement(apply_el, f"{{{MATHML_NS}}}{op}")
    for arg in args:
        _ast_to_mathml(arg, apply_el, bit_to_species)


def _extract_vars(expr: str) -> list[str]:
    seen: list[str] = []
    for m in _IDENT_RE.finditer(expr):
        v = m.group(0)
        if v not in ("AND", "OR", "NOT", "TRUE", "FALSE", "true", "false") and v not in seen:
            seen.append(v)
    return seen


# ---------------------------------------------------------------------------
# SBML-qual Export & Import
# ---------------------------------------------------------------------------


def export_sbml_qual(model: LogicalModelData) -> str:
    """Serialize a LogicalModelData into a valid SBML-qual Level 3 Version 1 XML string.

    Round-trips cleanly through FabricaBio's parse_sbml_qual.
    """
    ET.register_namespace("", SBML_CORE_NS)
    ET.register_namespace("qual", SBML_QUAL_NS)

    sbml = ET.Element(
        f"{{{SBML_CORE_NS}}}sbml",
        {"level": "3", "version": "1", f"{{{SBML_QUAL_NS}}}required": "true"},
    )
    m_el = ET.SubElement(sbml, f"{{{SBML_CORE_NS}}}model", {"id": model.model_id or "fabricabio_model"})
    comp_list = ET.SubElement(m_el, f"{{{SBML_CORE_NS}}}listOfCompartments")
    ET.SubElement(comp_list, f"{{{SBML_CORE_NS}}}compartment", {"id": "comp1", "constant": "true"})

    q_list = ET.SubElement(m_el, f"{{{SBML_QUAL_NS}}}listOfQualitativeSpecies")
    bit_to_species: dict[str, tuple[str, int]] = {}
    for sp in model.species:
        attrs = {
            f"{{{SBML_QUAL_NS}}}id": sp.id,
            f"{{{SBML_QUAL_NS}}}compartment": "comp1",
            f"{{{SBML_QUAL_NS}}}constant": "true" if sp.constant else "false",
            f"{{{SBML_QUAL_NS}}}maxLevel": str(sp.max_level),
        }
        if sp.name:
            attrs[f"{{{SBML_QUAL_NS}}}name"] = sp.name
        ET.SubElement(q_list, f"{{{SBML_QUAL_NS}}}qualitativeSpecies", attrs)
        if sp.max_level == 1:
            bit_to_species[sp.id] = (sp.id, 1)
        else:
            for k in range(1, sp.max_level + 1):
                bit_to_species[f"{sp.id}_b{k}"] = (sp.id, k)

    rules = model.rules_dict
    tr_list = ET.SubElement(m_el, f"{{{SBML_QUAL_NS}}}listOfTransitions")
    for sp in model.species:
        if sp.constant:
            continue
        level_exprs: list[tuple[int, str]] = []
        if sp.max_level == 1:
            expr = rules.get(sp.id, "0")
            level_exprs.append((1, expr))
        else:
            for k in range(1, sp.max_level + 1):
                expr = rules.get(f"{sp.id}_b{k}", "0")
                level_exprs.append((k, expr))

        input_species: list[str] = []
        for _, expr in level_exprs:
            for v in _extract_vars(expr):
                ref_sp = bit_to_species.get(v, (v, 1))[0]
                if ref_sp not in input_species and ref_sp in model.species_map:
                    input_species.append(ref_sp)

        tr = ET.SubElement(tr_list, f"{{{SBML_QUAL_NS}}}transition", {f"{{{SBML_QUAL_NS}}}id": f"tr_{sp.id}"})
        if input_species:
            in_list = ET.SubElement(tr, f"{{{SBML_QUAL_NS}}}listOfInputs")
            for idx, inp in enumerate(input_species):
                ET.SubElement(
                    in_list,
                    f"{{{SBML_QUAL_NS}}}input",
                    {
                        f"{{{SBML_QUAL_NS}}}id": f"tr_{sp.id}_in_{idx}",
                        f"{{{SBML_QUAL_NS}}}qualitativeSpecies": inp,
                        f"{{{SBML_QUAL_NS}}}transitionEffect": "none",
                        f"{{{SBML_QUAL_NS}}}sign": "unknown",
                    },
                )
        out_list = ET.SubElement(tr, f"{{{SBML_QUAL_NS}}}listOfOutputs")
        ET.SubElement(
            out_list,
            f"{{{SBML_QUAL_NS}}}output",
            {
                f"{{{SBML_QUAL_NS}}}id": f"tr_{sp.id}_out",
                f"{{{SBML_QUAL_NS}}}qualitativeSpecies": sp.id,
                f"{{{SBML_QUAL_NS}}}transitionEffect": "assignmentLevel",
            },
        )
        ft_list = ET.SubElement(tr, f"{{{SBML_QUAL_NS}}}listOfFunctionTerms")
        ET.SubElement(ft_list, f"{{{SBML_QUAL_NS}}}defaultTerm", {f"{{{SBML_QUAL_NS}}}resultLevel": "0"})
        for lvl, expr in level_exprs:
            ft = ET.SubElement(ft_list, f"{{{SBML_QUAL_NS}}}functionTerm", {f"{{{SBML_QUAL_NS}}}resultLevel": str(lvl)})
            math_el = ET.SubElement(ft, f"{{{MATHML_NS}}}math")
            ast = _BnetParser(_tokenize_bnet(expr)).parse()
            _ast_to_mathml(ast, math_el, bit_to_species)

    ET.indent(sbml, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(sbml, encoding="unicode")


def import_sbml_qual_text(xml_text: str, *, model_id: str | None = None) -> LogicalModelData:
    """Parse an SBML-qual XML string directly into a LogicalModelData."""
    if not xml_text or not xml_text.strip():
        raise ValueError("SBML-qual XML text is empty")
    with tempfile.NamedTemporaryFile("w", suffix=".sbml", encoding="utf-8", delete=True) as fh:
        fh.write(xml_text)
        fh.flush()
        parsed = parse_sbml_qual(Path(fh.name))
    digest = hashlib.sha256(xml_text.encode("utf-8")).hexdigest()
    return LogicalModelData(
        model_id=model_id or parsed.model_id,
        species=parsed.species,
        boolean_rules=parsed.boolean_rules,
        source_path="<imported-sbml>",
        source_sha256=digest,
        metadata=(*parsed.metadata, ("import_format", "sbml-qual")),
    )


# ---------------------------------------------------------------------------
# MaBoSS (.bnd + .cfg) Export & Import
# ---------------------------------------------------------------------------


def export_maboss(
    model: LogicalModelData,
    *,
    inputs: Mapping[str, int] | None = None,
    initial_state: Mapping[str, int] | None = None,
    rate_multipliers: Mapping[str, tuple[float, float]] | None = None,
    output_nodes: tuple[str, ...] | None = None,
    max_time: float = 30.0,
    sample_count: int = 2000,
) -> dict[str, str]:
    """Export a LogicalModelData to MaBoSS .bnd and .cfg file strings."""
    bnd_lines: list[str] = [f"// Exported from FabricaBio logical model: {model.model_id}", ""]
    cfg_lines: list[str] = [
        f"// MaBoSS configuration for {model.model_id}",
        "time_tick = 0.5;",
        f"max_time = {float(max_time):.2f};",
        f"sample_count = {int(sample_count)};",
        "discrete_time = 0;",
        "use_physrandgen = 0;",
        "seed_pseudorandom = 42;",
        "display_traj = 0;",
        "statdist_traj_count = 0;",
        "statdist_cluster_threshold = 1;",
        "thread_count = 1;",
        "statdist_similarity_cache_max_size = 20000;",
        "",
    ]

    fixed_bits: dict[str, int] = {}
    if inputs:
        for k, v in inputs.items():
            if k in model.species_map:
                fixed_bits.update(model.booleanize_level(k, int(v)))
    init_bits: dict[str, int] = {}
    if initial_state:
        for k, v in initial_state.items():
            if k in model.species_map:
                init_bits.update(model.booleanize_level(k, int(v)))

    out_set = set(output_nodes) if output_nodes else set()
    rm = rate_multipliers or {}

    for bnode, expr in model.boolean_rules:
        sp_id = bnode.split("_b")[0] if "_b" in bnode and bnode.split("_b")[0] in model.species_map else bnode
        u_mult, d_mult = rm.get(bnode, rm.get(sp_id, (1.0, 1.0)))
        if bnode in fixed_bits:
            logic_str = str(fixed_bits[bnode])
        else:
            logic_str = expr.strip() or "0"
        bnd_lines.extend([
            f"Node {bnode} {{",
            f"  logic = ({logic_str});",
            f"  rate_up = @logic ? $u_{bnode} : 0;",
            f"  rate_down = @logic ? 0 : $d_{bnode};",
            "}",
            "",
        ])
        cfg_lines.append(f"$u_{bnode} = {float(u_mult):.6g};")
        cfg_lines.append(f"$d_{bnode} = {float(d_mult):.6g};")
        if bnode in fixed_bits:
            v = fixed_bits[bnode]
            cfg_lines.append(f"{bnode}.istate = {v} [1], {1 - v} [0];")
        elif bnode in init_bits:
            v = init_bits[bnode]
            cfg_lines.append(f"{bnode}.istate = {v} [1], {1 - v} [0];")
        else:
            cfg_lines.append(f"{bnode}.istate = 0.5 [0], 0.5 [1];")
        if out_set:
            is_internal = 0 if (bnode in out_set or sp_id in out_set) else 1
            cfg_lines.append(f"{bnode}.is_internal = {is_internal};")
        cfg_lines.append("")

    return {"bnd": "\n".join(bnd_lines), "cfg": "\n".join(cfg_lines)}


_MABOSS_NODE_RE = re.compile(
    r"Node\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}",
    re.MULTILINE | re.DOTALL,
)
_MABOSS_LOGIC_RE = re.compile(r"logic\s*=\s*([^;]+);")
_MABOSS_RATE_UP_RE = re.compile(r"rate_up\s*=\s*([^;]+);")
_MABOSS_CFG_VAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);")
_MABOSS_ISTATE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.istate\s*=\s*([^;]+);")
_MABOSS_INTERNAL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.is_internal\s*=\s*([01])\s*;")
_MABOSS_SCALAR_RE = re.compile(r"\b(max_time|sample_count|time_tick)\s*=\s*([^;]+);")


def _clean_maboss_expr(raw: str) -> str:
    expr = raw.strip()
    _BnetParser(_tokenize_bnet(expr)).parse()
    return expr


def import_maboss_text(
    bnd_text: str,
    cfg_text: str | None = None,
    *,
    model_id: str = "imported_maboss",
) -> tuple[LogicalModelData, dict[str, Any]]:
    """Parse MaBoSS .bnd (and optional .cfg) text into LogicalModelData + config dict."""
    if not bnd_text or not bnd_text.strip():
        raise ValueError("MaBoSS .bnd text is empty")
    cleaned_bnd = re.sub(r"//[^\n]*", "", bnd_text)
    cleaned_bnd = re.sub(r"/\*.*?\*/", "", cleaned_bnd, flags=re.DOTALL)

    species: list[LogicalSpecies] = []
    rules: list[tuple[str, str]] = []
    for m in _MABOSS_NODE_RE.finditer(cleaned_bnd):
        node_id = m.group(1)
        body = m.group(2)
        lm = _MABOSS_LOGIC_RE.search(body)
        if lm:
            logic_expr = _clean_maboss_expr(lm.group(1))
        else:
            rm = _MABOSS_RATE_UP_RE.search(body)
            logic_expr = node_id if (rm and "0" in rm.group(1)) else "0"
        is_const = logic_expr in (node_id, f"({node_id})")
        species.append(LogicalSpecies(id=node_id, max_level=1, constant=is_const, name=node_id))
        rules.append((node_id, logic_expr))

    if not species:
        raise ValueError("No MaBoSS 'Node <id> { ... }' blocks found in .bnd text")

    cfg_info: dict[str, Any] = {
        "rate_multipliers": {},
        "initial_state": {},
        "output_nodes": [],
        "max_time": 30.0,
        "sample_count": 2000,
    }
    if cfg_text:
        cleaned_cfg = re.sub(r"//[^\n]*", "", cfg_text)
        vars_map: dict[str, float] = {}
        for m in _MABOSS_CFG_VAR_RE.finditer(cleaned_cfg):
            try:
                vars_map[m.group(1)] = float(m.group(2).strip())
            except ValueError:
                pass
        for sp in species:
            u = vars_map.get(f"u_{sp.id}", 1.0)
            d = vars_map.get(f"d_{sp.id}", 1.0)
            if u != 1.0 or d != 1.0:
                cfg_info["rate_multipliers"][sp.id] = (u, d)
        for m in _MABOSS_ISTATE_RE.finditer(cleaned_cfg):
            nid, spec = m.group(1), m.group(2).strip()
            p1_match = re.search(r"([0-9.eE+-]+)\s*\[\s*1\s*\]", spec)
            if p1_match:
                cfg_info["initial_state"][nid] = 1 if float(p1_match.group(1)) >= 0.5 else 0
            elif spec in ("0", "1"):
                cfg_info["initial_state"][nid] = int(spec)
        outputs = [
            m.group(1) for m in _MABOSS_INTERNAL_RE.finditer(cleaned_cfg) if m.group(2) == "0"
        ]
        cfg_info["output_nodes"] = outputs
        for m in _MABOSS_SCALAR_RE.finditer(cleaned_cfg):
            key, val = m.group(1), m.group(2).strip()
            try:
                cfg_info[key] = int(float(val)) if key == "sample_count" else float(val)
            except ValueError:
                pass

    digest = hashlib.sha256((bnd_text + (cfg_text or "")).encode("utf-8")).hexdigest()
    model = LogicalModelData(
        model_id=model_id,
        species=tuple(species),
        boolean_rules=tuple(rules),
        source_path="<imported-maboss>",
        source_sha256=digest,
        metadata=(("import_format", "maboss"),),
    )
    return model, cfg_info


# ---------------------------------------------------------------------------
# GINsim (.zginml) Export
# ---------------------------------------------------------------------------


def export_ginsim_zginml(model: LogicalModelData) -> bytes:
    """Export a LogicalModelData to a GINsim .zginml ZIP archive (regulatoryGraph.ginml)."""
    gxl = ET.Element("gxl", {"xmlns:xlink": "http://www.w3.org/1999/xlink"})
    node_order = " ".join(sp.id for sp in model.species)
    graph = ET.SubElement(
        gxl,
        "graph",
        {"id": model.model_id or "fabricabio_model", "class": "regulatory", "nodeorder": node_order},
    )
    rules = model.rules_dict
    edges: list[tuple[str, str]] = []
    for sp in model.species:
        node_el = ET.SubElement(
            graph,
            "node",
            {"id": sp.id, "maxvalue": str(sp.max_level), **({"input": "true"} if sp.constant else {})},
        )
        if not sp.constant:
            expr = rules.get(sp.id, rules.get(f"{sp.id}_b1", "0"))
            val_el = ET.SubElement(node_el, "value", {"val": "1"})
            ET.SubElement(val_el, "exp", {"str": expr})
            for v in _extract_vars(expr):
                src = v.split("_b")[0] if "_b" in v and v.split("_b")[0] in model.species_map else v
                if src in model.species_map and (src, sp.id) not in edges:
                    edges.append((src, sp.id))

    for idx, (src, dst) in enumerate(edges):
        ET.SubElement(
            graph,
            "edge",
            {"id": f"e_{idx}_{src}_{dst}", "from": src, "to": dst, "minvalue": "1", "sign": "unknown"},
        )

    ET.indent(gxl, space="  ")
    xml_bytes = ('<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(gxl, encoding="unicode")).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("regulatoryGraph.ginml", xml_bytes)
        zf.writestr("metadata.txt", f"model_id={model.model_id}\nexported_by=FabricaBio\n")
    return buf.getvalue()


def export_model_bundle(
    model: LogicalModelData,
    fmt: str,
    *,
    inputs: Mapping[str, int] | None = None,
    initial_state: Mapping[str, int] | None = None,
    output_nodes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """High-level helper for API/UI export in 'sbml', 'maboss', or 'zginml' format."""
    key = str(fmt or "sbml").strip().lower()
    if key in ("sbml", "sbml-qual", "xml"):
        text = export_sbml_qual(model)
        return {
            "format": "sbml-qual",
            "filename": f"{model.model_id}.sbml",
            "content": text,
            "n_species": len(model.species),
            "n_rules": len(model.boolean_rules),
        }
    if key == "maboss":
        mb = export_maboss(
            model, inputs=inputs, initial_state=initial_state, output_nodes=output_nodes
        )
        return {
            "format": "maboss",
            "filename_bnd": f"{model.model_id}.bnd",
            "filename_cfg": f"{model.model_id}.cfg",
            "bnd": mb["bnd"],
            "cfg": mb["cfg"],
            "n_species": len(model.species),
            "n_rules": len(model.boolean_rules),
        }
    if key in ("zginml", "ginsim"):
        raw = export_ginsim_zginml(model)
        return {
            "format": "zginml",
            "filename": f"{model.model_id}.zginml",
            "base64": base64.b64encode(raw).decode("ascii"),
            "bytes": len(raw),
            "n_species": len(model.species),
            "n_rules": len(model.boolean_rules),
        }
    raise ValueError(f"Unsupported export format {fmt!r}; choose from 'sbml', 'maboss', 'zginml'")
