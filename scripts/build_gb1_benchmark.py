"""Build the GB1 stability benchmark from Nisthal et al. (2019).

Source: Nisthal A, Wang CY, Ary ML, Mayo SL. Protein stability engineering
insights revealed by domain-wide comprehensive mutagenesis. PNAS 116:16367 (2019).
Raw table as redistributed by MAVE-NN (jbkinney/mavenn, nisthal_raw.csv).

Sign convention written to the output (used everywhere in fabricabio):
    ddg_kcal = dG_fold(mutant) - dG_fold(wild type), so POSITIVE = DESTABILIZING.
Nisthal's "ddG(mAvg)_mean" is the opposite sign (negative = destabilizing), so it
is negated here. Values of exactly -4 in the source are a floor for variants too
unstable to measure; they are kept but marked censored=1 and excluded from
validation statistics.

Usage:
    curl -sSL -o /tmp/nisthal_raw.csv https://raw.githubusercontent.com/jbkinney/mavenn/master/mavenn/examples/datasets/raw/nisthal_raw.csv
    python scripts/build_gb1_benchmark.py /tmp/nisthal_raw.csv
"""

import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
OUT = Path("data/benchmark/gb1_nisthal2019_ddg.csv")
NAME = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def main(raw_path: str) -> None:
    raw = Path(raw_path).read_bytes()
    by_variant: dict[str, dict[str, str]] = defaultdict(dict)
    for row in csv.DictReader(raw.decode().splitlines()):
        by_variant[row["Description"].strip()][row["Assay/Protocol"]] = row["Data"]

    rows = []
    for name, data in by_variant.items():
        match = NAME.match(name)
        value = data.get("ddG(mAvg)_mean", "NA")
        if match is None or value == "NA":
            continue  # double mutants, WT controls, synonymous entries
        wild, position, new = match.group(1), int(match.group(2)), match.group(3)
        if wild == new or GB1[position - 1] != wild:
            continue
        raw_ddg = float(value)
        sd = data.get("SD of ddG(mAvg)_mean", "NA")
        rosetta = data.get("Rosetta SomeMin_ddG", "NA")
        rows.append({
            "mutation": f"{wild}{position}{new}",
            "position": position,
            "ddg_kcal": round(-raw_ddg, 4),
            "sd_kcal": "" if sd == "NA" else sd,
            "censored": int(raw_ddg <= -4.0),
            "rosetta_somemin_ddg": "" if rosetta == "NA" else rosetta,
        })
    rows.sort(key=lambda r: (r["position"], r["mutation"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        f.write("# GB1 single-mutant folding stability, Nisthal et al. PNAS 2019 (chemical denaturation)\n")
        f.write("# ddg_kcal = dG_fold(mut) - dG_fold(wt); positive = destabilizing (source sign flipped)\n")
        f.write("# censored=1: source value at the -4 kcal/mol floor (too unstable to measure)\n")
        f.write("# rosetta_somemin_ddg: Rosetta prediction as published in the same table (source sign)\n")
        f.write(f"# raw file sha256: {hashlib.sha256(raw).hexdigest()}\n")
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} single mutants to {OUT} ({sum(r['censored'] for r in rows)} censored)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/nisthal_raw.csv")
