from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.engine import DiskCache
from fabricabio.features import sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.structure import structure_feature

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
cache = DiskCache("cache")  # repeat runs with the same settings are instant

wt = sequence_feature("gb1", GB1, "protein")
fold = structure_feature("fold", wt, FolderStructureBackend("predictions"))
md = md_feature("md", fold, OpenMMBackend(), MDSettings())  # 100 ps equilibration + 1 ns

r = md.evaluate(cache)
print("uncertainty:", round(r.uncertainty, 2))
print("run:", r.meta["run"])
print("convergence:", {k: round(v, 3) for k, v in r.meta["convergence"].items()})
rmsf = r.value.rmsf_angstrom
print("RMSF (A), first 5 and last 5 residues:", [round(x, 2) for x in rmsf[:5]], [round(x, 2) for x in rmsf[-5:]])
ranked = sorted(range(len(rmsf)), key=lambda i: -rmsf[i])[:8]
print("most flexible residues (1-based):", [(i + 1, round(rmsf[i], 2)) for i in ranked])
