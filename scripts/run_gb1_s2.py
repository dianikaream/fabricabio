from fabricabio.backends.folder import FolderStructureBackend
from fabricabio.backends.md_base import MDSettings
from fabricabio.backends.md_openmm import OpenMMBackend
from fabricabio.engine import DiskCache
from fabricabio.features import sequence_feature
from fabricabio.features.md import md_feature
from fabricabio.features.structure import structure_feature

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
cache = DiskCache("cache")

wt = sequence_feature("gb1", GB1, "protein")
fold = structure_feature("fold", wt, FolderStructureBackend("predictions"))
settings = MDSettings(production_ps=10000, report_interval_ps=10)  # 10 ns, 1000 frames
r = md_feature("md", fold, OpenMMBackend(), settings).evaluate(cache)

print("uncertainty:", round(r.uncertainty, 2))
print("convergence:", {k: round(v, 3) for k, v in r.meta["convergence"].items()})
valid = [(i + 1, v) for i, v in enumerate(r.value.s2_nh) if v is not None]
print("mean N-H S2:", round(sum(v for _, v in valid) / len(valid), 2))
lowest = sorted(valid, key=lambda t: t[1])[:8]
print("lowest S2 (most flexible), (residue, S2):", [(i, round(v, 2)) for i, v in lowest])
