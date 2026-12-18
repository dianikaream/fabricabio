# Safety and biosecurity review (pre-public-sharing)

Milestone 5 item: "Review the safety and biosecurity implications of what the tool
can design before sharing it publicly." Written 18 Dec 2026 on branch
`milestone-5-hardening`, based on the code on `main` at `b832a75` plus this branch.

This is an engineering review, not legal advice. It describes what Fabricabio can
and cannot do today, where risk could grow, and practical guardrails to put in place
before a public release. The top-level README already states the intent: the tool is
primarily aimed at cancer research and must not be used for bioweapons.

## 1. Current capability inventory

### What Fabricabio can do today

| Capability | Where | Notes |
| --- | --- | --- |
| Load, edit and mutate protein/DNA sequences; GenBank/FASTA I/O | `features/sequence.py` | Operates on sequences the user supplies |
| Structure input | `backends/folder.py` | Reads structures predicted elsewhere (stored Boltz output from a Colab notebook). Fabricabio does not run a structure-prediction model itself |
| Mutant structures | `features/mutant_structure.py` | Rebuilds side chains on the wild-type backbone |
| Short MD and stability estimates | `backends/md_openmm.py`, `md_amoeba.py`, `md_region_openmm.py`, `backends/stability_lra.py` | Single-enzyme stability approximations (linear response, not free energy); short CPU runs |
| Adaptive fidelity, surrogate, optional MACE tier | `fidelity/`, `features/surrogate.py`, `backends/mlpotential_mace.py` | Chooses where to spend MD; MACE gives energies/forces of a geometry |
| Metabolic network (FBA) | `features/metabolic.py`, `backends/metabolic_cobra.py` | `e_coli_core` model, knockout scans, uncertainty propagation, sensitivity |
| Assemblies and membranes, coarse-grained | `features/assembly.py`, `backends/cg_openmm.py` | C-alpha Go-like model with an implicit bilayer slab; biased toward the input fold; not docking or design |
| Genome editing | `features/genome.py` | Multi-chromosome/plasmid insert, delete, knock out, replace, substitute, codon mutation, inversion; CDS translation checks |
| SBOL3 / GenBank / FASTA import and export | `features/genome_io.py`, Genome tab | Portable design files |
| Web workspace and local jobs | `gui/`, `design/jobs.py` | Local server bound to 127.0.0.1 by default |

### What Fabricabio cannot do today

- No *de novo* protein or binder generation, no sequence design / inverse folding,
  no generative genome models.
- No viral vector, pathogen, toxin or virulence design pipeline, and no host-range
  or immune-evasion modelling.
- No automated ordering from DNA synthesis providers, no lab automation or protocol
  generation, and no remote job execution.
- No multi-organism evolution, gain-of-function prediction, or transmission models.
- Predictions are approximate and carry stated uncertainty; they are not validated
  designs ready for the lab.

## 2. Risk assessment

Today Fabricabio is an analysis and editing tool: it scores and edits sequences the
user already has. Its direct misuse potential is low compared with generative design
tools, DNA synthesis ordering, or lab automation. The main risks are indirect and
grow with planned features.

| Area | Current risk | Risk as capabilities scale |
| --- | --- | --- |
| Sequence and genome editing | Low. Edits are user-specified; outputs are files | Medium if batch editing or automated variant generation is added: large mutant libraries could be produced without review |
| SBOL3 / GenBank export | Low. Portable formats are a feature, and files are plain text a person can inspect | Medium: exported designs can be handed to synthesis providers or other tools, so export is the natural point for screening |
| Structure prediction and generative backends (planned remote Boltz, possible design models) | Not present | Higher: structure prediction plus design models can propose new sequences with desired binding, which is the dual-use step |
| Autonomous or batch mutant screening | Limited: adaptive runs evaluate variants the user listed | Medium to high if a search loop proposes and ranks new variants on its own |
| Metabolic / cell models | Low: FBA of a core *E. coli* model | Low to medium: could help optimize production of a harmful compound if combined with pathway design, but no such feature exists |
| Web server exposure | Low while bound to localhost | Medium if hosted publicly: untrusted users and uploads, and a need for authentication and logging |

Other safety notes:

- **Scientific misuse / over-trust:** short MD and approximate stability scores can be
  misread as reliable predictions. The UI labels fake backends and placeholder
  thresholds; documentation should keep doing so.
- **License:** MACE-OFF23 weights are non-commercial (academic license); relevant for
  any commercial distribution.
- **Data provenance:** imported SBOL3/GenBank files are untrusted input. The disk
  cache avoids pickle for this reason; parsers should keep rejecting malformed input
  rather than guessing.

## 3. Guardrails and governance checklist (before public release)

None of the screening items below is implemented yet; they are recommendations.

**Sequence screening**
- [ ] Add a screening hook that runs before any export (SBOL3, GenBank, FASTA
      download) and before any future synthesis-order integration. Screen DNA and
      translated protein sequences against controlled pathogen and toxin sequences.
- [ ] Prefer an established community approach rather than a home-made list: the
      International Biosecurity and Biosafety Initiative for Science (IBBIS) Common
      Mechanism for DNA synthesis screening, and the guidance in the US HHS
      *Screening Framework Guidance for Providers and Users of Synthetic Nucleic
      Acids* (and its successors). Check the current versions before relying on them.
- [ ] Define what happens on a hit or an inconclusive result: block export, show the
      reason, and require human review. Log the outcome.
- [ ] Screen both strands and all reading frames for DNA, and handle edited
      multi-contig genomes contig by contig.

**Provenance and audit**
- [ ] Record provenance in exports: tool version, git SHA, date, parent design,
      edit history. (Edit history is written to GenBank COMMENT lines today but not
      restored on import, and is not stored in SBOL3.)
- [ ] Keep an audit log of exports and screening outcomes if the tool is hosted for
      more than one user.

**Human in the loop**
- [ ] Keep exports user-initiated (they are today, through the Genome tab's Export
      and Download buttons); do not add automatic export or ordering.
- [ ] Require explicit confirmation before any future batch export of many variants.

**Use policy and licensing**
- [ ] Add a LICENSE file and an acceptable-use statement consistent with the README's
      cancer-research focus and its prohibition on bioweapons; add a disclaimer that
      predictions are approximate and not lab-ready.
- [ ] State the MACE-OFF23 non-commercial license in the distribution notes.
- [ ] If hosted publicly: authentication, upload size limits, and no execution of
      uploaded content.

**Re-review triggers**

Repeat this review when any of these is added:
- a structure-prediction or generative design backend (remote Boltz, inverse folding,
  diffusion design);
- automated or search-based mutant generation, or autonomous design loops;
- integration with DNA synthesis ordering or lab automation;
- pathogen-, toxin-, viral-vector- or host-range-related models or datasets;
- public hosting or multi-user deployment;
- a change in applicable law or guidance on synthesis screening.

## 4. Summary

Fabricabio today analyses and edits user-supplied sequences and structures; it does
not generate new proteins or genomes, model pathogens, or order synthesis. Before
public sharing, the most useful steps are: a screening hook at export, provenance in
exported files, a license and acceptable-use statement, and a commitment to re-review
when generative, screening-search or ordering features are added.
