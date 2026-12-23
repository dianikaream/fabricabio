"""Curated built-in reference genome presets for Cat, Horse, and Human.

Assemblies:
- Cat:   F.catus_Fca126_mat1.0 (18 autosomes chrA1..F2 + chrX, chrY, chrM)
- Horse: EquCab3.0 (31 autosomes chr1..chr31 + chrX, chrY, chrM)
- Human: GRCh38 (22 autosomes chr1..chr22 + chrX, chrY, chrM)

Each locus entry matches genome_index._LocusTuple:
(symbol, name, contig, start, end, strand, coupled_to_model, model_locus, organs, role, n_exons)
"""

from __future__ import annotations

_LocusTuple = tuple[
    str,
    str,
    str,
    int,
    int,
    str,
    bool,
    str | None,
    tuple[str, ...],
    str,
    int,
]

# ---------------------------------------------------------------------------
# Cat: Felis catus (F.catus_Fca126_mat1.0)
# ---------------------------------------------------------------------------

CAT_FCA126_CHROMS: list[tuple[str, int]] = [
    ("chrA1", 239_914_966),
    ("chrA2", 168_930_450),
    ("chrA3", 142_234_631),
    ("chrB1", 206_938_286),
    ("chrB2", 154_142_978),
    ("chrB3", 148_491_486),
    ("chrB4", 142_409_745),
    ("chrC1", 222_393_129),
    ("chrC2", 159_597_830),
    ("chrD1", 115_907_064),
    ("chrD2", 88_925_789),
    ("chrD3", 94_987_271),
    ("chrD4", 94_972_099),
    ("chrE1", 62_362_459),
    ("chrE2", 62_551_344),
    ("chrE3", 41_939_187),
    ("chrF1", 70_011_169),
    ("chrF2", 83_359_027),
    ("chrX", 129_986_765),
    ("chrY", 2_598_519),
    ("chrM", 17_009),
]

CAT_CURATED_LOCI: list[_LocusTuple] = [
    # --- 8 Modeled Feline Loci (MODEL) ---
    ("TYR", "Tyrosinase (Siamese Colorpoint / Albino)", "chrD1", 45_820_000, 45_930_000, "+", True, "TYR", ("coat", "ears"), "Coupled to 3D simulator: temperature-sensitive cs/cs Siamese dark extremity points and c/c albinism.", 5),
    ("ASIP", "Agouti Signaling Protein (Tabby vs Solid)", "chrA3", 25_610_000, 25_655_000, "+", True, "ASIP", ("coat",), "Coupled to 3D simulator: switches between mackerel tabby banding (A/-) and solid coat (a/a).", 4),
    ("MC1R", "Melanocortin 1 Receptor (Extension / Amber)", "chrE2", 60_210_000, 60_214_000, "+", True, "MC1R", ("coat",), "Coupled to 3D simulator: shifts eumelanin coat toward warm amber/orange pheomelanin (e/e).", 1),
    ("MLPH", "Melanophilin (Dilute)", "chrC1", 216_520_000, 216_580_000, "-", True, "MLPH", ("coat",), "Coupled to 3D simulator: melanosome clumping diluting black to blue-gray and amber to cream (d/d).", 16),
    ("FGF5", "Fibroblast Growth Factor 5 (Coat Length)", "chrB1", 136_410_000, 136_435_000, "+", True, "FGF5", ("coat",), "Coupled to 3D simulator: prolongs anagen hair growth producing longhair coat and higher insulation (l/l).", 3),
    ("KRT71", "Keratin 71 (Devon Rex / Sphynx)", "chrB4", 82_140_000, 82_152_000, "-", True, "KRT71", ("coat",), "Coupled to 3D simulator: produces Devon Rex wavy coat (re/re) or Sphynx hairlessness (hr/hr).", 9),
    ("TBXT", "T-Box Transcription Factor T (Manx Taillessness)", "chrB2", 150_220_000, 150_231_000, "+", True, "TBXT", ("tail", "skeleton"), "Coupled to 3D simulator: autosomal dominant Manx bobtail (M/+); M/M embryonic lethal.", 8),
    ("MSTN", "Myostatin (GDF8 Skeletal Muscle Mass)", "chrC1", 160_410_000, 160_417_000, "-", True, "MSTN", ("limbs_muscle", "body_frame"), "Coupled to 3D simulator: negative regulator of feline skeletal muscle hypertrophy and vertical leap impulse.", 3),
    # --- 30 Reference Organ & System Loci (REF) ---
    ("MYH7", "Myosin Heavy Chain 7 (Cardiac Beta)", "chrB3", 28_420_000, 28_445_000, "-", False, None, ("heart",), "REF locus: sarcomeric beta-myosin heavy chain governing feline ventricular contractility.", 40),
    ("MYBPC3", "Myosin Binding Protein C3 (Cardiac)", "chrD1", 104_120_000, 104_142_000, "-", False, None, ("heart",), "REF locus: cardiac myosin-binding protein C; classic feline hypertrophic cardiomyopathy locus.", 35),
    ("NKX2-5", "NK2 Homeobox 5 (Cardiac Transcription Factor)", "chrA1", 198_210_000, 198_216_000, "-", False, None, ("heart",), "REF locus: master homeobox transcription factor for cardiac morphogenesis.", 2),
    ("SCN5A", "Sodium Voltage-Gated Channel Alpha Subunit 5", "chrA2", 12_540_000, 12_635_000, "-", False, None, ("heart",), "REF locus: cardiac Nav1.5 sodium channel driving ventricular depolarization.", 28),
    ("SFTPC", "Surfactant Protein C", "chrB1", 44_120_000, 44_126_000, "+", False, None, ("lungs",), "REF locus: alveolar type II surfactant protein maintaining feline lung compliance.", 6),
    ("NKX2-1", "NK2 Homeobox 1 (TTF-1)", "chrB3", 41_820_000, 41_826_000, "-", False, None, ("lungs",), "REF locus: lung branching morphogenesis and surfactant transcriptional regulator.", 3),
    ("FOXF1", "Forkhead Box F1", "chrE2", 54_320_000, 54_326_000, "+", False, None, ("lungs", "gi_tract"), "REF locus: pulmonary microvascular and foregut mesenchyme patterning factor.", 2),
    ("PAX6", "Paired Box 6 (Forebrain & Eye)", "chrD1", 89_540_000, 89_572_000, "-", False, None, ("brain",), "REF locus: neocortical neurogenesis and feline visual cortex/ocular patterning.", 14),
    ("BDNF", "Brain-Derived Neurotrophic Factor", "chrD1", 96_210_000, 96_275_000, "-", False, None, ("brain",), "REF locus: synaptic plasticity and sensory-motor neural circuit maturation.", 5),
    ("FOXP2", "Forkhead Box P2", "chrA2", 142_610_000, 142_920_000, "+", False, None, ("brain",), "REF locus: motor-coordination and sensorimotor circuit transcription factor.", 17),
    ("SOX2", "SRY-Box Transcription Factor 2", "chrC2", 95_420_000, 95_423_000, "+", False, None, ("brain",), "REF locus: neural stem cell pluripotency and CNS progenitor maintenance.", 1),
    ("HNF4A", "Hepatocyte Nuclear Factor 4 Alpha", "chrA3", 38_120_000, 38_195_000, "+", False, None, ("liver",), "REF locus: master transcriptional regulator of hepatic gluconeogenesis and lipid metabolism.", 10),
    ("ALB", "Serum Albumin", "chrB1", 122_450_000, 122_468_000, "+", False, None, ("liver",), "REF locus: primary hepatic plasma protein maintaining colloid osmotic pressure.", 15),
    ("UGT1A6", "UDP Glucuronosyltransferase 1A6 (Feline Pseudogene)", "chrC1", 211_320_000, 211_328_000, "+", False, None, ("liver",), "REF locus: classic feline hepatic glucuronidation deficiency locus explaining acetaminophen sensitivity.", 5),
    ("CDX2", "Caudal Type Homeobox 2", "chrA1", 84_210_000, 84_218_000, "-", False, None, ("gi_tract",), "REF locus: intestinal epithelial identity and obligate-carnivore gut maintenance.", 3),
    ("TAS1R2", "Taste 1 Receptor Member 2 (Feline Sweet-Taste Pseudogene)", "chrC1", 22_410_000, 22_425_000, "+", False, None, ("gi_tract",), "REF locus: microdeleted sweet-taste receptor reflecting obligate carnivore dietary specialization.", 6),
    ("LGR5", "Leucine Rich Repeat Containing G Protein-Coupled Receptor 5", "chrB4", 96_820_000, 96_945_000, "+", False, None, ("gi_tract",), "REF locus: intestinal crypt stem cell marker supporting mucosal turnover.", 18),
    ("PKD1", "Polycystin 1 (Feline Renal Cystic Disease)", "chrE3", 39_120_000, 39_168_000, "-", False, None, ("kidneys",), "REF locus: renal tubular mechanosensor; classic Persian/feline polycystic kidney disease locus.", 46),
    ("WT1", "WT1 Transcription Factor", "chrD1", 87_620_000, 87_668_000, "-", False, None, ("kidneys",), "REF locus: glomerular podocyte specification and nephron development.", 10),
    ("AQP2", "Aquaporin 2", "chrB4", 80_210_000, 80_217_000, "+", False, None, ("kidneys",), "REF locus: collecting duct water channel enabling feline high urine concentration.", 4),
    ("RUNX2", "RUNX Family Transcription Factor 2", "chrB2", 52_410_000, 52_590_000, "+", False, None, ("skeleton", "ribcage"), "REF locus: master osteoblast differentiation and ossification regulator.", 8),
    ("COL1A1", "Collagen Type I Alpha 1 Chain", "chrE1", 43_120_000, 43_138_000, "-", False, None, ("skeleton", "ribcage"), "REF locus: primary structural bone collagen providing feline skeletal tensile resilience.", 51),
    ("SOX9", "SRY-Box Transcription Factor 9", "chrE1", 56_820_000, 56_826_000, "+", False, None, ("skeleton", "ribcage", "ears"), "REF locus: chondrocyte differentiation across ribcage, limb growth plates, and ear cartilage.", 3),
    ("HOXA9", "Homeobox A9 (Axial & Ribcage Patterning)", "chrA2", 62_140_000, 62_145_000, "-", False, None, ("ribcage", "skeleton"), "REF locus: thoracolumbar vertebral and ribcage regional specification.", 2),
    ("ACTN3", "Actinin Alpha 3 (Fast-Twitch Power)", "chrD1", 107_210_000, 107_226_000, "+", False, None, ("limbs_muscle",), "REF locus: fast-twitch glycolytic sarcomere Z-disc protein supporting explosive feline leaping.", 21),
    ("TTN", "Titin (Sarcomeric Elastic Spring)", "chrC1", 148_210_000, 148_490_000, "-", False, None, ("limbs_muscle", "heart"), "REF locus: giant myofibrillar passive elastic tension spring in skeletal and cardiac muscle.", 312),
    ("HOXD13", "Homeobox D13 (Limb & Digit Patterning)", "chrC1", 152_420_000, 152_425_000, "+", False, None, ("limbs_muscle", "skeleton"), "REF locus: distal autopod and retractable claw/paw digit patterning.", 2),
    ("TRPV4", "Transient Receptor Potential Vanilloid 4 (Scottish Fold Ear Cartilage)", "chrD3", 81_240_000, 81_285_000, "-", False, None, ("ears", "skeleton"), "REF locus: chondrocyte calcium channel regulating ear pinna cartilage rigidity.", 16),
    ("IGF1", "Insulin-Like Growth Factor 1", "chrB4", 118_420_000, 118_498_000, "-", False, None, ("body_frame", "liver", "skeleton"), "REF locus: endocrine somatic growth effector scaling feline body size.", 6),
    ("HES7", "Hes Family bHLH Transcription Factor 7 (Somitogenesis Clock)", "chrE1", 6_820_000, 6_825_000, "-", False, None, ("tail", "skeleton"), "REF locus: segmentation clock oscillator regulating caudal vertebral somite count.", 4),
]

# ---------------------------------------------------------------------------
# Horse: Equus caballus (EquCab3.0)
# ---------------------------------------------------------------------------

HORSE_EQUCAB3_CHROMS: list[tuple[str, int]] = [
    ("chr1", 188_260_577),
    ("chr2", 121_350_024),
    ("chr3", 121_351_753),
    ("chr4", 109_462_549),
    ("chr5", 96_759_418),
    ("chr6", 87_230_776),
    ("chr7", 100_787_686),
    ("chr8", 97_563_019),
    ("chr9", 85_793_548),
    ("chr10", 85_155_674),
    ("chr11", 61_676_932),
    ("chr12", 36_959_001),
    ("chr13", 43_784_481),
    ("chr14", 94_600_239),
    ("chr15", 92_851_443),
    ("chr16", 88_962_352),
    ("chr17", 80_752_621),
    ("chr18", 82_641_348),
    ("chr19", 62_681_739),
    ("chr20", 65_344_644),
    ("chr21", 58_984_458),
    ("chr22", 50_928_160),
    ("chr23", 55_556_184),
    ("chr24", 48_285_647),
    ("chr25", 40_282_968),
    ("chr26", 43_147_642),
    ("chr27", 40_251_286),
    ("chr28", 47_348_598),
    ("chr29", 34_776_055),
    ("chr30", 31_395_954),
    ("chr31", 26_001_039),
    ("chrX", 128_206_784),
    ("chrY", 9_487_853),
    ("chrM", 16_660),
]

HORSE_CURATED_LOCI: list[_LocusTuple] = [
    # --- 8 Modeled Equine Loci (MODEL) ---
    ("LCORL", "Ligand Dependent Nuclear Receptor Corepressor Like (Stature QTL)", "chr3", 107_373_000, 107_550_000, "-", True, "LCORL", ("body_frame", "skeleton"), "Coupled to 3D simulator: major equine stature & withers height QTL (standard riding vs Warmblood vs Draft).", 8),
    ("HMGA2", "High Mobility Group AT-Hook 2 (Pony / Miniature Stature)", "chr6", 81_480_000, 81_610_000, "+", True, "HMGA2", ("body_frame", "skeleton", "ears"), "Coupled to 3D simulator: drives pony (p/+) and miniature horse (p/p) proportional stature reduction.", 5),
    ("MSTN", "Myostatin ('Speed Gene' & Hindlimb Musculature)", "chr18", 66_490_000, 66_496_000, "-", True, "MSTN", ("limbs_muscle", "body_frame"), "Coupled to 3D simulator: equine 'Speed Gene' modulating sprinter (C/C) vs stayer (T/T) hindlimb muscle mass & PCSA.", 3),
    ("MC1R", "Melanocortin 1 Receptor (Extension: Bay/Black vs Chestnut)", "chr3", 36_259_000, 36_261_000, "+", True, "MC1R", ("coat",), "Coupled to 3D simulator: E/- enables black/bay pigment; e/e produces chestnut/sorrel coat.", 1),
    ("ASIP", "Agouti Signaling Protein (Bay vs Solid Black)", "chr22", 25_165_000, 25_175_000, "+", True, "ASIP", ("coat",), "Coupled to 3D simulator: restricts black pigment to mane/tail/lower legs (bay A/-) vs solid black (a/a).", 4),
    ("SLC45A2", "Solute Carrier Family 45 Member 2 (Cream Dilution / MATP)", "chr21", 30_660_000, 30_695_000, "-", True, "SLC45A2", ("coat",), "Coupled to 3D simulator: Cr/n yields palomino/buckskin; Cr/Cr yields cremello/perlino with blue eyes.", 7),
    ("DMRT3", "DMRT3 ('Gait Keeper' Locomotion Locus)", "chr23", 22_998_000, 23_018_000, "+", True, "DMRT3", ("limbs_muscle", "brain"), "Coupled to 3D simulator: spinal CPG regulator enabling ambling and pacing gaits (C/A, A/A).", 2),
    ("KIT", "KIT Proto-Oncogene (Tobiano Pinto Spotting)", "chr3", 79_540_000, 79_620_000, "+", True, "KIT", ("coat",), "Coupled to 3D simulator: ECA3 inversion produces tobiano white pinto spotting over legs and flanks (To/+).", 21),
    # --- 30 Reference Organ & System Loci (REF) ---
    ("MYH7", "Myosin Heavy Chain 7 (Equine Athletic Heart)", "chr1", 159_240_000, 159_265_000, "-", False, None, ("heart",), "REF locus: cardiac sarcomeric myosin supporting large equine athletic stroke volume (~900 mL).", 40),
    ("NKX2-5", "NK2 Homeobox 5", "chr14", 31_420_000, 31_426_000, "-", False, None, ("heart",), "REF locus: cardiac chamber morphogenesis transcription factor.", 2),
    ("SCN5A", "Sodium Voltage-Gated Channel Alpha Subunit 5", "chr16", 19_810_000, 19_900_000, "-", False, None, ("heart",), "REF locus: ventricular action potential sodium channel.", 28),
    ("PPARGC1A", "PGC-1alpha (Cardiac & Aerobic Mitochondrial Biogenesis)", "chr3", 100_820_000, 100_925_000, "-", False, None, ("heart", "limbs_muscle"), "REF locus: master regulator of equine athletic aerobic oxidative capacity.", 13),
    ("SFTPC", "Surfactant Protein C", "chr2", 34_120_000, 34_126_000, "+", False, None, ("lungs",), "REF locus: alveolar surfactant protein supporting high-flow equine ventilatory mechanics.", 6),
    ("NKX2-1", "NK2 Homeobox 1", "chr1", 168_420_000, 168_426_000, "-", False, None, ("lungs",), "REF locus: pulmonary airway branching and surfactant transcriptional regulator.", 3),
    ("FOXF1", "Forkhead Box F1", "chr3", 31_820_000, 31_826_000, "+", False, None, ("lungs", "gi_tract"), "REF locus: pulmonary vascular and foregut mesenchyme patterning.", 2),
    ("PAX6", "Paired Box 6", "chr7", 92_410_000, 92_445_000, "-", False, None, ("brain",), "REF locus: cortical neurogenesis and wide-field equine visual patterning.", 14),
    ("BDNF", "Brain-Derived Neurotrophic Factor", "chr7", 96_120_000, 96_180_000, "-", False, None, ("brain",), "REF locus: synaptic plasticity and motor learning neurotrophin.", 5),
    ("FOXP2", "Forkhead Box P2", "chr4", 82_120_000, 82_410_000, "+", False, None, ("brain",), "REF locus: sensorimotor coordination transcription factor.", 17),
    ("SOX2", "SRY-Box Transcription Factor 2", "chr19", 21_410_000, 21_413_000, "+", False, None, ("brain",), "REF locus: neural progenitor maintenance.", 1),
    ("HNF4A", "Hepatocyte Nuclear Factor 4 Alpha", "chr22", 34_210_000, 34_285_000, "+", False, None, ("liver",), "REF locus: hepatic gluconeogenesis and bile metabolism master regulator.", 10),
    ("ALB", "Serum Albumin", "chr3", 67_120_000, 67_140_000, "+", False, None, ("liver",), "REF locus: major hepatic plasma protein.", 15),
    ("CYP3A89", "Cytochrome P450 3A89 (Equine Hepatic)", "chr13", 10_420_000, 10_455_000, "+", False, None, ("liver",), "REF locus: equine hepatic cytochrome P450 xenobiotic oxidase.", 13),
    ("CDX2", "Caudal Type Homeobox 2", "chr17", 24_820_000, 24_828_000, "-", False, None, ("gi_tract",), "REF locus: hindgut epithelial identity in the massive equine cecum and large colon.", 3),
    ("SLC5A1", "Sodium/Glucose Cotransporter 1 (SGLT1)", "chr8", 29_120_000, 29_180_000, "+", False, None, ("gi_tract",), "REF locus: equine small-intestinal glucose transporter sensitive to starch load.", 15),
    ("LGR5", "LGR5 Intestinal Stem Cell Marker", "chr6", 74_210_000, 74_330_000, "+", False, None, ("gi_tract",), "REF locus: colonic and cecal crypt stem cell maintenance.", 18),
    ("WT1", "WT1 Transcription Factor", "chr7", 90_620_000, 90_670_000, "-", False, None, ("kidneys",), "REF locus: glomerular podocyte specification and nephrogenesis.", 10),
    ("AQP2", "Aquaporin 2", "chr6", 69_420_000, 69_428_000, "+", False, None, ("kidneys",), "REF locus: renal collecting duct water homeostasis channel.", 4),
    ("NPHS1", "Nephrin", "chr10", 12_410_000, 12_438_000, "-", False, None, ("kidneys",), "REF locus: glomerular filtration slit diaphragm protein.", 29),
    ("RUNX2", "RUNX2 Osteoblast Master Regulator", "chr20", 42_180_000, 42_360_000, "+", False, None, ("skeleton", "ribcage"), "REF locus: cannon bone, vertebral, and ribcage ossification regulator.", 8),
    ("COL1A1", "Collagen Type I Alpha 1 Chain", "chr11", 26_120_000, 26_140_000, "-", False, None, ("skeleton", "ribcage"), "REF locus: cortical bone collagen matrix supporting 500+ kg equine gallop loads.", 51),
    ("SOX9", "SRY-Box Transcription Factor 9", "chr11", 8_420_000, 8_426_000, "+", False, None, ("skeleton", "ribcage", "ears"), "REF locus: endochondral growth plate, ribcage, and ear cartilage regulator.", 3),
    ("HOXA9", "Homeobox A9", "chr4", 51_240_000, 51_245_000, "-", False, None, ("ribcage", "skeleton"), "REF locus: thoracic ribcage and vertebral column patterning.", 2),
    ("ACTN3", "Actinin Alpha 3", "chr12", 26_820_000, 26_836_000, "+", False, None, ("limbs_muscle",), "REF locus: fast-twitch equine hindquarter sarcomere power protein.", 21),
    ("TTN", "Titin", "chr18", 54_120_000, 54_410_000, "-", False, None, ("limbs_muscle", "heart"), "REF locus: giant myofibrillar spring in skeletal and cardiac muscle.", 312),
    ("EYA1", "EYA Transcriptional Coactivator 1 (Pinna & Inner Ear)", "chr9", 36_420_000, 36_580_000, "-", False, None, ("ears",), "REF locus: auditory and mobile equine pinna development.", 16),
    ("IGF1", "Insulin-Like Growth Factor 1", "chr28", 18_420_000, 18_498_000, "-", False, None, ("body_frame", "liver", "skeleton"), "REF locus: endocrine growth effector scaling equine frame size.", 6),
    ("ZFAT", "Zinc Finger and AT-Hook Domain Containing (Equine Stature)", "chr9", 75_510_000, 75_690_000, "-", False, None, ("body_frame", "skeleton"), "REF locus: secondary equine withers-height QTL.", 18),
    ("TBXT", "T-Box Transcription Factor T (Caudal Tail Axis)", "chr31", 4_120_000, 4_132_000, "+", False, None, ("tail", "skeleton"), "REF locus: notochord and caudal tail vertebral axis elongation.", 8),
]

# ---------------------------------------------------------------------------
# Human: Homo sapiens (GRCh38)
# ---------------------------------------------------------------------------

HUMAN_GRCH38_CHROMS: list[tuple[str, int]] = [
    ("chr1", 248_956_422),
    ("chr2", 242_193_529),
    ("chr3", 198_295_559),
    ("chr4", 190_214_555),
    ("chr5", 181_538_259),
    ("chr6", 170_805_979),
    ("chr7", 159_345_973),
    ("chr8", 145_138_636),
    ("chr9", 138_394_717),
    ("chr10", 133_797_422),
    ("chr11", 135_086_622),
    ("chr12", 133_275_309),
    ("chr13", 114_364_328),
    ("chr14", 107_043_718),
    ("chr15", 101_991_189),
    ("chr16", 90_338_345),
    ("chr17", 83_257_441),
    ("chr18", 80_373_285),
    ("chr19", 58_617_616),
    ("chr20", 64_444_167),
    ("chr21", 46_709_983),
    ("chr22", 50_818_468),
    ("chrX", 156_040_895),
    ("chrY", 57_227_415),
    ("chrM", 16_569),
]

HUMAN_CURATED_LOCI: list[_LocusTuple] = [
    # --- 8 Modeled Human Loci (MODEL) ---
    ("FGFR3", "Fibroblast Growth Factor Receptor 3 (Stature / Achondroplasia)", "chr4", 1_793_293, 1_808_872, "+", True, "FGFR3", ("skeleton", "body_frame", "limbs_muscle"), "Coupled to 3D simulator: G380R/+ achondroplasia (~130 cm, shorter limbs); G380R/G380R neonatal-lethal.", 18),
    ("MSTN", "Myostatin (GDF8 Skeletal Muscle Hypertrophy)", "chr2", 190_055_699, 190_062_729, "-", True, "MSTN", ("limbs_muscle", "body_frame"), "Coupled to 3D simulator: negative regulator of human skeletal muscle mass and lower-limb power.", 3),
    ("ACTN3", "Alpha-Actinin-3 (R577X Fast-Twitch Power)", "chr11", 66_546_393, 66_563_334, "+", True, "ACTN3", ("limbs_muscle",), "Coupled to 3D simulator: R/R sprint/power vs X/X endurance fast-twitch muscle fiber modulation.", 21),
    ("MC1R", "Melanocortin 1 Receptor (Hair & Skin Pheomelanin)", "chr16", 89_917_879, 89_920_977, "+", True, "MC1R", ("coat",), "Coupled to 3D simulator: R/R alleles shift melanogenesis to red/auburn hair and fair skin.", 1),
    ("TYR", "Tyrosinase (OCA1 Oculocutaneous Albinism)", "chr11", 89_177_877, 89_295_759, "+", True, "TYR", ("coat",), "Coupled to 3D simulator: c/c OCA1 loss-of-function produces albinism overriding melanin loci.", 5),
    ("SLC24A5", "Solute Carrier Family 24 Member 5 (Cutaneous Melanin Tone)", "chr15", 48_120_990, 48_142_672, "+", True, "SLC24A5", ("coat",), "Coupled to 3D simulator: A111T variant modulating baseline cutaneous melanin density.", 9),
    ("EDAR", "Ectodysplasin A Receptor (Hair Shaft Thickness 370A/V)", "chr2", 108_894_471, 108_989_371, "-", True, "EDAR", ("coat",), "Coupled to 3D simulator: V370A variant modulating scalp hair shaft thickness.", 12),
    ("FBN1", "Fibrillin-1 (Marfanoid Tall Slender Frame)", "chr15", 48_408_306, 48_645_788, "-", True, "FBN1", ("body_frame", "skeleton", "heart"), "Coupled to 3D simulator: het variant producing tall slender frame and elongated limbs.", 66),
    # --- 30 Reference Organ & System Loci (REF) ---
    ("MYH7", "Myosin Heavy Chain 7 (Cardiac Beta)", "chr14", 23_412_740, 23_435_660, "-", False, None, ("heart",), "REF locus: primary human ventricular sarcomeric beta-myosin heavy chain.", 40),
    ("MYBPC3", "Myosin Binding Protein C3 (Cardiac)", "chr11", 47_331_406, 47_352_957, "-", False, None, ("heart",), "REF locus: cardiac myosin-binding protein C regulating systolic contraction.", 35),
    ("NKX2-5", "NK2 Homeobox 5", "chr5", 173_232_109, 173_235_321, "-", False, None, ("heart",), "REF locus: master homeobox regulator of human cardiac septation and conduction.", 2),
    ("SCN5A", "Sodium Voltage-Gated Channel Alpha Subunit 5", "chr3", 38_548_062, 38_649_687, "-", False, None, ("heart",), "REF locus: cardiac Nav1.5 sodium channel governing ventricular depolarization.", 28),
    ("SFTPC", "Surfactant Protein C", "chr8", 22_156_935, 22_161_406, "+", False, None, ("lungs",), "REF locus: alveolar type II surfactant protein maintaining human lung compliance.", 6),
    ("NKX2-1", "NK2 Homeobox 1 (TTF-1)", "chr14", 36_516_392, 36_521_149, "-", False, None, ("lungs",), "REF locus: pulmonary branching and surfactant transcription factor.", 3),
    ("CFTR", "CF Transmembrane Conductance Regulator", "chr7", 117_480_025, 117_668_665, "+", False, None, ("lungs", "gi_tract"), "REF locus: epithelial chloride channel essential for airway and intestinal mucus hydration.", 27),
    ("FOXF1", "Forkhead Box F1", "chr16", 86_510_527, 86_516_610, "+", False, None, ("lungs", "gi_tract"), "REF locus: pulmonary microvascular and foregut mesenchyme patterning.", 2),
    ("PAX6", "Paired Box 6", "chr11", 31_784_779, 31_817_961, "-", False, None, ("brain",), "REF locus: human neocortical neurogenesis and ocular development.", 14),
    ("BDNF", "Brain-Derived Neurotrophic Factor", "chr11", 27_654_893, 27_722_058, "-", False, None, ("brain",), "REF locus: cortical synaptic plasticity and cognitive memory neurotrophin.", 5),
    ("FOXP2", "Forkhead Box P2 (Speech & Motor Circuits)", "chr7", 114_086_327, 114_693_765, "+", False, None, ("brain",), "REF locus: human corticostriatal speech and fine-motor coordination transcription factor.", 17),
    ("ASPM", "Assembly Factor for Spindle Microtubules (Cortical Size)", "chr1", 197_084_124, 197_146_654, "-", False, None, ("brain",), "REF locus: neural progenitor mitotic spindle regulator governing human cerebral cortex expansion.", 28),
    ("HNF4A", "Hepatocyte Nuclear Factor 4 Alpha", "chr20", 44_355_699, 44_432_845, "+", False, None, ("liver",), "REF locus: master transcriptional regulator of human hepatocyte metabolism.", 10),
    ("ALB", "Serum Albumin", "chr4", 73_404_255, 73_421_484, "+", False, None, ("liver",), "REF locus: primary hepatic plasma protein maintaining oncotic pressure.", 15),
    ("CYP3A4", "Cytochrome P450 3A4", "chr7", 99_756_967, 99_784_184, "-", False, None, ("liver",), "REF locus: major human hepatic xenobiotic and pharmaceutical metabolizing enzyme.", 13),
    ("CDX2", "Caudal Type Homeobox 2", "chr13", 27_962_103, 27_970_664, "-", False, None, ("gi_tract",), "REF locus: intestinal epithelial identity and mucosal homeostasis.", 3),
    ("LCT", "Lactase (Adult Lactase Persistence)", "chr2", 135_787_850, 135_837_184, "-", False, None, ("gi_tract",), "REF locus: brush-border disaccharidase regulating adult intestinal lactose digestion.", 17),
    ("LGR5", "LGR5 Intestinal Stem Cell Marker", "chr12", 71_439_569, 71_584_438, "+", False, None, ("gi_tract",), "REF locus: intestinal crypt stem cell marker.", 18),
    ("PKD1", "Polycystin 1", "chr16", 2_088_709, 2_135_898, "-", False, None, ("kidneys",), "REF locus: renal tubular epithelial mechanosensor.", 46),
    ("WT1", "WT1 Transcription Factor", "chr11", 32_387_775, 32_435_535, "-", False, None, ("kidneys",), "REF locus: glomerular podocyte specification and nephrogenesis.", 10),
    ("AQP2", "Aquaporin 2", "chr12", 49_948_730, 49_956_919, "+", False, None, ("kidneys",), "REF locus: vasopressin-regulated renal collecting duct water channel.", 4),
    ("RUNX2", "RUNX2 Osteoblast Master Regulator", "chr6", 45_328_157, 45_551_082, "+", False, None, ("skeleton", "ribcage"), "REF locus: master human osteoblast differentiation and skeletal ossification factor.", 8),
    ("COL1A1", "Collagen Type I Alpha 1 Chain", "chr17", 50_184_096, 50_201_632, "-", False, None, ("skeleton", "ribcage"), "REF locus: primary structural bone collagen in human vertebrae, ribs, and long bones.", 51),
    ("SOX9", "SRY-Box Transcription Factor 9", "chr17", 72_121_020, 72_126_416, "+", False, None, ("skeleton", "ribcage", "ears"), "REF locus: chondrogenesis regulator across ribcage, growth plates, and outer ear cartilage.", 3),
    ("HOXA9", "Homeobox A9", "chr7", 27_162_438, 27_165_540, "-", False, None, ("ribcage", "skeleton"), "REF locus: axial thoracic ribcage and vertebral patterning.", 2),
    ("TTN", "Titin", "chr2", 178_525_989, 178_807_423, "-", False, None, ("limbs_muscle", "heart"), "REF locus: giant sarcomeric passive spring in human skeletal and cardiac muscle.", 312),
    ("DMD", "Dystrophin", "chrX", 31_119_222, 33_339_609, "-", False, None, ("limbs_muscle", "heart"), "REF locus: sarcolemmal cytoskeletal anchor stabilizing human muscle fibers.", 79),
    ("GJB2", "Gap Junction Protein Beta 2 (Connexin 26)", "chr13", 20_187_470, 20_192_938, "-", False, None, ("ears",), "REF locus: cochlear gap junction channel essential for human auditory transduction.", 2),
    ("EYA1", "EYA Transcriptional Coactivator 1", "chr8", 71_197_433, 71_362_516, "-", False, None, ("ears", "kidneys"), "REF locus: branchio-oto-renal outer/inner ear and nephron morphogenesis factor.", 16),
    ("IGF1", "Insulin-Like Growth Factor 1", "chr12", 102_395_867, 102_480_644, "-", False, None, ("body_frame", "liver", "skeleton"), "REF locus: endocrine somatic growth effector scaling human adult stature.", 6),
]
