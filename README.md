# MolGraft: Where Frozen LLMs Read 2D and 3D Molecular Representations

Official code, verified experimental artifacts, and LaTeX source for **MolGraft** (*"MolGraft: Where Frozen LLMs Read 2D and 3D Molecular Representations"*).

## Overview

General-domain LLMs usually read molecules as 1D SMILES strings, while multimodal molecular LLMs attach 2D/3D structure encoders at the input embedding layer (**Layer 0**). We ask a prior mechanistic question: **where and how do frozen LLMs actually read molecular structure?**

Across four open-weight LLMs from three families (**Qwen3-8B**, **Qwen2.5-7B**, **Gemma-3-12B**, **Llama-3.1-8B**) and three molecular encoders (**1D MoLFormer-XL**, **2D MoleculeSTM**, **3D Uni-Mol**), we establish three findings:

1. **Early-Mid Per-Atom Reading Window & Geometry–Causality Dissociation**:
   - After controlling 13 surface covariates, distinct LLM families share strongly aligned reading-window atom geometry (`0.765–0.937` canonical residualized CKA; `0.665–0.827` cross-spelling).
   - Minimal-edit activation patching reveals a sharp dissociation between representational similarity and causal usability: per-atom pair-flip accuracy peaks inside an early-mid reading window (`0–23%` depth) and hits `0.0%` by `50–68%` depth, while frozen pooled slots collapse on Qwen3 (`<= 2.7%` vs. `46.0%` per-atom).
2. **MolGraft Zero-SMILES Replacement & Zero-Backprop Cross-Family Transfer**:
   - Grafting per-atom 2D/3D features directly into a model's validation-selected interior layer $L^*$ lets **100% frozen Qwen3-8B** match native hidden-state reinjection in 3D (`47.3%` vs. `46.0%`, `102.9%` of native) using neutral placeholders alone.
   - A closed-form regularized affine bridge $T_{A \to B}$ fitted to paired anchor-atom states ports each encoder's frozen source projector across LLM families with **zero target backpropagation**, winning **24/24** cells (**16/16** cross-family) against all five controls and **96/96** positive margins (**95/96** strictly positive 95% CIs; **63/64** cross-family) on strictly disjoint unseen anchor slices (`overlap = 0`).
3. **Non-Destructive Downstream Integration**:
   - Residual SMILES-span cross-attention with a zero-initialized gate at $L^*$ beats matched Layer-0 placement in **14/15** frozen settings (with exact `0.00 ± 0.00 pp` 3-seed inactive ARC/MMLU drift on both Qwen3 and Llama-3.1) and **14/15** LoRA settings, boosts frozen **ChEBI-20** captioning BLEU-4 by **+68%** (2D) and **+34%** (3D), and improves Qwen3+3D regression means over SMILES-LoRA with `0.00 pp` mean BACE-audited MMLU drift.

## Repository Structure

```text
.
├── src/molgraft/               # Core library
│   ├── atom_align.py           # OpenSMILES heavy-atom <-> BPE token alignment & minimal-edit eval
│   ├── chemistry.py            # Bemis-Murcko scaffolds, minimal-edit pairs, predicates, conformers
│   ├── encoders.py             # Frozen 1D MoLFormer-XL, 2D MoleculeSTM, and 3D Uni-Mol wrappers
│   ├── llm_hooks.py            # Layer-L hidden-state extraction and per-atom replacement hooks
│   ├── metrics.py              # Residualized CKA, mutual-kNN, closed-form ridge/SVD bridge, cluster CIs
│   ├── models.py               # AtomContextualProjector & zero-gated SpanCrossAttentionGraft
│   └── paths.py                # Portable model & project root configuration (env-var overridable)
├── scripts/                    # End-to-end experiment, verification, and figure scripts
│   ├── build_registry.py       # Build locked scaffold-disjoint cohorts
│   ├── run_phase1_anatomy.py   # Phase 1A: cross-model CKA & readout layer-pair analysis
│   ├── run_phase1a_matched_null_and_atom_geo.py  # Size-binned matched nulls & atom-mean geometry
│   ├── run_phase1_causal.py    # Phase 1B: minimal-edit depth curves, pooling collapse, Gate-2 bridges
│   ├── run_phase1c_bottleneck_probing.py         # Phase 1C: frozen linear/MLP complementarity probes
│   ├── run_phase2_atom_transfer.py               # Phase 2: source projector & 24-cell cross-model transfer
│   ├── verify_disjoint_anchors.py                # Strict unseen-slice disjoint anchor verification (overlap=0)
│   ├── run_unimol_3d_coord_ablation.py           # Controlled fixed-Uni-Mol 3D vs 2D-flat vs 3D-noisy ablation
│   ├── run_phase3_downstream.py                  # Phase 3: MoleculeNet & QM9 (frozen/LoRA) + ARC/MMLU audit
│   ├── run_phase3_chebi_captioning.py            # Phase 3B: ChEBI-20 open-ended captioning & swap audit
│   ├── dump_v3_paper_numbers.py                  # Reproduce all headline paper metrics from archived JSONs
│   ├── generate_fig1_overview.py                 # Generate vector Figure 1 (paper/figures/fig1_overview.pdf)
│   ├── generate_figures_phase12.py               # Generate vector Figures 2 & 3
│   └── generate_figures_phase3.py                # Generate vector Figure 4
├── results/                    # Complete archived JSON results for Phases 1, 2, and 3
├── tests/                      # Unit tests for alignment, bridges, and zero-gate identity
├── paper/                      # ACL LaTeX source, 59-entry verified references.bib, and vector figures
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
export PYTHONPATH=src
```

Local model paths default to HuggingFace Hub IDs (`Qwen/Qwen3-8B`, `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-3-12b-it`, `ibm/MoLFormer-XL-both-10pct`) and `<repo>/models/{unimol_v1,moleculestm}`. Override any path via environment variables (`MOLGRAFT_ROOT`, `MOLGRAFT_MODELS_DIR`, `MOLGRAFT_QWEN3_PATH`, `MOLGRAFT_UNIMOL_DIR`, `MOLGRAFT_MOLECULESTM_DIR`; see `src/molgraft/paths.py`).

## Quick Verification (No GPU Required)

1. **Run unit tests**:
   ```bash
   PYTHONPATH=src pytest tests/
   ```
2. **Verify all paper numbers directly from the archived JSON results**:
   ```bash
   python scripts/dump_v3_paper_numbers.py
   ```
3. **Regenerate all four publication vector figures**:
   ```bash
   python scripts/generate_fig1_overview.py
   python scripts/generate_figures_phase12.py
   python scripts/generate_figures_phase3.py
   ```

## Reproducing Experiments (GPU)

```bash
# 0. Build locked scaffold-disjoint dataset registry
PYTHONPATH=src python scripts/build_registry.py

# 1. Phase 1: Geometry, matched nulls, causal reading-window patching, and complementarity probes
PYTHONPATH=src python scripts/run_phase1_anatomy.py
PYTHONPATH=src python scripts/run_phase1a_matched_null_and_atom_geo.py
PYTHONPATH=src python scripts/run_phase1_causal.py
PYTHONPATH=src python scripts/run_phase1c_bottleneck_probing.py --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase1c_bottleneck_probing.py --encoder unimol_3d

# 2. Phase 2: Frozen zero-SMILES replacement, 24-cell transfer, disjoint anchors, and 3D coord ablation
PYTHONPATH=src python scripts/run_phase2_atom_transfer.py --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase2_atom_transfer.py --encoder unimol_3d
PYTHONPATH=src python scripts/verify_disjoint_anchors.py --encoder moleculestm_2d
PYTHONPATH=src python scripts/verify_disjoint_anchors.py --encoder unimol_3d
PYTHONPATH=src python scripts/run_unimol_3d_coord_ablation.py

# 3. Phase 3: Multi-encoder, cross-family downstream benchmarks & ChEBI-20 captioning
PYTHONPATH=src python scripts/run_phase3_downstream.py --llm qwen3_8b --encoder moleculestm_2d --epochs 4
PYTHONPATH=src python scripts/run_phase3_downstream.py --llm qwen3_8b --encoder unimol_3d --epochs 4
PYTHONPATH=src python scripts/run_phase3_downstream.py --llm llama31_8b --encoder unimol_3d --epochs 4
PYTHONPATH=src python scripts/run_phase3_chebi_captioning.py --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase3_chebi_captioning.py --encoder unimol_3d
```

## License

Released for academic research under the MIT License.
