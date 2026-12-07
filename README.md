# MolGraft: Effective Injection Windows for Transferable 2D and 3D Molecular Interfaces in Frozen LLMs

Official code, verified experimental artifacts, and LaTeX source for **MolGraft** (*"MolGraft: Effective Injection Windows for Transferable 2D and 3D Molecular Interfaces in Frozen LLMs"*).

## Overview

Multimodal molecular LLMs typically attach 2D/3D structure encoders at the input embedding layer (**Layer 0**). We ask a prior mechanistic question: **at what depth and granularity can a frozen LLM actually use injected molecular states, and why does late-layer injection fail?**

Across four open-weight LLMs from three families (**Qwen3-8B**, **Qwen2.5-7B**, **Gemma-3-12B**, **Llama-3.1-8B**) and three molecular encoders (**1D MoLFormer-XL**, **2D MoleculeSTM**, **3D Uni-Mol**), we establish three findings:

1. **Cross-Token Routing Phase Transition & Early Injection Window**:
   - After residualizing 13 surface covariates, distinct LLM families share aligned early-layer heavy-atom geometry (`0.765–0.937` canonical residualized CKA; `0.665–0.827` cross-spelling).
   - Minimal-edit activation patching reveals a sharp dissociation between representational similarity and causal usability: per-atom molecule-span injection peaks in an early-mid injection window (`0–23%` depth) and hits `0.0%` by `50–68%` depth, while frozen pooled slots collapse on Qwen3 (`<= 2.7%` vs. `46.0%` per-atom).
   - On Qwen3-8B, paired **real-SMILES molecule-span ablation** and **post-molecule suffix patching** explain this collapse as a sharp **cross-token routing phase transition** between `L=12` (33% depth) and `L=18` (50% depth): molecule-span injection drops `38.6% -> 0.0%`, while real-SMILES ablation (`0.0% -> 46.8%`, `55.1%` at `L=24`) and suffix patching (`0.0% -> 46.0%`, `55.1%` at `L=24`) rise in an X-shaped crossover.
2. **MolGraft Zero-SMILES Replacement & Zero-Backprop Cross-Family Transfer**:
   - Grafting per-atom 2D/3D features directly into a model's validation-selected injection layer $L^*$ lets **100% frozen Qwen3-8B** match native hidden-state reinjection in 3D (`47.3%` vs. `46.0%`, `102.9%` of native) using neutral placeholders alone.
   - A closed-form regularized affine bridge $T_{A \to B}$ fitted to paired anchor-atom states ports each encoder's frozen source projector across LLM families with **zero target backpropagation**, winning **24/24** cells (**16/16** cross-family) against all five controls (`119/120` significant under pooled BH-FDR $q<0.05$; `60/60` 3D and `58/60` 2D under per-encoder Holm–Bonferroni) and **96/96** positive margins (**95/96** strictly positive 95% CIs; **63/64** cross-family) on strictly disjoint unseen anchor slices (`overlap = 0`).
   - On `Qwen3@L8 -> Llama-3.1@L4` (3D), centered unscaled orthogonal Procrustes collapses (`14.6–17.0%`, val $R^2 \approx -335$), whereas MolGraft reaches `33.0%` with just $N=50$ anchors (`35.1%` at $N=1{,}000$), outperforming a full 5,000-molecule target-trained projector on `Llama-3.1@L4` (`28.2%`, `+4.8` to `+6.9 pp`).
3. **Non-Destructive Downstream Integration**:
   - A dedicated 6-depth downstream sweep ($L \in \{0,4,8,12,18,27\}$, 3 seeds) on frozen `Qwen3-8B + 3D Uni-Mol` shows that $L^*=8$ achieves the highest observed BACE AUROC (`84.3 ± 0.7%`) and 2-task BACE/BBBP mean (`87.1 ± 0.3%`) with the smallest variance.
   - Across 15 multi-encoder and cross-family configurations, residual SMILES-span cross-attention with a zero-initialized gate at $L^*$ beats matched Layer-0 placement in **14/15** frozen settings (with exact `0.00 ± 0.00 pp` 3-seed inactive ARC/MMLU drift on both Qwen3 and Llama-3.1) and **14/15** LoRA settings, and boosts frozen **ChEBI-20** captioning BLEU-4 by **+68%** (2D) and **+34%** (3D).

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
│   ├── run_phase1_causal.py    # Phase 1B: minimal-edit depth curves, pooling collapse, Gate-2 bridges
│   ├── run_phase1a_matched_null_and_atom_geo.py  # Size-binned matched nulls & atom-mean geometry
│   ├── run_phase1c_bottleneck_probing.py         # Phase 1C: frozen linear/MLP complementarity probes
│   ├── run_phase2_atom_transfer.py               # Phase 2: source projector & 24-cell cross-model transfer
│   ├── verify_disjoint_anchors.py                # Strict unseen-slice disjoint anchor verification (overlap=0)
│   ├── run_unimol_3d_coord_ablation.py           # Controlled fixed-Uni-Mol 3D vs 2D-flat vs 3D-noisy ablation
│   ├── run_reviewer_controls.py                  # Routing controls (ablation/suffix), Procrustes & 5k target upper bound
│   ├── run_phase3_downstream.py                  # Phase 3: MoleculeNet & QM9 (frozen/LoRA) + ARC/MMLU audit
│   ├── run_phase3_depth_sweep.py                 # Phase 3: 6-depth downstream sweep on frozen Qwen3-8B + 3D Uni-Mol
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
PYTHONPATH=src python scripts/build_registry.py --data-dir data

# 1. Phase 1: Geometry, causal injection-window patching, matched nulls, and complementarity probes
PYTHONPATH=src python scripts/run_phase1_anatomy.py --data-dir data --out-dir results/phase1
PYTHONPATH=src python scripts/run_phase1_causal.py --data-dir data --out-dir results/phase1
PYTHONPATH=src python scripts/run_phase1a_matched_null_and_atom_geo.py --data-dir data --phase1-dir results/phase1
PYTHONPATH=src python scripts/run_phase1c_bottleneck_probing.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase1 --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase1c_bottleneck_probing.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase1 --encoder unimol_3d

# 2. Phase 2: Frozen zero-SMILES replacement, 24-cell transfer, disjoint anchors, 3D coord ablation & routing/bridge controls
PYTHONPATH=src python scripts/run_phase2_atom_transfer.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase2/moleculestm_2d --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase2_atom_transfer.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase2/unimol_3d --encoder unimol_3d
PYTHONPATH=src python scripts/verify_disjoint_anchors.py --data-dir data --phase1-dir results/phase1 --phase2-dir results/phase2/moleculestm_2d --encoder moleculestm_2d
PYTHONPATH=src python scripts/verify_disjoint_anchors.py --data-dir data --phase1-dir results/phase1 --phase2-dir results/phase2/unimol_3d --encoder unimol_3d
PYTHONPATH=src python scripts/run_unimol_3d_coord_ablation.py --data-dir data --phase1-dir results/phase1 --phase2-dir results/phase2/unimol_3d --out-file results/phase2/unimol_3d/unimol_3d_coord_ablation_results.json
PYTHONPATH=src python scripts/run_reviewer_controls.py --data-dir data --phase1-dir results/phase1 --phase2-dir results/phase2/unimol_3d --out-file results/phase2/reviewer_controls_results.json

# 3. Phase 3: Multi-encoder, cross-family downstream benchmarks, 6-depth sweep & ChEBI-20 captioning
PYTHONPATH=src python scripts/run_phase3_downstream.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3/qwen3_8b_moleculestm_2d --model qwen3_8b --encoder moleculestm_2d --tasks bbbp,bace,esol,lipo --epochs 4 --nlp-all-seeds
PYTHONPATH=src python scripts/run_phase3_downstream.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3/qwen3_8b_moleculestm_2d --model qwen3_8b --encoder moleculestm_2d --tasks qm9_mu,qm9_gap_ev --epochs 4 --out-name phase3_qm9_results.json
PYTHONPATH=src python scripts/run_phase3_downstream.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3/qwen3_8b_unimol_3d --model qwen3_8b --encoder unimol_3d --tasks bbbp,bace,esol,lipo --epochs 4 --nlp-all-seeds
PYTHONPATH=src python scripts/run_phase3_downstream.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3/qwen3_8b_unimol_3d --model qwen3_8b --encoder unimol_3d --tasks qm9_mu,qm9_gap_ev --epochs 4 --out-name phase3_qm9_results.json
PYTHONPATH=src python scripts/run_phase3_downstream.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3/llama31_8b_unimol_3d --model llama31_8b --encoder unimol_3d --tasks bbbp,bace,esol --epochs 4 --nlp-all-seeds
PYTHONPATH=src python scripts/run_phase3_depth_sweep.py --data-dir data --out-dir results/phase3/qwen3_8b_unimol_3d --model qwen3_8b --encoder unimol_3d --tasks bace,bbbp --depths 0,4,8,12,18,27 --epochs 4 --skip-rand
PYTHONPATH=src python scripts/run_phase3_chebi_captioning.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3 --model qwen3_8b --encoder moleculestm_2d
PYTHONPATH=src python scripts/run_phase3_chebi_captioning.py --data-dir data --phase1-dir results/phase1 --out-dir results/phase3 --model qwen3_8b --encoder unimol_3d
```

## License

Released for academic research under the MIT License.
