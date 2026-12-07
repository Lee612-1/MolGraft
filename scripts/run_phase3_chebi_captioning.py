"""Phase 3B: Language-Native Molecule Captioning on ChEBI-20 (Official & Scaffold-Audited Holdout).

Compares under matched training budgets:
- Base LLM (Zero-Shot SMILES)
- SMILES-only LoRA
- Layer-0 Span Graft + Frozen LLM / + LoRA
- MolGraft-Frozen (Mid-Layer SpanCrossAttentionGraft, LLM 100% frozen!)
- MolGraft-LoRA (Mid-Layer SpanCrossAttentionGraft + matched LoRA)

Reports:
- Standard NLG metrics: BLEU-2, BLEU-4, ROUGE-1, ROUGE-2, ROUGE-L, METEOR
- Graph-verifiable chemical fact precision & F1 (checking generated functional-group /
  element mentions against exact RDKit ground truth!)
- Wrong-molecule graft counterfactual drop (verifying the model actually reads the
  injected molecular representation rather than ignoring it!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.chemistry import evaluate_structural_properties
from molgraft.llm_hooks import BlockIntervention
from molgraft.models import SpanCrossAttentionGraft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16
from run_phase2_replacement_and_transfer import encode_molecules_cached, collate_atom_batch
from run_phase3_downstream import build_span_prompt_ids, pad_positions


CAPTION_INSTR = "Describe this chemical compound concisely, including its chemical class, ring systems, and key functional groups.\nDescription:"

# Lexical patterns for graph-verifiable chemical facts in generated captions
FACT_LEXICON = {
    "has_halogen": r"\b(fluoro|chloro|bromo|iodo|fluorine|chlorine|bromine|iodine|halogen|halide|trichloro|dichloro|difluoro|trifluoro)\w*",
    "has_hydroxyl": r"\b(hydroxyl|hydroxy|alcohol|phenol|diol|triol|polyol)\w*",
    "has_carboxyl": r"\b(carboxylic acid|carboxyl|carboxylate|monocarboxylic|dicarboxylic|amino acid)\w*",
    "has_amide": r"\b(amide|carboxamide|lactam|peptide|acetamid|benzamid)\w*",
    "has_nitro": r"\b(nitro|dinitro|trinitro)\b",
    "has_sulfur": r"\b(sulfur|thio|thiol|sulfon|sulfin|sulfide|sulfate|mercapto|thiophene|thiazole)\w*",
    "has_nitrogen": r"\b(nitrogen|amine|amino|amide|nitro|nitrile|pyridine|pyrimidine|pyrrole|indole|imidazole|triazole|aza)\w*",
    "has_aromatic_ring": r"\b(aromatic|benzene|phenyl|benzyl|benzoate|phenol|aniline|naphthal|pyridine|indole|furan|thiophene|aryl)\w*",
}


def score_graph_verifiable_facts(smiles_list: List[str], captions: List[str]) -> Dict[str, float]:
    """Check precision & recall of explicitly mentioned verifiable chemical properties against RDKit."""
    tp, fp, fn = 0, 0, 0
    per_prop = {k: {"tp": 0, "fp": 0, "fn": 0} for k in FACT_LEXICON}
    for smi, cap in zip(smiles_list, captions):
        props = evaluate_structural_properties(smi)
        low = cap.lower()
        for k, pat in FACT_LEXICON.items():
            mentioned = bool(re.search(pat, low))
            gold = bool(props[k])
            if mentioned and gold:
                tp += 1
                per_prop[k]["tp"] += 1
            elif mentioned and not gold:
                fp += 1
                per_prop[k]["fp"] += 1
            elif (not mentioned) and gold:
                fn += 1
                per_prop[k]["fn"] += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "micro_fact_precision": float(prec),
        "micro_fact_recall": float(rec),
        "micro_fact_f1": float(f1),
        "total_mentions": int(tp + fp),
        "true_mentions": int(tp),
        "hallucinated_mentions": int(fp),
    }


def compute_nlg_metrics(refs: List[str], hyps: List[str]) -> Dict[str, Optional[float]]:
    smooth = SmoothingFunction().method1
    ref_toks = [[r.lower().split()] for r in refs]
    hyp_toks = [h.lower().split() for h in hyps]
    bleu2 = float(corpus_bleu(ref_toks, hyp_toks, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth))
    bleu4 = float(corpus_bleu(ref_toks, hyp_toks, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))

    rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for r, h in zip(refs, hyps):
        sc = rs.score(r, h)
        r1.append(sc["rouge1"].fmeasure)
        r2.append(sc["rouge2"].fmeasure)
        rl.append(sc["rougeL"].fmeasure)

    # Try METEOR (gracefully fallback to None if wordnet corpus unavailable offline)
    meteor_val: Optional[float] = None
    try:
        m_scores = [meteor_score([r.lower().split()], h.lower().split()) for r, h in zip(refs, hyps)]
        meteor_val = float(np.mean(m_scores))
    except Exception:
        pass

    return {
        "bleu2": bleu2,
        "bleu4": bleu4,
        "rouge1": float(np.mean(r1)),
        "rouge2": float(np.mean(r2)),
        "rougeL": float(np.mean(rl)),
        "meteor": meteor_val,
    }


def train_and_eval_chebi(
    base_model,
    tokenizer,
    train_rows: List[Dict],
    val_rows: List[Dict],
    test_rows: List[Dict],
    cls_map: Dict[str, np.ndarray],
    atom_map: Dict[str, np.ndarray],
    d_mol: int,
    d_llm: int,
    method: str,
    mid_block: int,
    device: str,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_new_tokens: int = 64,
    seed: int = 42,
) -> Tuple[Dict, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_graft = method in ("layer0_frozen", "layer0_lora", "molgraft_frozen", "molgraft_lora")
    use_lora = method in ("smiles_lora", "layer0_lora", "molgraft_lora")
    inj_block = 0 if method.startswith("layer0") else mid_block

    model = base_model
    peft_wrapped = False
    graft = None
    try:
        if use_lora:
            lcfg = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                bias="none", task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lcfg)
            peft_wrapped = True
        if use_graft:
            graft = SpanCrossAttentionGraft(d_mol=d_mol, d_llm=d_llm, d_attn=512, n_heads=8).to(device)

        def make_exs(rows: List[Dict], with_ans: bool):
            out = []
            eos_id = tokenizer.eos_token_id
            for r in rows:
                if with_ans:
                    ans_ids = tokenizer.encode(" " + r["description"], add_special_tokens=False)[:95]
                    if eos_id is not None:
                        ans_ids = ans_ids + [int(eos_id)]
                else:
                    ans_ids = None
                ids, gpos, plen = build_span_prompt_ids(tokenizer, r["smiles"], CAPTION_INSTR, answer_ids=ans_ids)
                out.append({"ids": ids, "gpos": gpos, "plen": plen, "smiles": r["smiles"], "desc": r["description"]})
            return out

        tr_exs = make_exs(train_rows, True)
        va_exs = make_exs(val_rows, True)
        te_exs = make_exs(test_rows, False)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        def fwd_batch(batch: List[Dict], swap_smiles: Optional[List[str]] = None):
            ml = max(len(e["ids"]) for e in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
            labels = torch.full((len(batch), ml), -100, dtype=torch.long, device=device)
            for i, e in enumerate(batch):
                L = len(e["ids"])
                inp[i, :L] = torch.tensor(e["ids"], dtype=torch.long, device=device)
                mask[i, :L] = 1
                labels[i, e["plen"] : L] = inp[i, e["plen"] : L]
            if graft is not None:
                pos_t, vm_t = pad_positions([e["gpos"] for e in batch], device)
                keys = swap_smiles if swap_smiles is not None else [e["smiles"] for e in batch]
                cls_b = np.stack([cls_map[k] for k in keys], axis=0)
                atom_b = [atom_map[k] for k in keys]
                zc, za, zm = collate_atom_batch(cls_b, atom_b, list(range(len(batch))), device)
                with BlockIntervention(
                    model=model, block_idx=inj_block, boundary="input", mode="callable",
                    positions=pos_t, valid_mask=vm_t, transform_fn=lambda h: graft(h, zc, za, zm),
                ):
                    return model(input_ids=inp, attention_mask=mask, labels=labels, use_cache=False)
            return model(input_ids=inp, attention_mask=mask, labels=labels, use_cache=False)

        train_sec = 0.0
        if method != "zero_shot":
            t0 = time.time()
            pg = []
            if graft is not None:
                pg.append({"params": list(graft.parameters()), "lr": 1e-3})
            if use_lora:
                pg.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-4})
            opt = torch.optim.AdamW(pg, weight_decay=1e-2)
            steps = max(1, epochs * math.ceil(math.ceil(len(tr_exs) / batch_size) / grad_accum))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

            for _ in range(epochs):
                model.train() if use_lora else model.eval()
                if graft is not None:
                    graft.train()
                perm = np.random.permutation(len(tr_exs))
                opt.zero_grad()
                micro = 0
                for st in range(0, len(tr_exs), batch_size):
                    batch = [tr_exs[i] for i in perm[st : st + batch_size]]
                    out = fwd_batch(batch)
                    (out.loss / grad_accum).backward()
                    del out
                    micro += 1
                    if micro % grad_accum == 0 or (st + batch_size) >= len(tr_exs):
                        torch.nn.utils.clip_grad_norm_([p for g in pg for p in g["params"]], 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad()
            train_sec = time.time() - t0

        # Evaluate teacher-forced test NLL (normal vs swapped molecular rep counterfactual!)
        model.eval()
        if graft is not None:
            graft.eval()
        te_tf_exs = make_exs(test_rows, True)
        nlls, nlls_swap = [], []
        with torch.no_grad():
            for st in range(0, len(te_tf_exs), 4):
                batch = te_tf_exs[st : st + 4]
                nlls.append(float(fwd_batch(batch).loss.item()))
                if graft is not None:
                    # Cyclic shift to wrong molecule representation!
                    swapped = [te_tf_exs[(st + i + len(te_tf_exs) // 2) % len(te_tf_exs)]["smiles"] for i in range(len(batch))]
                    nlls_swap.append(float(fwd_batch(batch, swap_smiles=swapped).loss.item()))

        # Autoregressive greedy generation (prefill-scoped BlockIntervention, KV-cache safe!)
        hyps = []
        with torch.no_grad():
            for e in te_exs:
                inp = torch.tensor([e["ids"]], dtype=torch.long, device=device)
                if graft is not None:
                    pos_t = torch.tensor([e["gpos"]], dtype=torch.long, device=device)
                    zc = torch.tensor(cls_map[e["smiles"]][None, :], dtype=torch.float32, device=device)
                    za = torch.tensor(atom_map[e["smiles"]][None, :, :], dtype=torch.float32, device=device)
                    zm = torch.ones((1, za.size(1)), dtype=torch.bool, device=device)
                    with BlockIntervention(
                        model=model, block_idx=inj_block, boundary="input", mode="callable",
                        positions=pos_t, transform_fn=lambda h: graft(h, zc, za, zm),
                    ):
                        out = model(input_ids=inp, use_cache=True)
                else:
                    out = model(input_ids=inp, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids = []
                for _ in range(max_new_tokens):
                    tid = int(nxt.item())
                    if tid == tokenizer.eos_token_id:
                        break
                    gen_ids.append(tid)
                    out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                hyps.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

        refs = [r["description"] for r in test_rows]
        smis = [r["smiles"] for r in test_rows]
        nlg = compute_nlg_metrics(refs, hyps)
        facts = score_graph_verifiable_facts(smis, hyps)
        summary = {
            "method": method,
            "train_seconds": train_sec,
            "learned_tanh_gate": float(torch.tanh(graft.gate).item()) if graft is not None else 0.0,
            "test_nll": float(np.mean(nlls)),
            "test_nll_wrong_rep": float(np.mean(nlls_swap)) if nlls_swap else None,
            "nll_wrong_minus_true": float(np.mean(nlls_swap) - np.mean(nlls)) if nlls_swap else None,
            "nlg_metrics": nlg,
            "graph_verifiable_facts": facts,
            "sample_outputs": [{"smiles": smis[i], "ref": refs[i], "hyp": hyps[i]} for i in range(min(5, len(hyps)))],
        }
    finally:
        if peft_wrapped:
            base_model = model.unload()
            base_model.requires_grad_(False).eval()
            del model
        if graft is not None:
            del graft
        gc.collect()
        torch.cuda.empty_cache()

    return summary, base_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model", type=str, default="qwen3_8b")
    ap.add_argument("--encoder", type=str, default="moleculestm_2d", choices=["moleculestm_2d", "unimol_3d"])
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-test-audited", type=int, default=250)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / f"chebi_{args.model}_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase3b_chebi_captioning_results.json"

    with open(data_dir / "registry" / "chebi20_splits.json") as f:
        chebi = json.load(f)
    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)

    best_blk = (
        int(p1b["source_best_val_causal_layer"])
        if args.model == p1b["source_model"]
        else int(p1b["targets"][args.model]["best_val_causal_layer"])
    )

    rng = np.random.default_rng(args.seed)
    tr_all = chebi["train"]
    tr_idx = rng.choice(len(tr_all), size=min(args.n_train, len(tr_all)), replace=False)
    train_rows = [tr_all[i] for i in sorted(tr_idx)]
    val_rows = chebi["validation"][:200]
    test_rows = chebi["test_audited"][: args.n_test_audited]

    all_smis = sorted({r["smiles"] for r in train_rows + val_rows + test_rows})
    cls_arr, atom_list, d_mol = encode_molecules_cached(
        args.encoder, all_smis, Path(args.out_dir) / "enc_caches" / f"{args.encoder}_chebi_fp32.npz", args.device,
        strict_atom_order=False,
    )
    cls_map = {s: cls_arr[i] for i, s in enumerate(all_smis)}
    atom_map = {s: atom_list[i] for i, s in enumerate(all_smis)}

    cfg = LLM_REGISTRY[args.model]
    base_model, tok = load_llm_bf16(cfg["path"], args.device)
    d_llm = int(cfg["hidden_size"])

    results = {
        "model": args.model,
        "encoder": args.encoder,
        "mid_block": best_blk,
        "n_train": len(train_rows),
        "n_test_audited": len(test_rows),
        "methods": {},
    }
    for m in ["zero_shot", "smiles_lora", "layer0_frozen", "layer0_lora", "molgraft_frozen", "molgraft_lora"]:
        print(f"\n=== ChEBI-20 Captioning [{args.model}+{args.encoder}] method={m} ===", flush=True)
        res_m, base_model = train_and_eval_chebi(
            base_model, tok, train_rows, val_rows, test_rows, cls_map, atom_map,
            d_mol, d_llm, method=m, mid_block=best_blk, device=args.device, epochs=args.epochs, seed=args.seed,
        )
        results["methods"][m] = res_m
        print(
            f"  [{m}] BLEU-4={res_m['nlg_metrics']['bleu4']:.4f} ROUGE-L={res_m['nlg_metrics']['rougeL']:.4f} "
            f"FactPrec={res_m['graph_verifiable_facts']['micro_fact_precision']:.3f} "
            f"NLL={res_m['test_nll']:.3f} (wrong_delta={res_m['nll_wrong_minus_true']})",
            flush=True,
        )
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2, allow_nan=False)

    print(f"\nPHASE3B_CHEBI_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
