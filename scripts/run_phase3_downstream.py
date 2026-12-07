"""Phase 3: Non-Destructive Augmentation, Downstream Fine-Tuning Gains, Randomized-SMILES
Robustness, and General NLP Preservation (Codex-Audited v2).

Fixes applied from Codex review:
1. Proper LoRA cleanup: `base_model = peft_obj.unload(); base_model.requires_grad_(False).eval()`
   in a try/finally block + fixed-prompt logit-identity assertion after every unload!
2. Matched LoRA capacity (`layers_to_transform=None`, rank=8) across `smiles_lora`, `layer0_lora`,
   and `molgraft_lora` so depth comparison isolates graft placement (plus `molgraft_upper_lora` as
   a separate ablation!).
3. Appends exact resolved `yes_id`/`no_id` tokens during classification training.
4. Strict anchored numeric grammar for regression parsing + EOS/truncation tracking + reports
   valid-only RMSE, parse coverage, imputed RMSE, AND train-mean baseline separately.
5. Fixed randomized-SMILES panel (`include_canonical_fallback=False`, 3 strictly distinct non-canonical
   spellings per eligible test molecule) evaluated on BOTH classification AND regression, comparing
   canonical vs randomized strictly on the identical eligible subset!
6. Shared unique-4-token ARC & subject-stratified MMLU scorer with exact label-list lookup.
7. Prefill-scoped BlockIntervention during regression greedy decoding (zero risk of decode-step leakage).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score, mean_absolute_error, root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.chemistry import enumerate_randomized_smiles
from molgraft.llm_hooks import (
    BlockIntervention,
    get_transformer_layers,
    READOUT_DELIMITER,
    SLOT_TOKENS_8,
)
from molgraft.models import SpanCrossAttentionGraft, DirectSupervisedMLP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16, resolve_yes_no_token_ids
from run_phase2_replacement_and_transfer import (
    encode_molecules_cached,
    collate_atom_batch,
    resolve_abcd_token_ids,
)


MNET_PROMPTS = {
    "bbbp": "Task: Blood-brain barrier penetration (BBBP). Can this molecule penetrate the blood-brain barrier?\nAnswer (Yes or No):",
    "bace": "Task: BACE-1 inhibition. Is this molecule an active inhibitor of human beta-secretase 1 (BACE-1)?\nAnswer (Yes or No):",
    "esol": "Task: Aqueous solubility (ESOL). Predict the log solubility in mol/L as a single decimal number (e.g., -2.35).\nPredicted value:",
    "lipo": "Task: Lipophilicity. Predict the octanol/water distribution coefficient (logD at pH 7.4) as a single decimal number (e.g., 1.85).\nPredicted value:",
    "qm9_mu": "Task: 3D Molecular Dipole Moment (QM9). Predict the dipole moment magnitude in Debye as a single decimal number (e.g., 2.45).\nPredicted value:",
    "qm9_gap_ev": "Task: HOMO-LUMO Energy Gap (QM9). Predict the HOMO-LUMO gap in eV as a single decimal number (e.g., 6.85).\nPredicted value:",
}

_STRICT_NUM_RE = re.compile(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?:\s|$|[,;])")


def parse_strict_numeric(text: str, hit_token_cap: bool) -> Optional[float]:
    """Strict anchored numeric grammar rejecting incomplete exponents or cap-truncated numbers."""
    s = text.strip()
    if not s:
        return None
    # Reject incomplete scientific notation like "-2e" or "1.3e-"
    if re.match(r"^[-+]?\d*\.?\d*[eE][-+]?$", s):
        return None
    m = _STRICT_NUM_RE.match(s)
    if not m:
        return None
    # If we hit the token cap and the entire string is still digits without whitespace/EOS, treat as truncated
    if hit_token_cap and m.end() == len(s):
        return None
    try:
        v = float(m.group(1))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def build_span_prompt_ids(
    tokenizer,
    smiles: str,
    task_instruction: str,
    answer_ids: Optional[List[int]] = None,
    k_readout: int = 0,
) -> Tuple[List[int], List[int], int]:
    """Build clean natural molecule prompt and return ALL token indices spanning the SMILES
    string so SpanCrossAttentionGraft enriches every atom token inside the Reading Window!"""
    prefix_text = "Molecule SMILES: "
    full_mol_text = prefix_text + smiles
    enc = tokenizer(full_mol_text, return_offsets_mapping=True, add_special_tokens=True)
    cur = list(enc["input_ids"])
    offsets = enc["offset_mapping"]
    pref_len = len(prefix_text)
    graft_positions = [ti for ti, (ts, te) in enumerate(offsets) if te > pref_len and te > ts]
    if not graft_positions:
        graft_positions = [len(cur) - 1]

    cur.extend(tokenizer.encode(f"\n{task_instruction}", add_special_tokens=False))
    prompt_len = len(cur)

    if answer_ids is not None:
        cur.extend(answer_ids)
        if tokenizer.eos_token_id is not None:
            cur.append(tokenizer.eos_token_id)

    return cur, graft_positions, prompt_len


def pad_positions(pos_list: List[List[int]], device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    max_k = max(len(p) for p in pos_list)
    B = len(pos_list)
    pos = torch.zeros((B, max_k), dtype=torch.long, device=device)
    vmask = torch.zeros((B, max_k), dtype=torch.bool, device=device)
    for i, p in enumerate(pos_list):
        pos[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
        vmask[i, : len(p)] = True
    return pos, vmask


def run_direct_encoder_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    task_type: str,
    device: str,
    seed: int = 42,
    epochs: int = 60,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    xtr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    xva = torch.tensor((X_va - mu) / sd, dtype=torch.float32, device=device)
    xte = torch.tensor((X_te - mu) / sd, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(-1)
    yva_np = np.asarray(y_va, dtype=np.float64)
    yte_np = np.asarray(y_te, dtype=np.float64)

    y_mean = float(np.mean(y_tr))
    y_std = float(max(np.std(y_tr), 1e-6)) if task_type == "regression" else 1.0
    val_has_both_classes = (len(set(yva_np.astype(int).tolist())) == 2) if task_type == "classification" else True

    mlp = DirectSupervisedMLP(d_in=X_tr.shape[1], d_out=1, hidden=256, dropout=0.15).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    best_val = -1e9 if (task_type == "classification" and val_has_both_classes) else 1e9
    best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    for _ in range(epochs):
        mlp.train()
        perm = torch.randperm(len(xtr), device=device)
        for st in range(0, len(xtr), 64):
            idx = perm[st : st + 64]
            pred = mlp(xtr[idx])
            loss = (
                F.binary_cross_entropy_with_logits(pred, ytr[idx])
                if task_type == "classification"
                else F.mse_loss(pred, (ytr[idx] - y_mean) / y_std)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            vp = mlp(xva).squeeze(-1)
            if task_type == "classification":
                if val_has_both_classes:
                    sc = float(roc_auc_score(yva_np, vp.cpu().numpy()))
                    if sc > best_val:
                        best_val = sc
                        best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
                else:
                    sc = float(F.binary_cross_entropy_with_logits(vp, torch.tensor(yva_np, dtype=torch.float32, device=device)).item())
                    if sc < best_val:
                        best_val = sc
                        best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
            else:
                vp_raw = vp.cpu().numpy() * y_std + y_mean
                sc = float(root_mean_squared_error(yva_np, vp_raw))
                if sc < best_val:
                    best_val = sc
                    best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        tp = mlp(xte).squeeze(-1).cpu().numpy()
    if task_type == "classification":
        return {"test_auroc": float(roc_auc_score(yte_np, tp))}
    tp_raw = tp * y_std + y_mean
    return {
        "test_rmse": float(root_mean_squared_error(yte_np, tp_raw)),
        "test_mae": float(mean_absolute_error(yte_np, tp_raw)),
        "train_mean_rmse": float(root_mean_squared_error(yte_np, np.full_like(yte_np, y_mean))),
    }


def build_fixed_randomized_panel(test_rows: List[Dict], n_spellings: int = 3, seed: int = 2027) -> Tuple[List[List[str]], List[bool]]:
    """Build ONE fixed non-canonical randomized SMILES panel (no canonical fallback, no repeats!)."""
    panel: List[List[str]] = []
    eligible: List[bool] = []
    for idx, r in enumerate(test_rows):
        sp = enumerate_randomized_smiles(r["smiles"], n=n_spellings, seed=seed + idx, include_canonical_fallback=False)
        uniq = list(dict.fromkeys(sp))
        ok = len(uniq) >= n_spellings
        eligible.append(ok)
        panel.append(uniq[:n_spellings] if ok else [])
    return panel, eligible


@torch.no_grad()
def eval_general_nlp_preservation(
    model,
    tokenizer,
    data_dir: Path,
    device: str,
    max_arc: int = 200,
    max_mmlu: int = 285,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate ARC-Challenge (exact label lookup) and subject-stratified MMLU (unique 4-token IDs)."""
    from datasets import load_from_disk
    letters = ["A", "B", "C", "D"]
    letter_ids = resolve_abcd_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id

    def score_mc(items: List[Tuple[str, int]]) -> float:
        if not items:
            return float("nan")
        correct = 0
        for st in range(0, len(items), 16):
            chunk = items[st : st + 16]
            seqs = [tokenizer.encode(p, add_special_tokens=True) for p, _ in chunk]
            lens = [len(s) for s in seqs]
            ml = max(lens)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                mask[i, : len(s)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            last_i = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            bi = torch.arange(len(seqs), device=device)
            lp = out.logits[bi, last_i, :][:, letter_ids].float().cpu().numpy()
            del out
            for p_hat, (_, g) in zip(np.argmax(lp, axis=1), chunk):
                correct += int(p_hat == g)
        return float(correct / len(items))

    res: Dict[str, float] = {}
    arc_p = data_dir / "general_nlp" / "arc_challenge"
    if arc_p.exists():
        ds = load_from_disk(str(arc_p))["test"]
        items = []
        for row in ds:
            tx = row["choices"]["text"]
            lbls = [str(x) for x in row["choices"]["label"]]
            ak = str(row["answerKey"])
            if len(tx) == 4 and ak in lbls:
                prompt = f"Question: {row['question']}\n" + "\n".join(f"{c}. {t}" for c, t in zip(letters, tx)) + "\nAnswer (A, B, C, or D):"
                items.append((prompt, lbls.index(ak)))
            if len(items) >= max_arc:
                break
        res["arc_challenge_acc"] = score_mc(items)
        res["arc_n"] = len(items)

    mmlu_p = data_dir / "general_nlp" / "mmlu"
    if mmlu_p.exists():
        ds = load_from_disk(str(mmlu_p))["test"]
        by_subj: Dict[str, List[int]] = {}
        for idx, row in enumerate(ds):
            if len(row["choices"]) == 4:
                by_subj.setdefault(row["subject"], []).append(idx)
        rng = random.Random(seed)
        per_subj = max(1, max_mmlu // max(len(by_subj), 1))
        items = []
        for subj in sorted(by_subj.keys()):
            pool = list(by_subj[subj])
            rng.shuffle(pool)
            for idx in pool[:per_subj]:
                row = ds[idx]
                prompt = f"Subject: {row['subject']}\nQuestion: {row['question']}\n" + "\n".join(f"{c}. {t}" for c, t in zip(letters, row["choices"])) + "\nAnswer (A, B, C, or D):"
                items.append((prompt, int(row["answer"])))
        res["mmlu_stratified_acc"] = score_mc(items)
        res["mmlu_n"] = len(items)
    return res


def train_and_eval_moleculenet_method(
    base_model,
    tokenizer,
    task_name: str,
    task_data: Dict,
    rand_panel: List[List[str]],
    rand_eligible: List[bool],
    cls_map: Dict[str, np.ndarray],
    atom_map: Dict[str, np.ndarray],
    d_mol: int,
    d_llm: int,
    method: str,
    mid_block: int,
    device: str,
    seed: int = 42,
    epochs: int = 5,
    lr_graft: float = 1e-3,
    lr_lora: float = 2e-4,
    batch_size: int = 8,
    eval_nlp_after: Optional[Path] = None,
) -> Tuple[Dict, object]:
    """Train & evaluate a single method, ALWAYS cleanly unloading LoRA and returning pristine base_model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    task_type = task_data["task_type"]
    instr = MNET_PROMPTS[task_name]
    yes_id, no_id = resolve_yes_no_token_ids(tokenizer)

    use_graft = method in ("layer0_frozen", "layer0_lora", "molgraft_frozen", "molgraft_lora", "molgraft_upper_lora")
    use_lora = method in ("smiles_lora", "layer0_lora", "molgraft_lora", "molgraft_upper_lora")
    inj_block = 0 if method.startswith("layer0") else mid_block

    model = base_model
    peft_wrapped = False
    graft = None
    try:
        if use_lora:
            n_layers = len(get_transformer_layers(base_model))
            # Matched full-depth LoRA for smiles_lora, layer0_lora, molgraft_lora; upper-only for molgraft_upper_lora!
            layers_to_transform = list(range(mid_block, n_layers)) if method == "molgraft_upper_lora" else None
            lcfg = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=layers_to_transform,
                bias="none", task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lcfg)
            peft_wrapped = True

        if use_graft:
            graft = SpanCrossAttentionGraft(d_mol=d_mol, d_llm=d_llm, d_attn=512, n_heads=8).to(device)

        def make_examples(rows: List[Dict], with_answer: bool, smiles_override: Optional[List[str]] = None):
            exs = []
            for idx, r in enumerate(rows):
                smi_vis = smiles_override[idx] if smiles_override is not None else r["smiles"]
                ans_ids = None
                if with_answer:
                    if task_type == "classification":
                        ans_ids = [yes_id if int(round(r["target"])) == 1 else no_id]
                    else:
                        ans_ids = tokenizer.encode(f" {r['target']:.2f}", add_special_tokens=False)
                ids, gpos, plen = build_span_prompt_ids(tokenizer, smi_vis, instr, answer_ids=ans_ids)
                exs.append({
                    "ids": ids, "gpos": gpos, "plen": plen,
                    "canon_smi": r["smiles"], "target": float(r["target"]), "scaffold": r.get("scaffold", ""),
                })
            return exs

        train_exs = make_examples(task_data["train"], with_answer=True)
        val_exs = make_examples(task_data["val"], with_answer=False)
        test_exs = make_examples(task_data["test"], with_answer=False)
        tr_mean = float(np.mean([e["target"] for e in train_exs]))

        pad_id = tokenizer.pad_token_id
        def run_forward_batch(batch: List[Dict], train_mode: bool):
            max_len = max(len(e["ids"]) for e in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
            for i, e in enumerate(batch):
                L = len(e["ids"])
                inp[i, :L] = torch.tensor(e["ids"], dtype=torch.long, device=device)
                mask[i, :L] = 1
                if train_mode:
                    labels[i, e["plen"] : L] = inp[i, e["plen"] : L]

            if graft is not None:
                pos_t, vmask_t = pad_positions([e["gpos"] for e in batch], device)
                cls_b = np.stack([cls_map[e["canon_smi"]] for e in batch], axis=0)
                atom_b = [atom_map[e["canon_smi"]] for e in batch]
                zc, za, zm = collate_atom_batch(cls_b, atom_b, list(range(len(batch))), device)
                with BlockIntervention(
                    model=model, block_idx=inj_block, boundary="input", mode="callable",
                    positions=pos_t, valid_mask=vmask_t,
                    transform_fn=lambda h: graft(h, zc, za, zm),
                ):
                    return model(input_ids=inp, attention_mask=mask, labels=labels if train_mode else None, use_cache=False)
            return model(input_ids=inp, attention_mask=mask, labels=labels if train_mode else None, use_cache=False)

        @torch.no_grad()
        def eval_split(exs: List[Dict]) -> Dict:
            model.eval()
            if graft is not None:
                graft.eval()
            y_true = np.array([e["target"] for e in exs], dtype=np.float64)

            if task_type == "classification":
                scores = []
                for st in range(0, len(exs), 16):
                    batch = exs[st : st + 16]
                    out = run_forward_batch(batch, train_mode=False)
                    lens = torch.tensor([len(e["ids"]) - 1 for e in batch], dtype=torch.long, device=device)
                    bi = torch.arange(len(batch), device=device)
                    lp = torch.log_softmax(out.logits[bi, lens, :].float(), dim=-1)
                    del out
                    scores.extend((lp[:, yes_id] - lp[:, no_id]).cpu().numpy().tolist())
                s_np = np.array(scores, dtype=np.float64)
                has_both = len(set(y_true.astype(int).tolist())) == 2
                auroc = float(roc_auc_score(y_true, s_np)) if has_both else float("nan")
                acc = float(np.mean((s_np > 0).astype(int) == y_true.astype(int)))
                ll = float(F.binary_cross_entropy_with_logits(torch.tensor(s_np), torch.tensor(y_true)).item())
                return {"auroc": auroc, "acc": acc, "logloss": ll, "preds": s_np.tolist()}
            else:
                preds, valid = [], []
                max_new = 12
                for e in exs:
                    inp = torch.tensor([e["ids"]], dtype=torch.long, device=device)
                    # Scope BlockIntervention strictly to prefill! Continuation uses KV cache only!
                    if graft is not None:
                        pos_t = torch.tensor([e["gpos"]], dtype=torch.long, device=device)
                        zc = torch.tensor(cls_map[e["canon_smi"]][None, :], dtype=torch.float32, device=device)
                        za = torch.tensor(atom_map[e["canon_smi"]][None, :, :], dtype=torch.float32, device=device)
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
                    hit_cap = True
                    for _ in range(max_new):
                        tid = int(nxt.item())
                        if tid == tokenizer.eos_token_id:
                            hit_cap = False
                            break
                        gen_ids.append(tid)
                        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    v = parse_strict_numeric(txt, hit_token_cap=hit_cap)
                    if v is not None:
                        preds.append(v)
                        valid.append(True)
                    else:
                        preds.append(tr_mean)
                        valid.append(False)
                p_np = np.array(preds, dtype=np.float64)
                v_np = np.array(valid, dtype=bool)
                return {
                    "rmse_valid_only": float(root_mean_squared_error(y_true[v_np], p_np[v_np])) if v_np.any() else float("nan"),
                    "mae_valid_only": float(mean_absolute_error(y_true[v_np], p_np[v_np])) if v_np.any() else float("nan"),
                    "parse_coverage": float(v_np.mean()),
                    "rmse_all_imputed": float(root_mean_squared_error(y_true, p_np)),
                    "train_mean_rmse": float(root_mean_squared_error(y_true, np.full_like(y_true, tr_mean))),
                    "preds": p_np.tolist(),
                    "valid": v_np.tolist(),
                }

        train_seconds = 0.0
        if method != "zero_shot":
            t0 = time.time()
            param_groups = []
            if graft is not None:
                param_groups.append({"params": list(graft.parameters()), "lr": lr_graft})
            if use_lora:
                param_groups.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_lora})
            opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)
            total_steps = max(1, epochs * math.ceil(len(train_exs) / batch_size))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

            val_has_both = (len(set(int(round(e["target"])) for e in val_exs)) == 2) if task_type == "classification" else True
            best_val = -1e9 if (task_type == "classification" and val_has_both) else 1e9
            best_graft_sd = {k: v.detach().cpu().clone() for k, v in graft.state_dict().items()} if graft is not None else None
            best_lora_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k} if use_lora else None

            for _ in range(epochs):
                model.train() if use_lora else model.eval()
                if graft is not None:
                    graft.train()
                perm = np.random.permutation(len(train_exs))
                for st in range(0, len(train_exs), batch_size):
                    batch = [train_exs[i] for i in perm[st : st + batch_size]]
                    out = run_forward_batch(batch, train_mode=True)
                    loss = out.loss
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], 1.0)
                    opt.step()
                    sched.step()
                    del out

                vres = eval_split(val_exs)
                if task_type == "classification":
                    cur = vres["auroc"] if val_has_both else vres["logloss"]
                    imp = (cur > best_val) if val_has_both else (cur < best_val)
                else:
                    cur = vres["rmse_all_imputed"]
                    imp = cur < best_val
                if imp:
                    best_val = cur
                    if graft is not None:
                        best_graft_sd = {k: v.detach().cpu().clone() for k, v in graft.state_dict().items()}
                    if use_lora:
                        best_lora_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

            if graft is not None and best_graft_sd is not None:
                graft.load_state_dict(best_graft_sd)
            if use_lora and best_lora_sd is not None:
                model.load_state_dict(best_lora_sd, strict=False)
            train_seconds = time.time() - t0

        test_res = eval_split(test_exs)
        gate_val = float(torch.tanh(graft.gate).item()) if graft is not None else 0.0

        # Randomized-SMILES Stress Test on the IDENTICAL eligible subset (both classification & regression!)
        elig_idxs = [i for i, ok in enumerate(rand_eligible) if ok]
        rand_res: Dict[str, float] = {"n_eligible": len(elig_idxs), "n_total": len(test_exs)}
        if elig_idxs:
            elig_rows = [task_data["test"][i] for i in elig_idxs]
            y_elig = np.array([r["target"] for r in elig_rows], dtype=np.float64)
            canon_preds_elig = np.array([test_res["preds"][i] for i in elig_idxs], dtype=np.float64)
            n_sp = len(rand_panel[elig_idxs[0]])

            if task_type == "classification":
                canon_auroc_elig = float(roc_auc_score(y_elig, canon_preds_elig)) if len(set(y_elig.astype(int).tolist())) == 2 else float("nan")
                r_aurocs, r_bins = [], []
                for s_i in range(n_sp):
                    ov = [rand_panel[i][s_i] for i in elig_idxs]
                    rr = eval_split(make_examples(elig_rows, with_answer=False, smiles_override=ov))
                    r_aurocs.append(rr["auroc"])
                    r_bins.append(np.array(rr["preds"]) > 0)
                p_stack = np.stack(r_bins, axis=0)
                rand_res.update({
                    "canon_auroc_on_eligible": canon_auroc_elig,
                    "rand_auroc_mean": float(np.mean(r_aurocs)),
                    "rand_auroc_std": float(np.std(r_aurocs)),
                    "canon_minus_rand_drop": float(canon_auroc_elig - np.mean(r_aurocs)),
                    "spelling_consistency": float(np.mean(np.all(p_stack == p_stack[0:1], axis=0))),
                })
            else:
                canon_rmse_elig = float(root_mean_squared_error(y_elig, canon_preds_elig))
                r_rmses, r_covs, r_preds = [], [], []
                for s_i in range(n_sp):
                    ov = [rand_panel[i][s_i] for i in elig_idxs]
                    rr = eval_split(make_examples(elig_rows, with_answer=False, smiles_override=ov))
                    r_rmses.append(rr["rmse_all_imputed"])
                    r_covs.append(rr["parse_coverage"])
                    r_preds.append(np.array(rr["preds"], dtype=np.float64))
                p_stack = np.stack(r_preds, axis=0)
                rand_res.update({
                    "canon_rmse_on_eligible": canon_rmse_elig,
                    "rand_rmse_mean": float(np.mean(r_rmses)),
                    "rand_rmse_std": float(np.std(r_rmses)),
                    "rand_parse_coverage_mean": float(np.mean(r_covs)),
                    "within_molecule_pred_std": float(np.mean(np.std(p_stack, axis=0))),
                })

        nlp_retention = {}
        if eval_nlp_after is not None:
            nlp_retention = eval_general_nlp_preservation(model, tokenizer, eval_nlp_after, device)

        summary = {
            "method": method,
            "task": task_name,
            "seed": seed,
            "train_seconds": train_seconds,
            "learned_tanh_gate": gate_val,
            "n_trainable_params": (
                (sum(p.numel() for p in graft.parameters()) if graft is not None else 0)
                + (sum(p.numel() for p in model.parameters() if p.requires_grad) if use_lora else 0)
            ),
            "test_metrics": {k: v for k, v in test_res.items() if k not in ("preds", "valid")},
            "randomized_smiles_stress": rand_res,
            "general_nlp_inactive_graft": nlp_retention,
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
    ap.add_argument("--tasks", type=str, default="bbbp,bace,esol,lipo")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--nlp-all-seeds", action="store_true")
    ap.add_argument("--out-name", type=str, default="phase3_moleculenet_results.json")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / f"{args.model}_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / args.out_name

    with open(data_dir / "registry" / "moleculenet_splits.json") as f:
        mnet = json.load(f)
    qm9_csv = data_dir / "qm9" / "qm9.csv"
    if qm9_csv.exists():
        from run_phase1c_bottleneck_probing import build_qm9_subset
        mnet.update(build_qm9_subset(qm9_csv, n_total=2000, seed=42))
    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)

    if args.model == p1b["source_model"]:
        best_blk = int(p1b["source_best_val_causal_layer"])
    else:
        best_blk = int(p1b["targets"][args.model]["best_val_causal_layer"])
    print(f"=== Phase 3 Downstream [{args.model} + {args.encoder}] mid_block={best_blk} ===", flush=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [
        "zero_shot",
        "smiles_lora",
        "layer0_frozen",
        "layer0_lora",
        "molgraft_frozen",
        "molgraft_lora",
        "molgraft_upper_lora",
    ]
    if out_file.exists():
        try:
            with open(out_file) as f:
                existing = json.load(f)
            if all(t in existing.get("llm_methods", {}) and len(existing["llm_methods"][t]) == len(methods) for t in tasks):
                print(f"[SKIP] {out_file} already contains all requested tasks {tasks}!", flush=True)
                return
        except Exception:
            pass

    all_smis = sorted({r["smiles"] for t in tasks for sp in ("train", "val", "test") for r in mnet[t][sp]})
    cls_arr, atom_list, d_mol = encode_molecules_cached(
        args.encoder, all_smis, Path(args.out_dir) / "enc_caches" / f"{args.encoder}_{args.model}_{len(all_smis)}_fp32.npz", args.device,
        strict_atom_order=False,
    )
    cls_map = {s: cls_arr[i] for i, s in enumerate(all_smis)}
    atom_map = {s: atom_list[i] for i, s in enumerate(all_smis)}

    results = {
        "model": args.model,
        "encoder": args.encoder,
        "mid_block": best_blk,
        "direct_encoder_mlp": {},
        "llm_methods": {},
        "general_nlp_base": {},
    }

    for t in tasks:
        td = mnet[t]
        X_tr = np.stack([cls_map[r["smiles"]] for r in td["train"]])
        y_tr = np.array([r["target"] for r in td["train"]])
        X_va = np.stack([cls_map[r["smiles"]] for r in td["val"]])
        y_va = np.array([r["target"] for r in td["val"]])
        X_te = np.stack([cls_map[r["smiles"]] for r in td["test"]])
        y_te = np.array([r["target"] for r in td["test"]])
        results["direct_encoder_mlp"][t] = [
            run_direct_encoder_mlp(X_tr, y_tr, X_va, y_va, X_te, y_te, td["task_type"], args.device, seed=s)
            for s in seeds
        ]
        print(f"  [Direct MLP {args.encoder} / {t}] {results['direct_encoder_mlp'][t]}", flush=True)

    cfg = LLM_REGISTRY[args.model]
    base_model, tok = load_llm_bf16(cfg["path"], args.device)
    d_llm = int(cfg["hidden_size"])

    # Cache fixed-prompt logits BEFORE any LoRA wrap to verify bit-exact unload after every run!
    canary_inp = torch.tensor([tok.encode("Molecule SMILES: CCO\nQuestion: Does this contain oxygen?", add_special_tokens=True)], device=args.device)
    with torch.no_grad():
        canary_logits_ref = base_model(input_ids=canary_inp, use_cache=False).logits[:, -1, :].float().cpu()

    results["general_nlp_base"] = eval_general_nlp_preservation(base_model, tok, data_dir, args.device)
    print(f"  [General NLP Base {args.model}] {results['general_nlp_base']}", flush=True)

    methods = [
        "zero_shot",
        "smiles_lora",
        "layer0_frozen",
        "layer0_lora",
        "molgraft_frozen",
        "molgraft_lora",
        "molgraft_upper_lora",
    ]
    for t in tasks:
        rand_panel, rand_elig = build_fixed_randomized_panel(mnet[t]["test"], n_spellings=3, seed=2027)
        results["llm_methods"][t] = {}
        for m in methods:
            m_seeds = [seeds[0]] if m == "zero_shot" else seeds
            runs = []
            for s in m_seeds:
                do_nlp = data_dir if (t == "bace" and (args.nlp_all_seeds or s == seeds[0]) and m != "zero_shot") else None
                res_s, base_model = train_and_eval_moleculenet_method(
                    base_model, tok, t, mnet[t], rand_panel, rand_elig, cls_map, atom_map, d_mol, d_llm,
                    method=m, mid_block=best_blk, device=args.device, seed=s, epochs=args.epochs, eval_nlp_after=do_nlp,
                )
                # Verify pristine base_model unload!
                with torch.no_grad():
                    canary_now = base_model(input_ids=canary_inp, use_cache=False).logits[:, -1, :].float().cpu()
                max_drift = float((canary_now - canary_logits_ref).abs().max().item())
                assert max_drift < 1e-4, f"Base model contaminated after {m} unload! drift={max_drift}"
                runs.append(res_s)
                print(
                    f"  [{t} | {m} | s={s}] test={res_s['test_metrics']} rand={res_s['randomized_smiles_stress']} "
                    f"gate={res_s['learned_tanh_gate']:.3f} nlp={res_s['general_nlp_inactive_graft']}",
                    flush=True,
                )
            results["llm_methods"][t][m] = runs
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nPHASE3_MOLECULENET_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
