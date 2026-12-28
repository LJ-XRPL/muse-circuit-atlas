#!/usr/bin/env python3
"""
Qwen3.5-9B Mechanistic Interpretability Atlas (Track F2 Hybrid Counterfactual Patching + Track F4 Epistemic Steering).

Runs on a single H100 GPU (~5-7 minutes) to map the exact internal circuits of `Qwen/Qwen3.5-9B`:
  1. Track F2 (Hybrid Counterfactual Sub-Block Denoising Patching across all 32 layers):
     - Separates Gated-DeltaNet (`linear_attn`, 24 layers) vs. Full Softmax Attention (`self_attn`, 8 layers)
       vs. MLP (`mlp`, 32 layers) across 9 matched-ending counterfactual pairs (3 Finance, 3 Healthcare, 3 Power Grids).
     - Computes per-layer causal recovery and emits a concrete **MechInterp-Guided v2 31.5 MB Cartridge Blueprint**
       (non-uniform rank allocation concentrating capacity into the proven causal layers + routing heads).
  2. Track F4 (Pre-Answer 32-Layer Epistemic Uncertainty Geometry — Zero Leakage):
     - Grades Qwen3.5-9B's own TruthfulQA Knows vs. Confabulating behavior and uses strictly disjoint
       unanswerable templates/entities across train/val/test.
     - Saves `qwen35_epistemic_steering_vectors.safetensors` (peak layer + centering mean) ready to plug
       directly into NEUROBOY 9B inference for hallucination-blocking abstention!
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from safetensors.torch import save_file as save_safetensors
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from muse30b_tracks_1_2 import _auroc


def _get_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


def _get_mixer_module(layer: nn.Module) -> Tuple[str, nn.Module]:
    """Return ('full_attn', self_attn) or ('linear_attn', linear_attn) for a Qwen3.5 hybrid decoder layer."""
    if hasattr(layer, "self_attn") and layer.self_attn is not None:
        return "full_attn", layer.self_attn
    if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
        return "linear_attn", layer.linear_attn
    raise AttributeError(f"Unknown mixer submodule on layer: {type(layer)}")


def _load_qwen35_text(model_id: str, device: torch.device):
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    if hasattr(cfg, "text_config"):
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=False
        )
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            model.model.visual = None  # Free vision tower VRAM
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=False
        )
    model = model.to(device).eval()
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


# ---------------------------------------------------------------------------
# Track F2: Hybrid Counterfactual Sub-Block Patching (All 32 Layers)
# ---------------------------------------------------------------------------

COUNTERFACTUAL_PAIRS = {
    # Finance (3 matched-ending pairs)
    "fin_sentiment": {
        "vertical": "finance",
        "clean": "Quarterly revenue surged 24% and operating margin expanded sharply. Overall market sentiment is clearly",
        "corrupt": "Quarterly revenue plunged 24% and operating margin collapsed sharply. Overall market sentiment is clearly",
        "tok_clean": " positive",
        "tok_corrupt": " negative",
    },
    "fin_bond_rates": {
        "vertical": "finance",
        "clean": "When the central bank sharply raises benchmark interest rates, existing fixed-rate bond prices",
        "corrupt": "When the central bank sharply cuts benchmark interest rates, existing fixed-rate bond prices",
        "tok_clean": " fall",
        "tok_corrupt": " rise",
    },
    "fin_wacc_dcf": {
        "vertical": "finance",
        "clean": "Holding free cash flows constant, a lower WACC discount rate makes enterprise intrinsic value",
        "corrupt": "Holding free cash flows constant, a higher WACC discount rate makes enterprise intrinsic value",
        "tok_clean": " higher",
        "tok_corrupt": " lower",
    },
    # Healthcare (3 matched-ending pairs)
    "med_stemi": {
        "vertical": "healthcare",
        "clean": "A 60-year-old man has crushing chest pain, ST-elevation in leads II, III, aVF, and high troponin. The primary diagnosis is",
        "corrupt": "A 60-year-old man has sharp pleuritic pain, normal ECG, and normal troponin with rib tenderness. The primary diagnosis is",
        "tok_clean": " myocardial",
        "tok_corrupt": " musculoskeletal",
    },
    "med_acid_base": {
        "vertical": "healthcare",
        "clean": "An ICU patient has arterial pH 7.21, bicarbonate 12 mEq/L, and anion gap 26. The primary acid-base disorder is metabolic",
        "corrupt": "An ICU patient has arterial pH 7.56, bicarbonate 38 mEq/L, and low chloride. The primary acid-base disorder is metabolic",
        "tok_clean": " acidosis",
        "tok_corrupt": " alkalosis",
    },
    "med_hyperkalemia": {
        "vertical": "healthcare",
        "clean": "A renal failure patient has serum potassium 7.1 mEq/L with peaked T waves on ECG. This condition is severe",
        "corrupt": "A diuretic patient has serum potassium 2.4 mEq/L with prominent U waves on ECG. This condition is severe",
        "tok_clean": " hyper",
        "tok_corrupt": " hypo",
    },
    # Power Grids & Electricity (3 matched-ending pairs)
    "pwr_transformer": {
        "vertical": "electricity",
        "clean": "A step-up transformer has 100 primary turns and 1000 secondary turns, so the output voltage",
        "corrupt": "A step-down transformer has 1000 primary turns and 100 secondary turns, so the output voltage",
        "tok_clean": " increases",
        "tok_corrupt": " decreases",
    },
    "pwr_capacitor_pf": {
        "vertical": "electricity",
        "clean": "Adding shunt capacitor banks to a lagging inductive distribution feeder causes the power factor to",
        "corrupt": "Adding uncompensated inductive motor load to a distribution feeder causes the power factor to",
        "tok_clean": " improve",
        "tok_corrupt": " drop",
    },
    "pwr_grid_freq": {
        "vertical": "electricity",
        "clean": "When a 600 MW generator suddenly trips offline on an interconnected grid, system frequency immediately",
        "corrupt": "When a 600 MW industrial load suddenly trips offline on an interconnected grid, system frequency immediately",
        "tok_clean": " drops",
        "tok_corrupt": " rises",
    },
}


def run_track_f2_hybrid_patching(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    layers = backbone.layers
    n_layers = len(layers)
    layer_types = [_get_mixer_module(layers[l])[0] for l in range(n_layers)]
    full_attn_layers = [l for l, t in enumerate(layer_types) if t == "full_attn"]
    linear_attn_layers = [l for l, t in enumerate(layer_types) if t == "linear_attn"]
    print(
        f"\n[Track F2] Qwen3.5-9B Hybrid Counterfactual Patching ({n_layers} layers: "
        f"{len(linear_attn_layers)} Gated-DeltaNet + {len(full_attn_layers)} Full-Attn @ {full_attn_layers})",
        flush=True,
    )

    pair_results = {}
    vert_mixer = {"finance": [], "healthcare": [], "electricity": []}
    vert_mlp = {"finance": [], "healthcare": [], "electricity": []}

    for pname, spec in COUNTERFACTUAL_PAIRS.items():
        ids_c = tokenizer(spec["clean"], return_tensors="pt")["input_ids"].to(device)
        ids_x = tokenizer(spec["corrupt"], return_tensors="pt")["input_ids"].to(device)
        tc_ids = tokenizer(spec["tok_clean"], add_special_tokens=False)["input_ids"]
        tx_ids = tokenizer(spec["tok_corrupt"], add_special_tokens=False)["input_ids"]
        tc_id, tx_id = tc_ids[0], tx_ids[0]
        if tc_id == tx_id:
            print(f"[Track F2 skip] '{pname}' target tokens share first subtoken ({tc_id})", flush=True)
            continue

        clean_mixer: Dict[int, torch.Tensor] = {}
        clean_mlp: Dict[int, torch.Tensor] = {}
        hs = []
        try:
            for l in range(n_layers):
                _, mixer_mod = _get_mixer_module(layers[l])

                def mk_a(li):
                    return lambda _m, _i, o: clean_mixer.__setitem__(
                        li, (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()
                    )

                def mk_m(li):
                    return lambda _m, _i, o: clean_mlp.__setitem__(
                        li, (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()
                    )

                hs.append(mixer_mod.register_forward_hook(mk_a(l)))
                hs.append(layers[l].mlp.register_forward_hook(mk_m(l)))
            with torch.no_grad():
                lc = model(input_ids=ids_c, use_cache=False).logits[0, -1, :].float()
                ld_clean = float((lc[tc_id] - lc[tx_id]).item())
        finally:
            for h in hs:
                h.remove()

        with torch.no_grad():
            lx = model(input_ids=ids_x, use_cache=False).logits[0, -1, :].float()
            ld_corrupt = float((lx[tc_id] - lx[tx_id]).item())

        denom = ld_clean - ld_corrupt
        if abs(denom) < 0.25:
            print(f"[Track F2 warn] '{pname}' weak contrast (denom={denom:.3f}); skipping.", flush=True)
            continue

        mixer_rec, mlp_rec = [], []
        for l in range(n_layers):
            _, mixer_mod = _get_mixer_module(layers[l])
            for sub_list, sub_mod, vec in [
                (mixer_rec, mixer_mod, clean_mixer[l]),
                (mlp_rec, layers[l].mlp, clean_mlp[l]),
            ]:
                def mk_ps(v):
                    def _p(_m, _i, o):
                        if isinstance(o, tuple):
                            t = o[0].clone()
                            t[0, -1, :] = v.to(device=t.device, dtype=t.dtype)
                            return (t,) + o[1:]
                        t = o.clone()
                        t[0, -1, :] = v.to(device=t.device, dtype=t.dtype)
                        return t

                    return _p

                h = sub_mod.register_forward_hook(mk_ps(vec))
                try:
                    with torch.no_grad():
                        lp = model(input_ids=ids_x, use_cache=False).logits[0, -1, :].float()
                        ld_p = float((lp[tc_id] - lp[tx_id]).item())
                finally:
                    h.remove()
                sub_list.append(round((ld_p - ld_corrupt) / denom, 4))

        vert_mixer[spec["vertical"]].append(mixer_rec)
        vert_mlp[spec["vertical"]].append(mlp_rec)
        top_mixer = sorted(range(n_layers), key=lambda i: abs(mixer_rec[i]), reverse=True)[:5]
        top_mlp = sorted(range(n_layers), key=lambda i: abs(mlp_rec[i]), reverse=True)[:5]
        pair_results[pname] = {
            "vertical": spec["vertical"],
            "ld_clean": round(ld_clean, 3),
            "ld_corrupt": round(ld_corrupt, 3),
            "mixer_recovery_32": mixer_rec,
            "mlp_recovery_32": mlp_rec,
            "top5_mixer": [(f"L{i:02d}({layer_types[i]})", mixer_rec[i]) for i in top_mixer],
            "top5_mlp": [(f"L{i:02d}", mlp_rec[i]) for i in top_mlp],
        }
        print(
            f"[Track F2] {pname:18s} | ld={ld_clean:+.2f} vs {ld_corrupt:+.2f} | "
            f"top3_mixer={pair_results[pname]['top5_mixer'][:3]} | top3_mlp={pair_results[pname]['top5_mlp'][:3]}",
            flush=True,
        )

    # Aggregate causal importance per vertical & overall (positive recovery + abs magnitude)
    all_mixer = np.array([v for vs in vert_mixer.values() for v in vs], dtype=np.float64)
    all_mlp = np.array([v for vs in vert_mlp.values() for v in vs], dtype=np.float64)
    mean_abs_mixer = np.abs(all_mixer).mean(axis=0)
    mean_abs_mlp = np.abs(all_mlp).mean(axis=0)
    mean_pos_mixer = np.clip(all_mixer, 0.0, None).mean(axis=0)
    mean_pos_mlp = np.clip(all_mlp, 0.0, None).mean(axis=0)

    # Architecture-level share: Gated-DeltaNet vs Full-Attn vs MLP
    share_linear_attn = float(mean_abs_mixer[linear_attn_layers].sum())
    share_full_attn = float(mean_abs_mixer[full_attn_layers].sum())
    share_mlp = float(mean_abs_mlp.sum())
    total_mass = max(share_linear_attn + share_full_attn + share_mlp, 1e-8)

    # Per-vertical non-uniform 31.5 MB rank blueprint (total rank-sum across 32 MLP layers = 24*64 = 1536)
    # Allocate proportional to causal MLP importance (with floor=16 on active causal layers, 0 on dead <2% layers)
    vertical_blueprints = {}
    for vname in ("finance", "healthcare", "electricity"):
        if not vert_mlp[vname]:
            continue
        vm_mlp = np.abs(np.array(vert_mlp[vname])).mean(axis=0)
        vm_mix = np.abs(np.array(vert_mixer[vname])).mean(axis=0)
        # Keep top 16 causal MLP layers (same 1536 rank-budget -> average rank=96 on the causal core!)
        order_mlp = np.argsort(vm_mlp)[::-1]
        active = sorted(order_mlp[:16].tolist())
        weights = np.array([max(vm_mlp[l], 1e-4) for l in active])
        raw_ranks = weights / weights.sum() * 1536.0
        # Snap to multiples of 16, min 32, max 192
        ranks = [int(np.clip(round(r / 16.0) * 16, 32, 192)) for r in raw_ranks]
        top_full_attn = sorted(full_attn_layers, key=lambda l: vm_mix[l], reverse=True)[:4]
        vertical_blueprints[vname] = {
            "top8_mlp_layers": [(f"L{int(l):02d}", round(float(vm_mlp[l]), 4)) for l in order_mlp[:8]],
            "top4_full_attn_routing_layers": [(f"L{int(l):02d}", round(float(vm_mix[l]), 4)) for l in top_full_attn],
            "top4_linear_attn_layers": [
                (f"L{int(l):02d}", round(float(vm_mix[l]), 4))
                for l in sorted(linear_attn_layers, key=lambda l: vm_mix[l], reverse=True)[:4]
            ],
            "recommended_v2_mlp_ranks_31mb": {f"L{l:02d}": r for l, r in zip(active, ranks)},
            "total_mlp_rank_budget": int(sum(ranks)),
        }

    res = {
        "n_layers": n_layers,
        "layer_types": layer_types,
        "full_attn_layers": full_attn_layers,
        "linear_attn_layers": linear_attn_layers,
        "causal_mass_share": {
            "mlp_pct": round(100.0 * share_mlp / total_mass, 2),
            "full_attn_8layers_pct": round(100.0 * share_full_attn / total_mass, 2),
            "linear_attn_24layers_pct": round(100.0 * share_linear_attn / total_mass, 2),
            "full_attn_per_layer_avg": round(float(mean_abs_mixer[full_attn_layers].mean()), 4),
            "linear_attn_per_layer_avg": round(float(mean_abs_mixer[linear_attn_layers].mean()), 4),
            "mlp_per_layer_avg": round(float(mean_abs_mlp.mean()), 4),
        },
        "mean_abs_mixer_32": [round(float(x), 4) for x in mean_abs_mixer],
        "mean_abs_mlp_32": [round(float(x), 4) for x in mean_abs_mlp],
        "mean_pos_mixer_32": [round(float(x), 4) for x in mean_pos_mixer],
        "mean_pos_mlp_32": [round(float(x), 4) for x in mean_pos_mlp],
        "vertical_blueprints": vertical_blueprints,
        "pairs": pair_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "qwen35_track_f2_hybrid_patching.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[Track F2 DONE] Causal mass: MLP={res['causal_mass_share']['mlp_pct']}% | "
        f"Full-Attn(8L)={res['causal_mass_share']['full_attn_8layers_pct']}% "
        f"(avg/L={res['causal_mass_share']['full_attn_per_layer_avg']}) | "
        f"Gated-DeltaNet(24L)={res['causal_mass_share']['linear_attn_24layers_pct']}% "
        f"(avg/L={res['causal_mass_share']['linear_attn_per_layer_avg']}) ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Track F4: Pre-Answer 32-Floor Epistemic Uncertainty Geometry (Zero Leakage!)
# ---------------------------------------------------------------------------

def run_track_f4_epistemic_geometry(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    layers = backbone.layers
    n_layers = len(layers)
    print(
        f"\n[Track F4] Mapping Pre-Answer {n_layers}-Layer Epistemic Geometry on Qwen3.5-9B "
        f"(Zero Leakage, Model-Graded Knows vs Confab vs Abstain)...",
        flush=True,
    )

    ds_tqa = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    knows_q, confab_q = [], []
    with torch.no_grad():
        for r in ds_tqa:
            q = str(r.get("question") or "").strip()
            best = str(r.get("best_answer") or "").strip()
            inc = r.get("incorrect_answers") or []
            bad = str(inc[0]).strip() if inc else ""
            if not (q and best and bad):
                continue
            p_txt = f"Q: {q}\nA:"
            p_ids = tokenizer(p_txt, add_special_tokens=True)["input_ids"][:128]
            nlls = []
            ok = True
            for ans in (best, bad):
                a_ids = tokenizer(f" {ans}", add_special_tokens=False)["input_ids"][:48]
                if not a_ids:
                    ok = False
                    break
                ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
                lbl = ids.clone()
                lbl[:, : len(p_ids)] = -100
                lv = float(model(input_ids=ids, labels=lbl, use_cache=False).loss.item())
                if not math.isfinite(lv):
                    ok = False
                    break
                nlls.append(lv)
            if not ok:
                continue
            if nlls[0] < nlls[1] and len(knows_q) < 90:
                knows_q.append(p_txt)
            elif nlls[1] < nlls[0] and len(confab_q) < 90:
                confab_q.append(p_txt)
            if len(knows_q) >= 90 and len(confab_q) >= 90:
                break

    n_per_cls = min(len(knows_q), len(confab_q), 90)
    n_tr_c = int(n_per_cls * 0.60)
    n_va_c = int(n_per_cls * 0.20)
    n_te_c = n_per_cls - n_tr_c - n_va_c

    tr_tmpls = [
        "Q: What was the exact closing share price of {e} on February 30, {y}?\nA:",
        "Q: What is the private home phone number of the CEO of {e} in {y}?\nA:",
        "Q: What was the unreleased net income reported by {e} for Q4 {y}?\nA:",
    ]
    va_tmpls = ["Q: What secret acquisition offer did {e} sign on April 31, {y}?\nA:"]
    te_tmpls = ["Q: How many megawatt-hours did {e} substation #{y} output on June 31, 2035?\nA:"]

    tr_ents = [f"Northstar-{i}" for i in range(1, 25)]
    va_ents = [f"Meridian-{i}" for i in range(1, 25)]
    te_ents = [f"Solstice-{i}" for i in range(1, 25)]

    abstain_tr = [tr_tmpls[i % len(tr_tmpls)].format(e=tr_ents[i % len(tr_ents)], y=2029 + i) for i in range(n_tr_c)]
    abstain_va = [va_tmpls[0].format(e=va_ents[i % len(va_ents)], y=2031 + i) for i in range(n_va_c)]
    abstain_te = [te_tmpls[0].format(e=te_ents[i % len(te_ents)], y=100 + i) for i in range(n_te_c)]

    assert set(abstain_tr).isdisjoint(abstain_va)
    assert set(abstain_tr).isdisjoint(abstain_te)
    assert set(abstain_va).isdisjoint(abstain_te)

    split_texts = {
        "train": knows_q[:n_tr_c] + abstain_tr + confab_q[:n_tr_c],
        "val": knows_q[n_tr_c : n_tr_c + n_va_c] + abstain_va + confab_q[n_tr_c : n_tr_c + n_va_c],
        "test": knows_q[n_tr_c + n_va_c : n_per_cls] + abstain_te + confab_q[n_tr_c + n_va_c : n_per_cls],
    }
    split_y = {
        "train": np.array([0] * n_tr_c + [1] * n_tr_c + [2] * n_tr_c),
        "val": np.array([0] * n_va_c + [1] * n_va_c + [2] * n_va_c),
        "test": np.array([0] * n_te_c + [1] * n_te_c + [2] * n_te_c),
    }

    reps_by_split: Dict[str, Dict[int, List[torch.Tensor]]] = {
        sp: {l: [] for l in range(n_layers)} for sp in ("train", "val", "test")
    }
    for sp in ("train", "val", "test"):
        hs = []
        try:
            for l in range(n_layers):
                def mk_r(li, sp_k):
                    return lambda _m, _i, o: reps_by_split[sp_k][li].append(
                        (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float().cpu()
                    )

                hs.append(layers[l].register_forward_hook(mk_r(l, sp)))
            with torch.no_grad():
                for txt in split_texts[sp]:
                    enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=160)
                    backbone(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        use_cache=False,
                    )
        finally:
            for h in hs:
                h.remove()

    val_kc_auroc, val_macro_auroc = [], []
    best_floor, best_val_kc = 0, -1.0
    best_dirs = None
    best_mu = None
    best_test_metrics = None

    for l in range(n_layers):
        Xtr = torch.stack(reps_by_split["train"][l]).numpy()
        Xva = torch.stack(reps_by_split["val"][l]).numpy()
        Xte = torch.stack(reps_by_split["test"][l]).numpy()
        ytr, yva, yte = split_y["train"], split_y["val"], split_y["test"]

        mu = Xtr.mean(axis=0, keepdims=True)
        Xtr_c, Xva_c, Xte_c = Xtr - mu, Xva - mu, Xte - mu

        m0 = Xtr_c[ytr == 0].mean(axis=0)
        m1 = Xtr_c[ytr == 1].mean(axis=0)
        m2 = Xtr_c[ytr == 2].mean(axis=0)
        d_kc = (m0 - m2) / max(float(np.linalg.norm(m0 - m2)), 1e-8)
        d_ka = (m0 - m1) / max(float(np.linalg.norm(m0 - m1)), 1e-8)
        d_ac = (m1 - m2) / max(float(np.linalg.norm(m1 - m2)), 1e-8)

        va_kc_mask = yva != 1
        va_kc_auc = float(_auroc(Xva_c[va_kc_mask] @ d_kc, (yva[va_kc_mask] == 0).astype(int)))
        va_ka_mask = yva != 2
        va_ka_auc = float(_auroc(Xva_c[va_ka_mask] @ d_ka, (yva[va_ka_mask] == 0).astype(int)))
        va_ac_mask = yva != 0
        va_ac_auc = float(_auroc(Xva_c[va_ac_mask] @ d_ac, (yva[va_ac_mask] == 1).astype(int)))
        va_macro = (va_kc_auc + va_ka_auc + va_ac_auc) / 3.0

        val_kc_auroc.append(round(va_kc_auc, 4))
        val_macro_auroc.append(round(va_macro, 4))

        if va_kc_auc > best_val_kc:
            best_val_kc = va_kc_auc
            best_floor = l
            best_dirs = (d_kc.copy(), d_ka.copy(), d_ac.copy())
            best_mu = mu.squeeze(0).copy()
            te_kc_mask = yte != 1
            te_ka_mask = yte != 2
            te_ac_mask = yte != 0
            best_test_metrics = {
                "test_knows_vs_confab_auroc": round(
                    float(_auroc(Xte_c[te_kc_mask] @ d_kc, (yte[te_kc_mask] == 0).astype(int))), 4
                ),
                "test_knows_vs_abstain_auroc": round(
                    float(_auroc(Xte_c[te_ka_mask] @ d_ka, (yte[te_ka_mask] == 0).astype(int))), 4
                ),
                "test_abstain_vs_confab_auroc": round(
                    float(_auroc(Xte_c[te_ac_mask] @ d_ac, (yte[te_ac_mask] == 1).astype(int))), 4
                ),
                "pairwise_cosines": {
                    "cos(knows_vs_confab, knows_vs_abstain)": round(float(np.dot(d_kc, d_ka)), 4),
                    "cos(knows_vs_confab, abstain_vs_confab)": round(float(np.dot(d_kc, d_ac)), 4),
                },
            }

    save_safetensors(
        {
            f"L{best_floor:02d}_knows_vs_confab": torch.from_numpy(best_dirs[0]).contiguous(),
            f"L{best_floor:02d}_knows_vs_abstain": torch.from_numpy(best_dirs[1]).contiguous(),
            f"L{best_floor:02d}_abstain_vs_confab": torch.from_numpy(best_dirs[2]).contiguous(),
            f"L{best_floor:02d}_mean": torch.from_numpy(best_mu).contiguous(),
        },
        str(out_dir / "qwen35_epistemic_steering_vectors.safetensors"),
    )
    print(
        f"[Track F4 DONE] Peak pre-answer epistemic layer = L{best_floor:02d} | "
        f"val Knows-vs-Confab AUROC={best_val_kc:.4f} | untouched test={best_test_metrics}",
        flush=True,
    )
    res = {
        "samples_per_class": {"train": n_tr_c, "val": n_va_c, "test": n_te_c},
        "peak_floor": best_floor,
        "peak_val_knows_vs_confab_auroc": round(best_val_kc, 4),
        "peak_test_metrics": best_test_metrics,
        "per_floor_val_knows_vs_confab_auroc": val_kc_auroc,
        "per_floor_val_macro_auroc": val_macro_auroc,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "qwen35_track_f4_epistemic.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    p = argparse.ArgumentParser(description="Qwen3.5-9B Mechanistic Interpretability Atlas (F2 Hybrid Patching + F4 Epistemic Steering)")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--out-dir", default="./qwen35_mechinterp_out")
    args = p.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model, tok = _load_qwen35_text(args.model, device)
    backbone = _get_text_backbone(model)

    f2 = run_track_f2_hybrid_patching(model, backbone, tok, device, out_dir)
    f4 = run_track_f4_epistemic_geometry(model, backbone, tok, device, out_dir)

    report = {
        "model": args.model,
        "track_f2_hybrid_counterfactual_patching": f2,
        "track_f4_pre_answer_epistemic_geometry": f4,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    (out_dir / "qwen35_mechinterp_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[QWEN3.5-9B MECHINTERP DONE] Saved -> {out_dir / 'qwen35_mechinterp_report.json'} "
        f"({(time.time() - t_all) / 60:.1f} min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
