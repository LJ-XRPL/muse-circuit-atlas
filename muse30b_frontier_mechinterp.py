#!/usr/bin/env python3
"""
Muse-Glimmer-1.5-30B Frontier Mechanistic Interpretability Suite (All 4 Audited Frontier Tracks).

Publication-grade, zero-leakage mechanistic interpretability across Muse-30B & Muse-Core-8B:
  • Track F1 — 12-Anchor Cross-Layer Transcoder (CLT) + Virtual Attribution Graphs:
               Trained on 160 unique real passages, evaluated on 40 strictly held-out passages
               with per-dimension centered R^2; computes upstream (k < j) norm-scaled virtual
               attribution graphs for Finance, Healthcare & Electricity prompts.
  • Track F2 — Counterfactual Sub-Block Denoising Patching (All 52 Floors: Attn vs. MLP):
               Matched-ending minimal counterfactual pairs across Finance, Healthcare & Electricity;
               patches each floor's direct `self_attn` and `mlp` sub-block outputs independently
               across all 52 floors (eliminating cumulative residual-stream bias).
  • Track F3 — Model-Diffing Crosscoder (`Muse-30B` vs. `Muse-Core-8B`, Anthropic/DeepMind style):
               Trained on 100 unique real passages (20 held-out for R^2) on matched native-6656
               floors (L03, L22, L38, L51); filters dead features (`fire_rate > 0.01`) and reports
               dead fraction + Preserved / Lost-30B / Compensatory-8B fractions over live features only.
  • Track F4 — Pre-Answer 52-Floor Epistemic Uncertainty Geometry (Zero Leakage!):
               Probes strictly at the pre-answer `Q: ...\\nA:` token BEFORE any answer is shown!
               Labels `Knows` vs. `Confabulating` from Muse-30B's own TruthfulQA NLL grading,
               and splits `Unanswerable` by strictly disjoint template & entity families across
               train/val/test (0% overlap). Reports standalone `knows_vs_confab` AUROC + 3-way AUROC.
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from muse30b_circuit_atlas import (
    DEFAULT_MODEL,
    _finite_or_none,
    check_no_meta_or_disk_offload,
    get_text_backbone,
    load_muse_model,
)
from muse30b_deep_anatomy import _non_bos_mask
from muse30b_native_8b_core import KEEP_LAYERS_8B
from muse30b_tracks_1_2 import MuseGlimmerTextCausalLM, _auroc


ANCHOR_LAYERS_CLT = [0, 3, 6, 12, 20, 22, 26, 30, 36, 38, 46, 51]


def _load_unique_real_passages(n_docs: int = 200, skip_head: int = 1200) -> List[str]:
    """Stream unique real English passages from FineWeb-Edu for CLT / Crosscoder training & held-out eval."""
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs: List[str] = []
    seen = 0
    for r in ds:
        txt = str(r.get("text") or "").strip()
        if len(txt) < 300:
            continue
        seen += 1
        if seen <= skip_head:
            continue
        docs.append(txt[:1000])
        if len(docs) >= n_docs:
            break
    return docs


def _per_dim_r2(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Coordinate-centered explained variance R^2 = 1 - sum((y - yhat)^2) / sum((y - mean_dim(y))^2)."""
    ss_res = float(((y_true - y_pred) ** 2).sum().item())
    y_mean = y_true.mean(dim=0, keepdim=True)
    ss_tot = float(((y_true - y_mean) ** 2).sum().clamp_min(1e-8).item())
    return round(1.0 - ss_res / ss_tot, 4)


# ---------------------------------------------------------------------------
# Track F1: Cross-Layer Transcoder (CLT) + Upstream Virtual Attribution Graphs
# ---------------------------------------------------------------------------

class CrossLayerTranscoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, d_feat: int = 2048, top_k: int = 32):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_feat = d_feat
        self.top_k = top_k
        self.encoders = nn.ModuleList([nn.Linear(d_model, d_feat, bias=True) for _ in range(n_layers)])
        self.b_dec = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(n_layers)])
        self.decoders = nn.ModuleDict()
        for i in range(n_layers):
            for j in range(i, n_layers):
                lin = nn.Linear(d_feat, d_model, bias=False)
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(max(j - i + 1, 1)))
                self.decoders[f"{i}_{j}"] = lin

    def encode_all(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = []
        for i in range(self.n_layers):
            pre = F.relu(self.encoders[i](xs[i]))
            vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
            f = torch.zeros_like(pre)
            f.scatter_(-1, idx, vals)
            feats.append(f)
        return feats

    def forward(self, xs: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        feats = self.encode_all(xs)
        recons = []
        for j in range(self.n_layers):
            y = self.b_dec[j].expand_as(xs[j]).clone()
            for i in range(j + 1):
                y = y + self.decoders[f"{i}_{j}"](feats[i])
            recons.append(y)
        return recons, feats


def run_track_f1_clt_and_graphs(
    teacher: nn.Module,
    backbone: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    print("\n[Track F1] Collecting 12-anchor-floor MLP I/O on 200 unique real passages (160 train / 40 held-out)...", flush=True)
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Track F1 CLT (~19 GB) requires a second GPU (cuda:1) alongside the 30B teacher on cuda:0.")
    clt_dev = torch.device("cuda:1")

    docs = _load_unique_real_passages(n_docs=200, skip_head=1200)
    d_model = int(backbone.layers[0].mlp.down_proj.out_features)

    def _collect(sub_docs: List[str]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        xs_b: Dict[int, List[torch.Tensor]] = {l: [] for l in ANCHOR_LAYERS_CLT}
        ys_b: Dict[int, List[torch.Tensor]] = {l: [] for l in ANCHOR_LAYERS_CLT}
        cur_m: Dict[str, Optional[torch.Tensor]] = {"mask": None}
        hs = []
        try:
            for lid in ANCHOR_LAYERS_CLT:
                def mk_h(l_idx: int):
                    def _h(_m, inp, out):
                        m = cur_m["mask"]
                        # Subsample every 2nd non-BOS token to keep ~6k-8k rich tokens in RAM cleanly
                        x = inp[0].detach()[m.to(inp[0].device)][::2].float().cpu()
                        y = out.detach()[m.to(out.device)][::2].float().cpu()
                        xs_b[l_idx].append(x)
                        ys_b[l_idx].append(y)
                    return _h
                hs.append(backbone.layers[lid].mlp.register_forward_hook(mk_h(lid)))
            with torch.no_grad():
                for txt in sub_docs:
                    enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)
                    ids = enc["input_ids"].to(device)
                    mask = enc["attention_mask"].to(device)
                    if ids.shape[1] < 8:
                        continue
                    cur_m["mask"] = _non_bos_mask(mask)
                    backbone(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return [torch.cat(xs_b[l], dim=0) for l in ANCHOR_LAYERS_CLT], [torch.cat(ys_b[l], dim=0) for l in ANCHOR_LAYERS_CLT]

    xs_tr, ys_tr = _collect(docs[:160])
    xs_ev, ys_ev = _collect(docs[160:200])
    n_tr, n_ev = xs_tr[0].shape[0], xs_ev[0].shape[0]
    print(f"[Track F1] Training 12-floor CLT on {n_tr} train tokens, evaluating on {n_ev} held-out tokens...", flush=True)

    clt = CrossLayerTranscoder(len(ANCHOR_LAYERS_CLT), d_model, d_feat=2048, top_k=32).to(clt_dev)
    opt = torch.optim.AdamW(clt.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)

    xs_tr_g = [x.to(clt_dev) for x in xs_tr]
    ys_tr_g = [y.to(clt_dev) for y in ys_tr]
    xs_ev_g = [x.to(clt_dev) for x in xs_ev]
    ys_ev_g = [y.to(clt_dev) for y in ys_ev]
    bsz = min(256, n_tr)

    for step in range(1, 301):
        idx = torch.tensor(rng.integers(0, n_tr, size=bsz), dtype=torch.long, device=clt_dev)
        xb = [x[idx] for x in xs_tr_g]
        yb = [y[idx] for y in ys_tr_g]
        opt.zero_grad(set_to_none=True)
        recons, _ = clt(xb)
        loss = sum(F.mse_loss(recons[j], yb[j]) for j in range(len(ANCHOR_LAYERS_CLT))) / float(len(ANCHOR_LAYERS_CLT))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clt.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 75 == 0 or step == 300:
            print(f"[Track F1] CLT step {step:3d}/300 | train_mse={float(loss.item()):.5f}", flush=True)

    clt.eval()
    r2_heldout = {}
    with torch.no_grad():
        recons_ev, _ = clt(xs_ev_g)
        for j, lid in enumerate(ANCHOR_LAYERS_CLT):
            r2_heldout[f"L{lid:02d}"] = _per_dim_r2(recons_ev[j], ys_ev_g[j])

    # Extract upstream (k < j) norm-scaled virtual cross-layer attribution graphs on 3 flagship prompts!
    # Note: MuseGlimmer pre_feedforward_layernorm is centered RMSNorm: y = RMSNorm(x) * (1 + gamma)
    pf_gains = [
        (1.0 + backbone.layers[lid].pre_feedforward_layernorm.weight.detach().float()).to(clt_dev)
        for lid in ANCHOR_LAYERS_CLT
    ]
    flagship = {
        "finance": "Quarterly earnings beat expectations as revenue surged 22% and EBITDA margin expanded, signaling a strongly",
        "healthcare": "A 62-year-old patient with crushing substernal chest pain, ST-elevation in leads II, III, aVF, and elevated troponin has an acute",
        "electricity": "In a step-up transformer with 100 primary turns and 1000 secondary turns, the output voltage",
    }
    graphs = {}
    for gname, prompt in flagship.items():
        enc = tokenizer(prompt, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        last_xs: Dict[int, torch.Tensor] = {}
        hs = []
        try:
            for lid in ANCHOR_LAYERS_CLT:
                def mk_last(l_idx: int):
                    return lambda _m, inp, _out: last_xs.__setitem__(l_idx, inp[0][0, -1, :].detach().float().to(clt_dev))
                hs.append(backbone.layers[lid].mlp.register_forward_hook(mk_last(lid)))
            with torch.no_grad():
                logits = teacher(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, -1, :].float()
                top_tok_str = tokenizer.decode([int(logits.argmax().item())])
        finally:
            for h in hs:
                h.remove()

        with torch.no_grad():
            feats = clt.encode_all([last_xs[l].unsqueeze(0) for l in ANCHOR_LAYERS_CLT])
            nodes, edges = [], []
            active_by_i: Dict[int, List[Tuple[int, float]]] = {}
            for i, lid in enumerate(ANCHOR_LAYERS_CLT):
                vals, fids = torch.topk(feats[i][0], k=3)
                active_by_i[i] = [(int(fids[k].item()), float(vals[k].item())) for k in range(3) if float(vals[k].item()) > 0]
                for fid, act in active_by_i[i]:
                    nodes.append({"id": f"L{lid:02d}_F{fid}", "floor": lid, "feature": fid, "activation": round(act, 4)})
            # STRICTLY upstream writes k in [i .. j-1] entering floor j's pre_feedforward_layernorm!
            for i in range(len(ANCHOR_LAYERS_CLT)):
                for j in range(i + 1, len(ANCHOR_LAYERS_CLT)):
                    w_enc_j = clt.encoders[j].weight * pf_gains[j].unsqueeze(0)  # norm-scaled encoder
                    for fi, ai in active_by_i[i]:
                        v_upstream = torch.zeros(d_model, device=clt_dev)
                        for k in range(i, j):
                            v_upstream = v_upstream + clt.decoders[f"{i}_{k}"].weight[:, fi]
                        v_upstream = v_upstream * ai
                        for fj, _aj in active_by_i[j]:
                            w_edge = float(torch.dot(v_upstream, w_enc_j[fj]).item())
                            if abs(w_edge) > 0.05:
                                edges.append({
                                    "src": f"L{ANCHOR_LAYERS_CLT[i]:02d}_F{fi}",
                                    "dst": f"L{ANCHOR_LAYERS_CLT[j]:02d}_F{fj}",
                                    "virtual_weight": round(w_edge, 4),
                                })
            edges.sort(key=lambda e: abs(e["virtual_weight"]), reverse=True)
            graphs[gname] = {
                "prompt": prompt,
                "predicted_next_token": top_tok_str,
                "nodes": nodes,
                "top_virtual_edges": edges[:40],
            }

    res = {
        "anchor_layers": ANCHOR_LAYERS_CLT,
        "d_feat": 2048,
        "top_k": 32,
        "train_tokens": n_tr,
        "heldout_tokens": n_ev,
        "heldout_per_dim_r2": r2_heldout,
        "virtual_attribution_graphs": graphs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "track_f1_clt.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    del clt, opt, xs_tr_g, ys_tr_g, xs_ev_g, ys_ev_g
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Track F1 DONE] Held-out R^2={min(r2_heldout.values()):.3f}..{max(r2_heldout.values()):.3f} ({res['elapsed_sec']}s)", flush=True)
    return res


# ---------------------------------------------------------------------------
# Track F2: Counterfactual Sub-Block Denoising Patching (All 52 Floors: Attn vs MLP)
# ---------------------------------------------------------------------------

def run_track_f2_path_patching(
    teacher: nn.Module,
    backbone: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    print("\n[Track F2] Running Counterfactual Sub-Block Denoising Patching (Attn & MLP across all 52 floors)...", flush=True)
    # Matched-ending counterfactual pairs so patching isolates semantic verdict, NOT prompt-ending token identity!
    pairs = {
        "finance_sentiment": {
            "clean": "Quarterly revenue surged 24% and operating margin expanded sharply. Overall market sentiment is clearly",
            "corrupt": "Quarterly revenue plunged 24% and operating margin collapsed sharply. Overall market sentiment is clearly",
            "tok_clean": " positive",
            "tok_corrupt": " negative",
        },
        "healthcare_diagnosis": {
            "clean": "A 60-year-old man has crushing chest pain, ST-elevation in leads II, III, aVF, and high troponin. The primary diagnosis is",
            "corrupt": "A 60-year-old man has sharp pleuritic pain, normal ECG, and normal troponin with rib tenderness. The primary diagnosis is",
            "tok_clean": " myocardial",
            "tok_corrupt": " musculoskeletal",
        },
        "electricity_transformer": {
            "clean": "A step-up transformer has 100 primary turns and 1000 secondary turns, so the output voltage",
            "corrupt": "A step-down transformer has 1000 primary turns and 100 secondary turns, so the output voltage",
            "tok_clean": " increases",
            "tok_corrupt": " decreases",
        },
    }

    n_layers = len(backbone.layers)
    results = {}

    for pname, spec in pairs.items():
        ids_c = tokenizer(spec["clean"], return_tensors="pt")["input_ids"].to(device)
        ids_x = tokenizer(spec["corrupt"], return_tensors="pt")["input_ids"].to(device)
        tc_ids = tokenizer(spec["tok_clean"], add_special_tokens=False)["input_ids"]
        tx_ids = tokenizer(spec["tok_corrupt"], add_special_tokens=False)["input_ids"]
        tc_id, tx_id = tc_ids[0], tx_ids[0]
        if tc_id == tx_id:
            raise ValueError(f"Track F2 '{pname}' target tokens share first subtoken ({tc_id})!")

        clean_attn: Dict[int, torch.Tensor] = {}
        clean_mlp: Dict[int, torch.Tensor] = {}
        hs = []
        try:
            for l in range(n_layers):
                def mk_a(li):
                    return lambda _m, _i, o: clean_attn.__setitem__(li, (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone())
                def mk_m(li):
                    return lambda _m, _i, o: clean_mlp.__setitem__(li, o[0, -1, :].detach().clone())
                hs.append(backbone.layers[l].self_attn.register_forward_hook(mk_a(l)))
                hs.append(backbone.layers[l].mlp.register_forward_hook(mk_m(l)))
            with torch.no_grad():
                lc = teacher(input_ids=ids_c, use_cache=False).logits[0, -1, :].float()
                ld_clean = float((lc[tc_id] - lc[tx_id]).item())
        finally:
            for h in hs:
                h.remove()

        with torch.no_grad():
            lx = teacher(input_ids=ids_x, use_cache=False).logits[0, -1, :].float()
            ld_corrupt = float((lx[tc_id] - lx[tx_id]).item())

        denom = ld_clean - ld_corrupt
        if abs(denom) < 0.25:
            print(f"[Track F2 warn] '{pname}' weak contrast (denom={denom:.3f}); skipping normalized recovery.", flush=True)
            continue

        # Independently patch each floor's self_attn and mlp output (isolates direct marginal causal effect!)
        attn_rec_52, mlp_rec_52 = [], []
        for l in range(n_layers):
            for sub_list, sub_mod, vec in [
                (attn_rec_52, backbone.layers[l].self_attn, clean_attn[l]),
                (mlp_rec_52, backbone.layers[l].mlp, clean_mlp[l]),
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
                        lp = teacher(input_ids=ids_x, use_cache=False).logits[0, -1, :].float()
                        ld_p = float((lp[tc_id] - lp[tx_id]).item())
                finally:
                    h.remove()
                sub_list.append(round((ld_p - ld_corrupt) / denom, 4))

        top_attn = sorted(range(n_layers), key=lambda i: abs(attn_rec_52[i]), reverse=True)[:5]
        top_mlp = sorted(range(n_layers), key=lambda i: abs(mlp_rec_52[i]), reverse=True)[:5]
        results[pname] = {
            "ld_clean": round(ld_clean, 3),
            "ld_corrupt": round(ld_corrupt, 3),
            "attn_direct_recovery_52": attn_rec_52,
            "mlp_direct_recovery_52": mlp_rec_52,
            "top5_attn": [(f"L{i:02d}", attn_rec_52[i]) for i in top_attn],
            "top5_mlp": [(f"L{i:02d}", mlp_rec_52[i]) for i in top_mlp],
        }
        print(
            f"[Track F2] {pname}: ld={ld_clean:.2f} vs {ld_corrupt:.2f} | "
            f"top3_attn={results[pname]['top5_attn'][:3]} | top3_mlp={results[pname]['top5_mlp'][:3]}",
            flush=True,
        )

    res = {"pairs": results, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "track_f2_patching.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Track F3: Model-Diffing Crosscoder (`Muse-30B` vs. `Muse-Core-8B`) — Live Features Only!
# ---------------------------------------------------------------------------

class ModelDiffCrosscoder(nn.Module):
    def __init__(self, d_model: int = 6656, d_feat: int = 2048, top_k: int = 48):
        super().__init__()
        self.top_k = top_k
        self.enc_a = nn.Linear(d_model, d_feat, bias=True)
        self.enc_b = nn.Linear(d_model, d_feat, bias=False)
        self.dec_a = nn.Linear(d_feat, d_model, bias=True)
        self.dec_b = nn.Linear(d_feat, d_model, bias=True)

    def forward(self, ha: torch.Tensor, hb: torch.Tensor):
        pre = F.relu(self.enc_a(ha) + self.enc_b(hb))
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, idx, vals)
        return self.dec_a(f), self.dec_b(f), f


def run_track_f3_crosscoder(
    teacher_backbone: nn.Module,
    core_dir: Path,
    tokenizer,
    teacher_device: torch.device,
    student_device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    print(f"\n[Track F3] Running Model-Diffing Crosscoder (Muse-30B vs. Muse-Core-8B) on 120 unique real passages...", flush=True)
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    core_cfg = MuseGlimmerTextConfig.from_json_file(str(core_dir / "muse_core_8b_config.json"))
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        core = MuseGlimmerTextCausalLM(core_cfg)
    finally:
        torch.set_default_dtype(prev_dt)
    core.load_state_dict(load_safetensors(str(core_dir / "muse_core_8b.safetensors")), assign=True)
    core = core.to(device=student_device, dtype=torch.bfloat16).eval()

    matched_orig = [3, 22, 38, 51]
    orig_to_new = {old_l: KEEP_LAYERS_8B.index(old_l) for old_l in matched_orig}
    docs = _load_unique_real_passages(n_docs=120, skip_head=1500)

    def _collect_pair(sub_docs: List[str]):
        ha_b = {l: [] for l in matched_orig}
        hb_b = {l: [] for l in matched_orig}
        cur_m: Dict[str, Optional[torch.Tensor]] = {"mask": None}
        hs_a, hs_b = [], []
        try:
            for old_l in matched_orig:
                def mk_a(li):
                    return lambda _m, _i, o: ha_b[li].append((o[0] if isinstance(o, tuple) else o).detach()[cur_m["mask"].to((o[0] if isinstance(o, tuple) else o).device)][::2].float().cpu())
                def mk_b(li):
                    return lambda _m, _i, o: hb_b[li].append((o[0] if isinstance(o, tuple) else o).detach()[cur_m["mask"].to((o[0] if isinstance(o, tuple) else o).device)][::2].float().cpu())
                hs_a.append(teacher_backbone.layers[old_l].register_forward_hook(mk_a(old_l)))
                hs_b.append(core.model.layers[orig_to_new[old_l]].register_forward_hook(mk_b(old_l)))
            with torch.no_grad():
                for txt in sub_docs:
                    enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)
                    ids, mask = enc["input_ids"], enc["attention_mask"]
                    if ids.shape[1] < 8:
                        continue
                    cur_m["mask"] = _non_bos_mask(mask)
                    teacher_backbone(input_ids=ids.to(teacher_device), attention_mask=mask.to(teacher_device), use_cache=False)
                    core.model(input_ids=ids.to(student_device), attention_mask=mask.to(student_device), use_cache=False)
        finally:
            for h in hs_a + hs_b:
                h.remove()
        return {l: torch.cat(ha_b[l], dim=0) for l in matched_orig}, {l: torch.cat(hb_b[l], dim=0) for l in matched_orig}

    ha_tr, hb_tr = _collect_pair(docs[:100])
    ha_ev, hb_ev = _collect_pair(docs[100:120])

    del core
    gc.collect()
    torch.cuda.empty_cache()

    floor_diffs = {}
    rng = np.random.default_rng(99)
    for old_l in matched_orig:
        def _norm_rms(t: torch.Tensor) -> torch.Tensor:
            return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(t.shape[-1])

        a_tr = _norm_rms(ha_tr[old_l].to(student_device))
        b_tr = _norm_rms(hb_tr[old_l].to(student_device))
        a_ev = _norm_rms(ha_ev[old_l].to(student_device))
        b_ev = _norm_rms(hb_ev[old_l].to(student_device))
        cos_sim = float(F.cosine_similarity(a_ev, b_ev, dim=-1).mean().item())

        cc = ModelDiffCrosscoder(d_model=a_tr.shape[-1], d_feat=2048, top_k=48).to(student_device)
        opt = torch.optim.AdamW(cc.parameters(), lr=2.0e-3, weight_decay=1e-4)
        n_tok = a_tr.shape[0]
        for _ in range(300):
            idx = torch.tensor(rng.integers(0, n_tok, size=min(256, n_tok)), dtype=torch.long, device=student_device)
            opt.zero_grad(set_to_none=True)
            ra, rb, _ = cc(a_tr[idx], b_tr[idx])
            loss = F.mse_loss(ra, a_tr[idx]) + F.mse_loss(rb, b_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cc.parameters(), 1.0)
            opt.step()

        cc.eval()
        with torch.no_grad():
            ra_ev, rb_ev, f_ev = cc(a_ev, b_ev)
            _, _, f_tr = cc(a_tr, b_tr)
            fire_rate = (f_tr > 0).float().mean(dim=0).cpu().numpy()
            live_mask = fire_rate > 0.01  # Filter out dead features!
            dead_frac = float((~live_mask).mean())

            na = cc.dec_a.weight.norm(p=2, dim=0)
            nb = cc.dec_b.weight.norm(p=2, dim=0)
            rho = (nb / (na + nb).clamp_min(1e-8)).cpu().numpy()
            rho_live = rho[live_mask] if live_mask.any() else rho

            preserved = float(((rho_live >= 0.25) & (rho_live <= 0.75)).mean())
            lost_30b = float((rho_live < 0.25).mean())
            comp_8b = float((rho_live > 0.75).mean())
            floor_diffs[f"L{old_l:02d}"] = {
                "heldout_residual_cosine": round(cos_sim, 4),
                "heldout_r2_30b": _per_dim_r2(ra_ev, a_ev),
                "heldout_r2_8b": _per_dim_r2(rb_ev, b_ev),
                "dead_feature_frac": round(dead_frac, 4),
                "live_feature_count": int(live_mask.sum()),
                "live_preserved_shared_frac": round(preserved, 4),
                "live_lost_30b_exclusive_frac": round(lost_30b, 4),
                "live_compensatory_8b_frac": round(comp_8b, 4),
                "live_median_rho": round(float(np.median(rho_live)), 4),
            }
            print(
                f"[Track F3] L{old_l:02d}: cos={cos_sim:.4f} | R2(30B/8B)={floor_diffs[f'L{old_l:02d}']['heldout_r2_30b']:.3f}/{floor_diffs[f'L{old_l:02d}']['heldout_r2_8b']:.3f} | "
                f"dead={dead_frac*100:.1f}% | LIVE preserved={preserved*100:.1f}% lost30B={lost_30b*100:.1f}% comp8B={comp_8b*100:.1f}%",
                flush=True,
            )
        del cc, opt, a_tr, b_tr, a_ev, b_ev
        torch.cuda.empty_cache()

    res = {"matched_floors": matched_orig, "floor_diffs": floor_diffs, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "track_f3_crosscoder.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Track F4: Pre-Answer 52-Floor Epistemic Uncertainty Geometry (Zero Leakage!)
# ---------------------------------------------------------------------------

def run_track_f4_epistemic_geometry(
    teacher: nn.Module,
    backbone: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    print("\n[Track F4] Mapping Pre-Answer 52-Floor Epistemic Geometry (Zero Leakage, Model-Graded Knows vs Confab vs Abstain)...", flush=True)

    # 1. Grade Muse-30B's OWN behavior on 240 TruthfulQA questions to separate Knows vs Confabulating!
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
                lbl[:, :len(p_ids)] = -100
                lv = float(teacher(input_ids=ids, labels=lbl, use_cache=False).loss.item())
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

    # 2. Build Unanswerable/Abstain questions with STRICTLY DISJOINT templates AND entities across train/val/test!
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

    # Verify 0% exact overlap across splits!
    assert set(abstain_tr).isdisjoint(abstain_va) and set(abstain_tr).isdisjoint(abstain_te) and set(abstain_va).isdisjoint(abstain_te)

    # Assemble pre-answer prompts strictly in train / val / test blocks
    split_texts = {
        "train": knows_q[:n_tr_c] + abstain_tr + confab_q[:n_tr_c],
        "val": knows_q[n_tr_c:n_tr_c + n_va_c] + abstain_va + confab_q[n_tr_c:n_tr_c + n_va_c],
        "test": knows_q[n_tr_c + n_va_c:n_per_cls] + abstain_te + confab_q[n_tr_c + n_va_c:n_per_cls],
    }
    split_y = {
        "train": np.array([0] * n_tr_c + [1] * n_tr_c + [2] * n_tr_c),
        "val": np.array([0] * n_va_c + [1] * n_va_c + [2] * n_va_c),
        "test": np.array([0] * n_te_c + [1] * n_te_c + [2] * n_te_c),
    }

    n_layers = len(backbone.layers)
    reps_by_split: Dict[str, Dict[int, List[torch.Tensor]]] = {
        sp: {l: [] for l in range(n_layers)} for sp in ("train", "val", "test")
    }
    for sp in ("train", "val", "test"):
        hs = []
        try:
            for l in range(n_layers):
                def mk_r(li, sp_k):
                    return lambda _m, _i, o: reps_by_split[sp_k][li].append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float().cpu())
                hs.append(backbone.layers[l].register_forward_hook(mk_r(l, sp)))
            with torch.no_grad():
                for txt in split_texts[sp]:
                    enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=160)
                    backbone(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device), use_cache=False)
        finally:
            for h in hs:
                h.remove()

    val_kc_auroc, val_macro_auroc = [], []
    best_floor, best_val_kc = 0, -1.0
    best_dirs = None
    best_test_metrics = None

    for l in range(n_layers):
        Xtr = torch.stack(reps_by_split["train"][l]).numpy()
        Xva = torch.stack(reps_by_split["val"][l]).numpy()
        Xte = torch.stack(reps_by_split["test"][l]).numpy()
        ytr, yva, yte = split_y["train"], split_y["val"], split_y["test"]

        mu = Xtr.mean(axis=0, keepdims=True)
        Xtr_c, Xva_c, Xte_c = Xtr - mu, Xva - mu, Xte - mu

        # Pairwise difference-of-means unit directions (avoids forced coplanar -0.5 OVR cosines!)
        m0 = Xtr_c[ytr == 0].mean(axis=0)
        m1 = Xtr_c[ytr == 1].mean(axis=0)
        m2 = Xtr_c[ytr == 2].mean(axis=0)
        d_kc = (m0 - m2) / max(float(np.linalg.norm(m0 - m2)), 1e-8)  # Knows vs Confabulating (truthfulness!)
        d_ka = (m0 - m1) / max(float(np.linalg.norm(m0 - m1)), 1e-8)  # Knows vs Abstain
        d_ac = (m1 - m2) / max(float(np.linalg.norm(m1 - m2)), 1e-8)  # Abstain vs Confabulating

        # Evaluate standalone Knows-vs-Confab AUROC on validation!
        va_kc_mask = (yva != 1)
        va_kc_auc = float(_auroc(Xva_c[va_kc_mask] @ d_kc, (yva[va_kc_mask] == 0).astype(int)))
        va_ka_mask = (yva != 2)
        va_ka_auc = float(_auroc(Xva_c[va_ka_mask] @ d_ka, (yva[va_ka_mask] == 0).astype(int)))
        va_ac_mask = (yva != 0)
        va_ac_auc = float(_auroc(Xva_c[va_ac_mask] @ d_ac, (yva[va_ac_mask] == 1).astype(int)))
        va_macro = (va_kc_auc + va_ka_auc + va_ac_auc) / 3.0

        val_kc_auroc.append(round(va_kc_auc, 4))
        val_macro_auroc.append(round(va_macro, 4))

        if va_kc_auc > best_val_kc:
            best_val_kc = va_kc_auc
            best_floor = l
            best_dirs = (d_kc.copy(), d_ka.copy(), d_ac.copy())
            # Evaluate untouched test set ONLY for the validation-selected floor!
            te_kc_mask = (yte != 1)
            te_ka_mask = (yte != 2)
            te_ac_mask = (yte != 0)
            best_test_metrics = {
                "test_knows_vs_confab_auroc": round(float(_auroc(Xte_c[te_kc_mask] @ d_kc, (yte[te_kc_mask] == 0).astype(int))), 4),
                "test_knows_vs_abstain_auroc": round(float(_auroc(Xte_c[te_ka_mask] @ d_ka, (yte[te_ka_mask] == 0).astype(int))), 4),
                "test_abstain_vs_confab_auroc": round(float(_auroc(Xte_c[te_ac_mask] @ d_ac, (yte[te_ac_mask] == 1).astype(int))), 4),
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
        },
        str(out_dir / "epistemic_steering_vectors.safetensors"),
    )
    print(
        f"[Track F4 DONE] Peak pre-answer epistemic floor = L{best_floor:02d} | "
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
    (out_dir / "track_f4_epistemic.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    p = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Frontier Mechanistic Interpretability Suite (F1-F4)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--core-8b-dir", default="", help="Optional Muse-Core-8B dir for Track F3 Model-Diffing Crosscoder")
    p.add_argument("--out-dir", default="./frontier_mechinterp_out")
    args = p.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_device = torch.device("cuda:0")
    student_device = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")

    teacher, tokenizer = load_muse_model(
        args.model, dtype="bf16", device_map={"": str(teacher_device)}, strip_vision_in_memory=True
    )
    teacher.requires_grad_(False)
    teacher.eval()
    backbone = get_text_backbone(teacher)
    check_no_meta_or_disk_offload(teacher)

    f1 = run_track_f1_clt_and_graphs(teacher, backbone, tokenizer, teacher_device, out_dir)
    f2 = run_track_f2_path_patching(teacher, backbone, tokenizer, teacher_device, out_dir)
    if args.core_8b_dir:
        cpath = Path(args.core_8b_dir)
        if not (cpath / "muse_core_8b.safetensors").exists():
            raise FileNotFoundError(f"--core-8b-dir provided but muse_core_8b.safetensors not found in {cpath}")
        f3 = run_track_f3_crosscoder(backbone, cpath, tokenizer, teacher_device, student_device, out_dir)
    else:
        f3 = {"skipped": "No --core-8b-dir provided"}
    f4 = run_track_f4_epistemic_geometry(teacher, backbone, tokenizer, teacher_device, out_dir)

    report = {
        "model": args.model,
        "track_f1_clt_attribution_graphs": f1,
        "track_f2_counterfactual_subblock_patching": f2,
        "track_f3_model_diff_crosscoder": f3,
        "track_f4_pre_answer_epistemic_geometry": f4,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    (out_dir / "frontier_mechinterp_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[FRONTIER MECHINTERP DONE] Saved -> {out_dir / 'frontier_mechinterp_report.json'} ({(time.time()-t_all)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
