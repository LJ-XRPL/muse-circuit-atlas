#!/usr/bin/env python3
"""
Muse-Glimmer-1.5-30B Deep Anatomy Suite (Scans A, B, and C).

Three no-surgery mechanistic scans designed to run back-to-back on a single 96GB GH200
(saving each sub-stage incrementally so zero work is ever lost):

  Scan A (`a`): Industry Verticals + 1,664-Head Gate Atlas + Residual-Stream SVD +
                Simultaneous Multi-Layer Block-Ablation across 5 English verticals
                (fin_markets, fin_insurance, healthcare, legal_gov, energy_physics)
                + control_generic (FineWeb-Edu).

  Scan B (`b`): 52-Layer Tuned Lens (low-rank residual translators trained on ~6,000+
                diverse non-BOS tokens against frozen Muse 30B, evaluated on held-out
                verticals in unbiased KL bits) + `reasoning_effort` (`low` vs `xhigh`)
                circuit diff measured strictly on generated reasoning tokens.

  Scan C (`c`): Concept Microscope — TopK Sparse Transcoders (6656 -> 8192, k=64)
                trained on L22 (Run 1's most disjoint layer) and L38 (late core) over
                ~100k+ non-BOS tokens with sequence-level held-out R^2 per vertical,
                dead-feature tracking, and vertical-exclusive monosemantic feature
                readouts with exact top-activating text snippets.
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
from safetensors.torch import save_file as save_safetensors

from muse30b_circuit_atlas import (
    DEFAULT_MODEL,
    _dedup_texts,
    _finite_or_none,
    check_no_meta_or_disk_offload,
    get_layer_types,
    get_lm_head,
    get_text_backbone,
    jaccard_topk,
    load_muse_model,
)

VERTICALS = [
    "fin_markets",
    "fin_insurance",
    "healthcare",
    "legal_gov",
    "energy_physics",
    "control_generic",
]


# ---------------------------------------------------------------------------
# Industry Vertical Loaders (Parquet-native, ungated, raw natural text, no prefixes!)
# ---------------------------------------------------------------------------

def load_vertical_texts(vertical: str, n_total: int, seed: int = 42) -> Tuple[List[str], str]:
    rng = np.random.default_rng(seed)
    texts: List[str] = []
    source = ""

    if vertical == "fin_markets":
        source = "sujet-ai/Sujet-Finance-Instruct-177k"
        ds = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train", streaming=True)
        for r in ds:
            u = str(r.get("user_prompt", "") or r.get("inputs", "") or "").strip()
            a = str(r.get("answer", "") or "").strip()
            if u and a:
                texts.append(f"{u}\n\n{a}")
            if len(texts) >= n_total * 3:
                break

    elif vertical == "fin_insurance":
        source = "Bitext/Bitext-insurance-llm-chatbot-training-dataset"
        ds = load_dataset("Bitext/Bitext-insurance-llm-chatbot-training-dataset", split="train", streaming=True)
        for r in ds:
            q = str(r.get("instruction", "") or "").strip()
            a = str(r.get("response", "") or "").strip()
            if q and a:
                texts.append(f"{q}\n\n{a}")
            if len(texts) >= n_total * 3:
                break

    elif vertical == "healthcare":
        source = "openlifescienceai/medmcqa"
        ds = load_dataset("openlifescienceai/medmcqa", split="train", streaming=True)
        for r in ds:
            q = str(r.get("question", "") or "").strip()
            exp = str(r.get("exp", "") or "").strip()
            if q and len(exp) > 40:
                texts.append(f"{q}\n\n{exp}")
            if len(texts) >= n_total * 3:
                break

    elif vertical == "legal_gov":
        source = "coastalcph/lex_glue:ledgar"
        ds = load_dataset("coastalcph/lex_glue", "ledgar", split="train", streaming=True)
        for r in ds:
            t = str(r.get("text", "") or "").strip()
            if len(t) > 120:
                texts.append(t)
            if len(texts) >= n_total * 3:
                break

    elif vertical == "energy_physics":
        source = "camel-ai/physics"
        ds = load_dataset("camel-ai/physics", split="train", streaming=True)
        for r in ds:
            m1 = str(r.get("message_1", "") or "").strip()
            m2 = str(r.get("message_2", "") or "").strip()
            if m1 and m2:
                texts.append(f"{m1}\n\n{m2}")
            if len(texts) >= n_total * 3:
                break

    elif vertical == "control_generic":
        source = "HuggingFaceFW/fineweb-edu:sample-10BT"
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for r in ds:
            t = str(r.get("text", "") or "").strip()
            if len(t) > 200:
                texts.append(t)
            if len(texts) >= n_total * 3:
                break
    else:
        raise ValueError(f"Unknown vertical: {vertical}")

    texts = _dedup_texts(texts)
    if len(texts) < n_total:
        raise RuntimeError(f"Vertical '{vertical}' ({source}) yielded {len(texts)} unique texts (< {n_total}).")
    idx = rng.permutation(len(texts))[:n_total]
    return [texts[i] for i in idx], source


def load_all_verticals(cal_samples: int, eval_samples: int, seed: int = 42):
    splits: Dict[str, Tuple[List[str], List[str]]] = {}
    sources: Dict[str, str] = {}
    for v in VERTICALS:
        texts, src = load_vertical_texts(v, cal_samples + eval_samples, seed=seed)
        splits[v] = (texts[:cal_samples], texts[cal_samples:cal_samples + eval_samples])
        sources[v] = src
        print(f"[verticals] {v:16s} ({src}): cal={cal_samples}, eval={eval_samples}", flush=True)
    return splits, sources


def _non_bos_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Boolean mask of valid tokens EXCLUDING the first non-pad position (BOS/attention sink)."""
    m = attention_mask.bool().clone()
    if m.shape[1] == 0:
        return m
    # Works for both left-padding and right-padding: find first True per row and clear it
    first_pos = m.int().argmax(dim=1)
    rows = torch.arange(m.shape[0], device=m.device)
    has_any = m.any(dim=1)
    m[rows[has_any], first_pos[has_any]] = False
    return m


# ---------------------------------------------------------------------------
# Scan A: Industry Verticals + 1,664-Head Gate Atlas + Residual SVD + Block-Ablation
# ---------------------------------------------------------------------------

def _svd_energy_dims(mat: torch.Tensor) -> Dict[str, int]:
    """Compute how many singular dimensions explain 50/80/90/95/99% of centered variance."""
    if mat.shape[0] < 2:
        return {"n_tokens": int(mat.shape[0]), "d50": 1, "d80": 1, "d90": 1, "d95": 1, "d99": 1}
    centered = mat.float() - mat.float().mean(dim=0, keepdim=True)
    s2 = torch.linalg.svdvals(centered) ** 2
    tot = float(s2.sum().item())
    if tot <= 1e-12:
        return {"n_tokens": int(mat.shape[0]), "d50": 1, "d80": 1, "d90": 1, "d95": 1, "d99": 1}
    cum = torch.cumsum(s2, dim=0) / tot
    out = {"n_tokens": int(mat.shape[0])}
    for pct, key in [(0.50, "d50"), (0.80, "d80"), (0.90, "d90"), (0.95, "d95"), (0.99, "d99")]:
        hits = torch.nonzero(cum >= pct, as_tuple=False)
        out[key] = int(hits[0].item()) + 1 if hits.numel() > 0 else int(s2.numel())
    return out


@torch.no_grad()
def run_scan_a(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    sources: Dict[str, str],
    out_dir: Path,
    max_seq_len: int = 768,
    batch_size: int = 2,
    block_ablate_samples: int = 16,
):
    print("\n================ SCAN A: INDUSTRY VERTICALS + 1,664 HEADS + RESIDUAL SVD + BLOCK-ABLATION ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    num_layers = len(layers)
    inter_size = layers[0].mlp.down_proj.in_features
    hidden_size = layers[0].mlp.down_proj.out_features
    text_cfg = getattr(model.config, "text_config", model.config)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 32))
    head_dim = int(getattr(text_cfg, "head_dim", 128))
    if not hasattr(layers[0].self_attn, "gate_proj"):
        raise RuntimeError("Expected self_attn.gate_proj on Muse-Glimmer layers.")
    if layers[0].self_attn.gate_proj.out_features != num_heads * head_dim:
        raise RuntimeError(
            f"gate_proj out_features ({layers[0].self_attn.gate_proj.out_features}) != {num_heads}*{head_dim}."
        )
    layer_types = get_layer_types(model.config, num_layers)
    first_device = next(backbone.parameters()).device

    wanda_by_v: Dict[str, torch.Tensor] = {}
    resid_rms_by_v: Dict[str, torch.Tensor] = {}
    head_gate_by_v: Dict[str, torch.Tensor] = {}
    svd_by_v: Dict[str, List[Dict[str, int]]] = {}
    mean_delta_ctrl: Optional[torch.Tensor] = None

    for v in VERTICALS:
        vt0 = time.time()
        cal_texts = splits[v][0]
        mlp_sq = [torch.zeros(inter_size, dtype=torch.float64) for _ in range(num_layers)]
        mlp_tok = [0] * num_layers
        resid_sq = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(num_layers)]
        resid_tok = [0] * num_layers
        head_gate_sum = [torch.zeros(num_heads, dtype=torch.float64) for _ in range(num_layers)]
        head_gate_tok = [0] * num_layers
        collect_delta = (v == "control_generic")
        delta_sum = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(num_layers)] if collect_delta else []
        layer_in_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        # Sample up to ~1,536 diverse non-BOS token vectors per layer for true high-rank SVD!
        svd_samples: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        collect_svd = v in ("control_generic", "fin_markets", "healthcare")

        handles = []
        cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
        tokenizer.padding_side = "left"

        try:
            for lid, layer in enumerate(layers):
                if collect_delta:
                    def make_pre(idx: int):
                        def _h(_m, inp, kw):
                            x = (inp[0] if inp else kw["hidden_states"]).detach()
                            m = cur_mask["mask"]
                            layer_in_cache[idx] = x[m.to(x.device)].float() if m is not None else x.reshape(-1, x.shape[-1]).float()
                        return _h
                    handles.append(layer.register_forward_pre_hook(make_pre(lid), with_kwargs=True))

                def make_mlp_pre(idx: int):
                    def _h(_m, inp):
                        x = inp[0].detach()
                        m = cur_mask["mask"]
                        x = x[m.to(x.device)] if m is not None else x.reshape(-1, x.shape[-1])
                        if x.numel() > 0:
                            mlp_sq[idx] += (x.float() ** 2).sum(dim=0).double().cpu()
                            mlp_tok[idx] += x.shape[0]
                    return _h
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_mlp_pre(lid)))

                def make_gate(idx: int):
                    def _h(_m, _inp, out):
                        g = torch.sigmoid(out.detach().float())
                        m = cur_mask["mask"]
                        g = g[m.to(g.device)] if m is not None else g.reshape(-1, g.shape[-1])
                        if g.numel() > 0:
                            g_heads = g.view(-1, num_heads, head_dim).mean(dim=-1)
                            head_gate_sum[idx] += g_heads.double().sum(dim=0).cpu()
                            head_gate_tok[idx] += g_heads.shape[0]
                    return _h
                handles.append(layer.self_attn.gate_proj.register_forward_hook(make_gate(lid)))

                def make_out(idx: int):
                    def _h(_m, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h = h.detach()
                        m = cur_mask["mask"]
                        hv = h[m.to(h.device)].float() if m is not None else h.reshape(-1, h.shape[-1]).float()
                        if hv.numel() > 0:
                            resid_sq[idx] += (hv ** 2).sum(dim=0).double().cpu()
                            resid_tok[idx] += hv.shape[0]
                            if collect_svd:
                                # Take up to 16 evenly-spaced non-BOS tokens per batch -> ~1,500 tokens total
                                step = max(1, hv.shape[0] // 16)
                                svd_samples[idx].append(hv[::step][:16].cpu())
                            if collect_delta and layer_in_cache[idx] is not None and layer_in_cache[idx].shape == hv.shape:
                                delta_sum[idx] += (hv - layer_in_cache[idx].to(hv.device)).double().sum(dim=0).cpu()
                        layer_in_cache[idx] = None
                    return _h
                handles.append(layer.register_forward_hook(make_out(lid)))

            for start in range(0, len(cal_texts), batch_size):
                enc = tokenizer(
                    cal_texts[start:start + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                )
                ids = enc["input_ids"].to(first_device)
                mask = enc["attention_mask"].to(first_device)
                # Exclude BOS/position-0 attention sink from all statistics and mean-delta!
                cur_mask["mask"] = _non_bos_mask(mask)
                backbone(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if any(t == 0 for t in head_gate_tok) or any(t == 0 for t in mlp_tok):
            raise RuntimeError(f"Zero non-BOS tokens recorded for '{v}' (min_gate={min(head_gate_tok)}, min_mlp={min(mlp_tok)}).")

        wanda = torch.zeros((num_layers, inter_size), dtype=torch.float32)
        resid_rms = torch.zeros((num_layers, hidden_size), dtype=torch.float32)
        head_gates = torch.zeros((num_layers, num_heads), dtype=torch.float32)
        svd_layers = []
        for lid, layer in enumerate(layers):
            rms = torch.sqrt(mlp_sq[lid] / float(mlp_tok[lid])).float()
            w_col = torch.linalg.vector_norm(layer.mlp.down_proj.weight.detach().cpu().float(), ord=2, dim=0)
            wanda[lid] = rms * w_col
            resid_rms[lid] = torch.sqrt(resid_sq[lid] / float(resid_tok[lid])).float()
            head_gates[lid] = (head_gate_sum[lid] / float(head_gate_tok[lid])).float()
            if collect_svd:
                svd_layers.append(_svd_energy_dims(torch.cat(svd_samples[lid], dim=0)))

        wanda_by_v[v] = wanda
        resid_rms_by_v[v] = resid_rms
        head_gate_by_v[v] = head_gates
        if collect_svd:
            svd_by_v[v] = svd_layers
        if collect_delta:
            mean_delta_ctrl = torch.stack(
                [(delta_sum[lid] / float(resid_tok[lid])).float() for lid in range(num_layers)], dim=0
            )
        print(f"[scan-a] Profiled '{v}' in {time.time() - vt0:.1f}s", flush=True)

    # Pairwise MLP & Residual Jaccard across industry verticals
    mlp_jaccard_25 = {}
    resid_jaccard_40 = {}
    for i, v1 in enumerate(VERTICALS):
        for v2 in VERTICALS[i + 1:]:
            mj = [jaccard_topk(wanda_by_v[v1][l], wanda_by_v[v2][l], 0.25) for l in range(num_layers)]
            rj = [jaccard_topk(resid_rms_by_v[v1][l], resid_rms_by_v[v2][l], 0.40) for l in range(num_layers)]
            mlp_jaccard_25[f"{v1}__vs__{v2}"] = {
                "mean": round(float(np.mean(mj)), 4),
                "early": round(float(np.mean(mj[:17])), 4),
                "mid": round(float(np.mean(mj[17:34])), 4),
                "late": round(float(np.mean(mj[34:])), 4),
            }
            resid_jaccard_40[f"{v1}__vs__{v2}"] = round(float(np.mean(rj)), 4)

    all_gates = torch.stack([head_gate_by_v[v] for v in VERTICALS[:5]], dim=0)
    mean_head_gate = all_gates.mean(dim=0)
    std_head_gate = all_gates.std(dim=0)
    top_var_heads = []
    for idx in torch.topk(std_head_gate.reshape(-1), 15).indices.tolist():
        lid, hid = divmod(idx, num_heads)
        top_var_heads.append({
            "layer": lid,
            "head": hid,
            "layer_type": layer_types[lid],
            "std_across_verticals": round(float(std_head_gate[lid, hid].item()), 4),
            "gates": {v: round(float(head_gate_by_v[v][lid, hid].item()), 4) for v in VERTICALS[:5]},
        })

    # Save Scan A profiling outputs BEFORE block-ablation (incremental checkpoint!)
    flat_st = {}
    for v in VERTICALS:
        flat_st[f"{v}__wanda_mlp"] = wanda_by_v[v].contiguous()
        flat_st[f"{v}__resid_rms"] = resid_rms_by_v[v].contiguous()
        flat_st[f"{v}__head_gates"] = head_gate_by_v[v].contiguous()
    save_safetensors(flat_st, str(out_dir / "scan_a_scores.safetensors"))

    summary_a = {
        "verticals": VERTICALS,
        "sources": sources,
        "mlp_top25_jaccard": mlp_jaccard_25,
        "resid_top40_jaccard": resid_jaccard_40,
        "head_gate_atlas": {
            "total_heads": num_layers * num_heads,
            "dead_heads_lt_005": int((mean_head_gate < 0.05).sum().item()),
            "quiet_heads_lt_010": int((mean_head_gate < 0.10).sum().item()),
            "active_heads_gt_035": int((mean_head_gate > 0.35).sum().item()),
            "top_vertical_varying_heads": top_var_heads,
        },
        "residual_svd_dims": svd_by_v,
        "simultaneous_block_ablation_delta_nll": None,
    }
    (out_dir / "scan_a_verticals.json").write_text(json.dumps(summary_a, indent=2, allow_nan=False), encoding="utf-8")

    # Simultaneous Multi-Layer Block-Ablation: Quiet Zone vs Mid-Deck vs Late-Deck
    print("[scan-a] Running simultaneous block-ablation (Quiet Zone vs Mid-Deck vs Late-Deck)...", flush=True)
    block_configs = {
        "quiet_4_L12_15": [12, 13, 14, 15],
        "quiet_8_L10_17": list(range(10, 18)),
        "quiet_12_L08_19": list(range(8, 20)),
        "mid_4_L24_27": [24, 25, 26, 27],
        "mid_8_L22_29": list(range(22, 30)),
        "late_4_L38_41": [38, 39, 40, 41],
        "late_8_L36_43": list(range(36, 44)),
        "global_4_quiet": [7, 11, 15, 19],
    }

    tokenizer.padding_side = "right"
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {}
    for v in VERTICALS:
        ev_texts = splits[v][1][:block_ablate_samples]
        bs_list = []
        for s in range(0, len(ev_texts), batch_size):
            enc = tokenizer(ev_texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512)
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            if ids.shape[1] < 2:
                continue
            labels = ids.clone()
            labels[mask == 0] = -100
            vtok = int((labels[:, 1:] != -100).sum().item())
            if vtok > 0:
                bs_list.append((ids, mask, labels, vtok))
        eval_batches[v] = bs_list

    def _eval_nll(batches) -> float:
        tot_nll, tot_tok = 0.0, 0
        for ids, mask, labels, vtok in batches:
            out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            tot_nll += float(out.loss.item()) * vtok
            tot_tok += vtok
            del out
        return tot_nll / max(tot_tok, 1)

    base_nlls = {v: _eval_nll(eval_batches[v]) for v in VERTICALS}
    block_results: Dict[str, Dict[str, Optional[float]]] = {}
    assert mean_delta_ctrl is not None

    for bname, layer_list in block_configs.items():
        b_handles = []
        in_bufs: Dict[int, Optional[torch.Tensor]] = {l: None for l in layer_list}
        for lid in layer_list:
            dvec = mean_delta_ctrl[lid]
            def mk_pre(idx: int):
                def _p(_m, inp, kw):
                    in_bufs[idx] = inp[0] if inp else kw["hidden_states"]
                return _p
            def mk_post(idx: int, dv: torch.Tensor):
                def _q(_m, _inp, out):
                    orig = out[0] if isinstance(out, tuple) else out
                    xin = in_bufs[idx].to(device=orig.device, dtype=orig.dtype)
                    rep = xin + dv.to(device=orig.device, dtype=orig.dtype).view(1, 1, -1)
                    if orig.shape[1] > 1:
                        rep = torch.cat([orig[:, :1, :], rep[:, 1:, :]], dim=1)
                    else:
                        rep = orig
                    return (rep,) + out[1:] if isinstance(out, tuple) else rep
                return _q
            b_handles.append(layers[lid].register_forward_pre_hook(mk_pre(lid), with_kwargs=True))
            b_handles.append(layers[lid].register_forward_hook(mk_post(lid, dvec)))
        try:
            row = {}
            for v in VERTICALS:
                row[v] = _finite_or_none(_eval_nll(eval_batches[v]) - base_nlls[v], 4)
            block_results[bname] = row
            print(f"[block-ablate] {bname:18s}: {row}", flush=True)
        finally:
            for h in b_handles:
                h.remove()

    summary_a["base_nlls"] = {k: _finite_or_none(v, 4) for k, v in base_nlls.items()}
    summary_a["simultaneous_block_ablation_delta_nll"] = block_results
    (out_dir / "scan_a_verticals.json").write_text(json.dumps(summary_a, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[scan-a] Done in {time.time() - t0:.1f}s -> {out_dir / 'scan_a_verticals.json'}", flush=True)


# ---------------------------------------------------------------------------
# Scan B: 52-Layer Tuned Lens + reasoning_effort (low vs xhigh) Circuit Diff
# ---------------------------------------------------------------------------

class LowRankTunedTranslator(nn.Module):
    """Identity-initialized low-rank residual translator h + U(V(h)) + b for Tuned Lens."""
    def __init__(self, hidden_size: int, rank: int = 16):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=True)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.down(h))


def run_scan_b(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    out_dir: Path,
    train_steps: int = 200,
):
    print("\n================ SCAN B: 52-LAYER TUNED LENS + REASONING EFFORT (low vs xhigh) DIFF ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    num_layers = len(layers)
    hidden_size = layers[0].mlp.down_proj.out_features
    lm_head = get_lm_head(model)
    norm = getattr(backbone, "norm", None)
    if lm_head is None or norm is None:
        raise RuntimeError("Scan B requires lm_head and backbone.norm.")

    text_cfg = getattr(model.config, "text_config", model.config)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 32))
    head_dim = int(getattr(text_cfg, "head_dim", 128))
    first_device = next(backbone.parameters()).device
    norm_dev = next(norm.parameters()).device
    norm_dt = next(norm.parameters()).dtype
    head_dev = next(lm_head.parameters()).device
    head_dt = next(lm_head.parameters()).dtype

    # 1. Harvest diverse non-BOS token states across all 52 layers (~3,000+ train tokens, ~500 eval tokens/vertical)
    def _harvest_diverse_states(texts: List[str], stride: int = 12) -> List[torch.Tensor]:
        bufs: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        handles = []
        cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
        tokenizer.padding_side = "right"
        try:
            for lid, layer in enumerate(layers):
                def mk_h(idx: int):
                    def _h(_m, _inp, out):
                        h = (out[0] if isinstance(out, tuple) else out).detach()
                        m = cur_mask["mask"]
                        hv = h[m.to(h.device)][::stride].to(torch.bfloat16).cpu()
                        if hv.numel() > 0:
                            bufs[idx].append(hv)
                    return _h
                handles.append(layer.register_forward_hook(mk_h(lid)))
            with torch.no_grad():
                for s in range(0, len(texts), 2):
                    enc = tokenizer(texts[s:s + 2], return_tensors="pt", padding=True, truncation=True, max_length=384)
                    ids = enc["input_ids"].to(first_device)
                    mask = enc["attention_mask"].to(first_device)
                    cur_mask["mask"] = _non_bos_mask(mask)
                    backbone(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return [torch.cat(bufs[l], dim=0) for l in range(num_layers)]

    mixed_train = []
    for v in VERTICALS:
        mixed_train.extend(splits[v][0][:32])  # 192 sequences -> ~4,500+ diverse non-BOS token states
    print(f"[tuned-lens] Harvesting diverse non-BOS 52-layer states on {len(mixed_train)} sequences...", flush=True)
    tr_states = _harvest_diverse_states(mixed_train, stride=10)
    n_tr_tok = tr_states[0].shape[0]
    print(f"[tuned-lens] Harvested {n_tr_tok} training tokens per layer.", flush=True)

    def _logits_from_h(h_fp32: torch.Tensor) -> torch.Tensor:
        hn = norm(h_fp32.to(device=norm_dev, dtype=norm_dt))
        logits = lm_head(hn.to(device=head_dev, dtype=head_dt)).float()
        if softcap and softcap > 0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        return logits

    # Precompute teacher top-64 truncated log-probs or full log-probs in batches to stay low-VRAM
    # Compute full teacher log-probs on CPU in float16 (4500 * 202k * 2B = ~1.8 GB CPU RAM)
    tr_final_lp_chunks = []
    with torch.no_grad():
        for s in range(0, n_tr_tok, 128):
            lp = F.log_softmax(_logits_from_h(tr_states[-1][s:s + 128].float()), dim=-1)
            tr_final_lp_chunks.append(lp.to(torch.float16).cpu())
    tr_final_lp_cpu = torch.cat(tr_final_lp_chunks, dim=0)

    translators: List[Optional[LowRankTunedTranslator]] = [None] * num_layers
    print(f"[tuned-lens] Fitting 51 low-rank (r=16) translators ({train_steps} steps each)...", flush=True)
    for lid in range(num_layers - 1):
        tr_mod = LowRankTunedTranslator(hidden_size, rank=16).to(head_dev)
        opt = torch.optim.AdamW(tr_mod.parameters(), lr=3e-3, weight_decay=2e-2)
        x_cpu = tr_states[lid]
        for _step in range(train_steps):
            idx = torch.randint(0, n_tr_tok, (64,))
            xb = x_cpu[idx].to(device=head_dev, dtype=torch.float32)
            t_lp = tr_final_lp_cpu[idx].to(device=head_dev, dtype=torch.float32)
            t_p = t_lp.exp()
            lp = F.log_softmax(_logits_from_h(tr_mod(xb)), dim=-1)
            kl = (t_p * (t_lp - lp)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            kl.backward()
            opt.step()
        tr_mod.eval()
        translators[lid] = tr_mod.cpu()
        del opt
        if (lid + 1) % 13 == 0:
            print(f"[tuned-lens] Fitted {lid + 1}/51 translators ({time.time() - t0:.1f}s)", flush=True)

    del tr_states, tr_final_lp_cpu, tr_final_lp_chunks
    gc.collect()
    torch.cuda.empty_cache()

    tuned_eval = {}
    for v in ["fin_markets", "healthcare", "legal_gov", "control_generic"]:
        ev_states = _harvest_diverse_states(splits[v][1][:24], stride=8)
        n_ev = ev_states[0].shape[0]
        raw_bits, tuned_bits, tuned_top1 = [], [], []
        with torch.no_grad():
            f_lp_list = [F.log_softmax(_logits_from_h(ev_states[-1][s:s + 128].float()), dim=-1).cpu() for s in range(0, n_ev, 128)]
            f_lp_all = torch.cat(f_lp_list, dim=0)
            for lid in range(num_layers):
                tr_m = translators[lid].to(head_dev) if translators[lid] is not None else None
                kl_raw_sum, kl_t_sum, t1_sum = 0.0, 0.0, 0.0
                for s in range(0, n_ev, 128):
                    xb = ev_states[lid][s:s + 128].to(device=head_dev, dtype=torch.float32)
                    flp = f_lp_all[s:s + 128].to(head_dev)
                    fp = flp.exp()
                    lp_raw = F.log_softmax(_logits_from_h(xb), dim=-1)
                    kl_raw_sum += float((fp * (flp - lp_raw)).sum(dim=-1).sum().item())

                    xh = tr_m(xb) if tr_m is not None else xb
                    lp_t = F.log_softmax(_logits_from_h(xh), dim=-1)
                    kl_t_sum += float((fp * (flp - lp_t)).sum(dim=-1).sum().item())
                    t1_sum += float((lp_t.argmax(dim=-1) == flp.argmax(dim=-1)).float().sum().item())
                if tr_m is not None:
                    tr_m.cpu()
                raw_bits.append(_finite_or_none(max(kl_raw_sum / n_ev / math.log(2.0), 0.0), 3))
                tuned_bits.append(_finite_or_none(max(kl_t_sum / n_ev / math.log(2.0), 0.0), 3))
                tuned_top1.append(_finite_or_none(t1_sum / n_ev, 4))
        tuned_eval[v] = {
            "n_eval_tokens": n_ev,
            "raw_logit_lens_kl_bits": raw_bits,
            "tuned_lens_kl_bits": tuned_bits,
            "tuned_lens_top1": tuned_top1,
        }
    del translators
    gc.collect()
    torch.cuda.empty_cache()

    # Save Tuned Lens results immediately before reasoning diff!
    summary_b = {
        "tuned_lens": tuned_eval,
        "reasoning_effort_diff": None,
    }
    (out_dir / "scan_b_tuned_lens_and_reasoning.json").write_text(
        json.dumps(summary_b, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[tuned-lens] Saved Tuned Lens results ({time.time() - t0:.1f}s)", flush=True)

    # 2. reasoning_effort ("low" vs "xhigh") Circuit Diff: generate FIRST (no hooks), then replay on GENERATED tokens ONLY!
    print("[reasoning-diff] Generating 'low' vs 'xhigh' traces (no hooks), then replaying on generated tokens only...", flush=True)
    hard_prompts = (
        [splits["fin_markets"][1][i][:500] for i in range(min(6, len(splits["fin_markets"][1])))]
        + [splits["healthcare"][1][i][:500] for i in range(min(6, len(splits["healthcare"][1])))]
        + [splits["energy_physics"][1][i][:500] for i in range(min(6, len(splits["energy_physics"][1])))]
    )

    def _render_prompts(effort: str) -> List[str]:
        out = []
        for p in hard_prompts:
            msgs = [{"role": "user", "content": p}]
            txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort
            )
            out.append(txt)
        return out

    low_prompts = _render_prompts("low")
    xhigh_prompts = _render_prompts("xhigh")
    if low_prompts[0] == xhigh_prompts[0]:
        raise RuntimeError(
            "Chat template rendered identical prompts for reasoning_effort='low' and 'xhigh'! "
            "Check tokenizer chat_template support."
        )

    def _generate_and_profile_effort(prompts: List[str], effort: str):
        # Step 2a: Generate traces cleanly with ZERO hooks attached
        tokenizer.padding_side = "left"
        replays: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        eos_id = tokenizer.eos_token_id
        with torch.no_grad():
            for s in range(0, len(prompts), 2):
                enc = tokenizer(
                    prompts[s:s + 2],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                    add_special_tokens=False,
                )
                ids = enc["input_ids"].to(first_device)
                pmask = enc["attention_mask"].to(first_device)
                prompt_len = ids.shape[1]
                gen = model.generate(
                    input_ids=ids,
                    attention_mask=pmask,
                    max_new_tokens=96,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
                gen_part = gen[:, prompt_len:]
                # Build exact generated-token mask (valid up to and including first EOS, never relying on pad!=eos)
                gen_valid = torch.ones_like(gen_part, dtype=torch.bool)
                if eos_id is not None:
                    is_eos = (gen_part == eos_id)
                    after_eos = is_eos.cumsum(dim=1) > 1
                    gen_valid = ~after_eos
                full_attn_mask = torch.cat([pmask.bool(), gen_valid], dim=1).long()
                meas_mask = torch.cat([torch.zeros_like(pmask, dtype=torch.bool), gen_valid], dim=1)
                replays.append((gen.cpu(), full_attn_mask.cpu(), meas_mask.cpu()))

        # Step 2b: Attach hooks and run clean uncached forward pass measuring ONLY generated tokens!
        mlp_norm = [torch.zeros(1, dtype=torch.float64) for _ in range(num_layers)]
        mlp_cnt = [0] * num_layers
        gate_heads = [torch.zeros(num_heads, dtype=torch.float64) for _ in range(num_layers)]
        gate_cnt = [0] * num_layers
        handles = []
        cur_meas: Dict[str, Optional[torch.Tensor]] = {"mask": None}

        try:
            for lid, layer in enumerate(layers):
                def mk_m(idx: int):
                    def _h(_m, _inp, out):
                        o = (out[0] if isinstance(out, tuple) else out).detach().float()
                        m = cur_meas["mask"]
                        ov = o[m.to(o.device)]
                        if ov.numel() > 0:
                            mlp_norm[idx] += torch.linalg.vector_norm(ov, ord=2, dim=-1).double().sum().cpu()
                            mlp_cnt[idx] += ov.shape[0]
                    return _h
                handles.append(layer.mlp.register_forward_hook(mk_m(lid)))

                def mk_g(idx: int):
                    def _h(_m, _inp, out):
                        g = torch.sigmoid(out.detach().float())
                        m = cur_meas["mask"]
                        gv = g[m.to(g.device)]
                        if gv.numel() > 0:
                            gh = gv.view(-1, num_heads, head_dim).mean(dim=-1)
                            gate_heads[idx] += gh.double().sum(dim=0).cpu()
                            gate_cnt[idx] += gh.shape[0]
                    return _h
                handles.append(layer.self_attn.gate_proj.register_forward_hook(mk_g(lid)))

            with torch.no_grad():
                for gen_cpu, attn_cpu, meas_cpu in replays:
                    cur_meas["mask"] = meas_cpu.to(first_device)
                    backbone(
                        input_ids=gen_cpu.to(first_device),
                        attention_mask=attn_cpu.to(first_device),
                        use_cache=False,
                    )
        finally:
            for h in handles:
                h.remove()

        print(f"[reasoning-diff] '{effort}' measured on {mlp_cnt[0]} generated tokens.", flush=True)
        m_vec = [float(mlp_norm[l].item() / max(mlp_cnt[l], 1)) for l in range(num_layers)]
        g_mat = torch.stack([(gate_heads[l] / max(gate_cnt[l], 1)).float() for l in range(num_layers)], dim=0)
        return m_vec, g_mat, int(mlp_cnt[0])

    low_m, low_g, low_toks = _generate_and_profile_effort(low_prompts, "low")
    xhigh_m, xhigh_g, xhigh_toks = _generate_and_profile_effort(xhigh_prompts, "xhigh")
    g_diff = xhigh_g - low_g
    layer_gate_shift = g_diff.mean(dim=-1).tolist()
    mlp_rel_shift = [(xh - lo) / max(lo, 1e-6) for xh, lo in zip(xhigh_m, low_m)]

    top_reasoning_heads = []
    for idx in torch.topk(g_diff.reshape(-1), 15).indices.tolist():
        lid, hid = divmod(idx, num_heads)
        top_reasoning_heads.append({
            "layer": lid,
            "head": hid,
            "low_gate": round(float(low_g[lid, hid].item()), 4),
            "xhigh_gate": round(float(xhigh_g[lid, hid].item()), 4),
            "delta": round(float(g_diff[lid, hid].item()), 4),
        })

    summary_b["reasoning_effort_diff"] = {
        "low_generated_tokens": low_toks,
        "xhigh_generated_tokens": xhigh_toks,
        "layer_mlp_rel_shift_xhigh_vs_low": [_finite_or_none(v, 5) for v in mlp_rel_shift],
        "layer_gate_mean_shift_xhigh_vs_low": [_finite_or_none(v, 5) for v in layer_gate_shift],
        "top_15_xhigh_activated_heads": top_reasoning_heads,
    }
    (out_dir / "scan_b_tuned_lens_and_reasoning.json").write_text(
        json.dumps(summary_b, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[scan-b] Done in {time.time() - t0:.1f}s -> {out_dir / 'scan_b_tuned_lens_and_reasoning.json'}", flush=True)


# ---------------------------------------------------------------------------
# Scan C: Concept Microscope — TopK Transcoders on L22 and L38
# ---------------------------------------------------------------------------

class TopKTranscoder(nn.Module):
    """Sparse TopK Transcoder mapping MLP input (H) -> sparse features (D) -> MLP output (H)."""
    def __init__(self, hidden_size: int, dict_size: int = 8192, k: int = 64):
        super().__init__()
        self.k = k
        self.b_in = nn.Parameter(torch.zeros(hidden_size))
        self.enc = nn.Linear(hidden_size, dict_size, bias=True)
        self.dec = nn.Linear(dict_size, hidden_size, bias=True)
        nn.init.kaiming_uniform_(self.enc.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.enc.weight.T, dim=0))
            self.enc.bias.zero_()
            self.dec.bias.zero_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x - self.b_in))
        vals, idx = torch.topk(pre, self.k, dim=-1)
        sparse = torch.zeros_like(pre)
        sparse.scatter_(-1, idx, vals)
        return sparse

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.dec(z), z


def _train_and_eval_one_transcoder(
    lid: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_ev: torch.Tensor,
    y_ev: torch.Tensor,
    ev_vids: np.ndarray,
    ev_meta: List[Tuple[str, str]],
    dict_size: int,
    k_active: int,
    train_steps: int,
    device: torch.device,
    out_dir: Path,
) -> dict:
    lt0 = time.time()
    n_tr = x_tr.shape[0]
    n_ev = x_ev.shape[0]
    hidden_size = x_tr.shape[1]

    tc = TopKTranscoder(hidden_size, dict_size=dict_size, k=k_active).to(device)
    with torch.no_grad():
        tc.b_in.copy_(x_tr[:8192].float().mean(dim=0).to(device))
        tc.dec.bias.copy_(y_tr[:8192].float().mean(dim=0).to(device))

    opt = torch.optim.AdamW(tc.parameters(), lr=1e-3, weight_decay=0.0)
    bs = 1024
    for _step in range(train_steps):
        idx = torch.randint(0, n_tr, (bs,))
        xb = x_tr[idx].to(device=device, dtype=torch.float32)
        yb = y_tr[idx].to(device=device, dtype=torch.float32)
        yhat, _ = tc(xb)
        loss = F.mse_loss(yhat, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            tc.dec.weight.copy_(F.normalize(tc.dec.weight, dim=0))

    tc.eval()
    per_vertical_r2 = {}
    feat_sum = torch.zeros((len(VERTICALS), dict_size), dtype=torch.float64)
    feat_fired = torch.zeros(dict_size, dtype=torch.bool)
    feat_cnt = np.bincount(ev_vids, minlength=len(VERTICALS))

    with torch.no_grad():
        # Evaluate held-out R^2 per vertical + overall + dead feature fraction
        sq_err_v = np.zeros(len(VERTICALS), dtype=np.float64)
        sum_y_v = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(len(VERTICALS))]
        sum_y2_v = np.zeros(len(VERTICALS), dtype=np.float64)

        for s in range(0, n_ev, 2048):
            xb = x_ev[s:s + 2048].to(device=device, dtype=torch.float32)
            yb = y_ev[s:s + 2048].to(device=device, dtype=torch.float32)
            yh, z = tc(xb)
            z_cpu = z.cpu()
            feat_fired |= (z_cpu > 0).any(dim=0)
            vb = ev_vids[s:s + 2048]
            err_tok = ((yb - yh) ** 2).sum(dim=-1).double().cpu().numpy()
            y2_tok = (yb ** 2).sum(dim=-1).double().cpu().numpy()
            y_cpu = yb.double().cpu()
            for vi in range(len(VERTICALS)):
                mv = (vb == vi)
                if mv.any():
                    feat_sum[vi] += z_cpu[mv].double().sum(dim=0)
                    sq_err_v[vi] += err_tok[mv].sum()
                    sum_y2_v[vi] += y2_tok[mv].sum()
                    sum_y_v[vi] += y_cpu[mv].sum(dim=0)

        for vi, vname in enumerate(VERTICALS):
            cnt = max(int(feat_cnt[vi]), 1)
            mean_sq = float((sum_y_v[vi] ** 2).sum().item()) / float(cnt)
            var_tot = max(sum_y2_v[vi] - mean_sq, 1e-8)
            per_vertical_r2[vname] = _finite_or_none(1.0 - sq_err_v[vi] / var_tot, 4)

        dead_frac = float((~feat_fired).float().mean().item())
        feat_mean = feat_sum / torch.tensor(np.maximum(feat_cnt, 1), dtype=torch.float64).unsqueeze(1)
        total_mean = feat_mean.sum(dim=0) + 1e-6

        vertical_features = {}
        chosen_feats = set()
        for vi, vname in enumerate(VERTICALS[:5]):
            spec = feat_mean[vi] * (feat_mean[vi] / total_mean)
            top_f = torch.topk(spec, 6).indices.tolist()
            vertical_features[vname] = []
            for fid in top_f:
                chosen_feats.add(fid)
                vertical_features[vname].append({
                    "feature_id": int(fid),
                    "vertical_mean_act": round(float(feat_mean[vi, fid].item()), 4),
                    "exclusivity_share": round(float((feat_mean[vi, fid] / total_mean[fid]).item()), 4),
                    "top_snippets": [],
                })

        chosen_list = sorted(chosen_feats)
        chosen_idx_t = torch.tensor(chosen_list, device=device)
        top_acts: Dict[int, List[Tuple[float, str, str]]] = {fid: [] for fid in chosen_list}
        for s in range(0, n_ev, 2048):
            xb = x_ev[s:s + 2048].to(device=device, dtype=torch.float32)
            z_sub = tc.encode(xb)[:, chosen_idx_t].cpu()
            for ci, fid in enumerate(chosen_list):
                col = z_sub[:, ci]
                k_loc = min(4, col.numel())
                vals, locs = torch.topk(col, k_loc)
                for val, loc in zip(vals.tolist(), locs.tolist()):
                    if val > 0.0:
                        gpos = s + loc
                        top_acts[fid].append((val, ev_meta[gpos][0], ev_meta[gpos][1]))
                top_acts[fid].sort(key=lambda x: x[0], reverse=True)
                top_acts[fid] = top_acts[fid][:4]

        for vname, flist in vertical_features.items():
            for item in flist:
                fid = item["feature_id"]
                item["top_snippets"] = [
                    {"act": round(a, 3), "vertical": vv, "snippet": sn}
                    for a, vv, sn in top_acts[fid]
                ]

    save_safetensors(
        {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in tc.state_dict().items()},
        str(out_dir / f"transcoder_L{lid}.safetensors"),
    )
    print(f"[transcoder] L{lid}: heldout R^2={per_vertical_r2} | dead={dead_frac:.1%} ({time.time() - lt0:.1f}s)", flush=True)
    return {
        "heldout_r2_by_vertical": per_vertical_r2,
        "dead_feature_fraction": _finite_or_none(dead_frac, 4),
        "vertical_exclusive_features": vertical_features,
    }


def run_scan_c(
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    out_dir: Path,
    target_layers: Tuple[int, ...] = (22, 38),
    dict_size: int = 8192,
    k_active: int = 64,
    train_steps: int = 1000,
):
    print(f"\n================ SCAN C: TOPK TRANSCODERS ON LAYERS {target_layers} ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    first_device = next(backbone.parameters()).device

    def _harvest_split(use_eval: bool, max_docs_per_v: int, stride: int):
        mlp_in_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
        mlp_out_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
        tok_meta: List[Tuple[str, str]] = []
        handles = []
        cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
        tokenizer.padding_side = "right"

        try:
            for lid in target_layers:
                def mk_hook(idx: int):
                    def _h(_m, inp, out):
                        x = inp[0].detach()
                        y = (out[0] if isinstance(out, tuple) else out).detach()
                        m = cur_mask["mask"]
                        xv = x[m.to(x.device)][::stride].to(torch.bfloat16).cpu()
                        yv = y[m.to(y.device)][::stride].to(torch.bfloat16).cpu()
                        mlp_in_buf[idx].append(xv)
                        mlp_out_buf[idx].append(yv)
                    return _h
                handles.append(layers[lid].mlp.register_forward_hook(mk_hook(lid)))

            with torch.no_grad():
                for v in VERTICALS:
                    docs = splits[v][1][:max_docs_per_v] if use_eval else splits[v][0][:max_docs_per_v]
                    for text in docs:
                        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=384)
                        ids = enc["input_ids"].to(first_device)
                        mask = enc["attention_mask"].to(first_device)
                        if ids.shape[1] < 2:
                            continue
                        nb_mask = _non_bos_mask(mask)
                        cur_mask["mask"] = nb_mask
                        backbone(input_ids=ids, attention_mask=mask, use_cache=False)

                        id_list = ids[0].tolist()
                        # Positions 1..T-1 match _non_bos_mask(mask) for single right-padded sequence
                        for pos in range(1, len(id_list), stride):
                            lo = max(0, pos - 6)
                            hi = min(len(id_list), pos + 6)
                            snip = tokenizer.decode(id_list[lo:hi], skip_special_tokens=True).replace("\n", " ").strip()
                            tok_meta.append((v, snip[:110]))
        finally:
            for h in handles:
                h.remove()

        xs = {l: torch.cat(mlp_in_buf[l], dim=0) for l in target_layers}
        ys = {l: torch.cat(mlp_out_buf[l], dim=0) for l in target_layers}
        for l in target_layers:
            assert xs[l].shape[0] == ys[l].shape[0] == len(tok_meta), (
                f"Token alignment mismatch on L{l}: x={xs[l].shape[0]}, y={ys[l].shape[0]}, meta={len(tok_meta)}"
            )
        vids = np.array([VERTICALS.index(m[0]) for m in tok_meta], dtype=np.int32)
        return xs, ys, vids, tok_meta

    print("[transcoder] Harvesting train (cal split) & held-out (eval split) non-BOS tokens...", flush=True)
    x_tr_map, y_tr_map, _, tr_meta = _harvest_split(use_eval=False, max_docs_per_v=80, stride=2)
    x_ev_map, y_ev_map, ev_vids, ev_meta = _harvest_split(use_eval=True, max_docs_per_v=32, stride=2)
    print(f"[transcoder] Train tokens={len(tr_meta)}, Held-out eval tokens={len(ev_meta)} ({time.time() - t0:.1f}s)", flush=True)

    scan_c_report = {
        "target_layers": list(target_layers),
        "dict_size": dict_size,
        "k": k_active,
        "n_train_tokens": len(tr_meta),
        "n_eval_tokens": len(ev_meta),
        "layers": {},
    }

    for lid in target_layers:
        scan_c_report["layers"][f"L{lid}"] = _train_and_eval_one_transcoder(
            lid=lid,
            x_tr=x_tr_map[lid],
            y_tr=y_tr_map[lid],
            x_ev=x_ev_map[lid],
            y_ev=y_ev_map[lid],
            ev_vids=ev_vids,
            ev_meta=ev_meta,
            dict_size=dict_size,
            k_active=k_active,
            train_steps=train_steps,
            device=first_device,
            out_dir=out_dir,
        )
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "scan_c_transcoder_features.json").write_text(
        json.dumps(scan_c_report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[scan-c] Done in {time.time() - t0:.1f}s -> {out_dir / 'scan_c_transcoder_features.json'}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Deep Anatomy Suite (Scans A, B, C)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--scans", nargs="+", choices=["a", "b", "c"], default=["a", "b", "c"])
    p.add_argument("--cal-samples", type=int, default=96)
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--max-seq-len", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--out-dir", default="./deep_anatomy_out")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.cal_samples < 32 or args.eval_samples < 16:
        raise ValueError("Use --cal-samples >= 32 and --eval-samples >= 16 for valid Tuned Lens & Transcoder splits.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, sources = load_all_verticals(args.cal_samples, args.eval_samples, seed=args.seed)

    model, tokenizer = load_muse_model(
        args.model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        dtype="bf16",
        device_map="auto",
        strip_vision_in_memory=True,
    )
    # Freeze all base model parameters so Tuned Lens backward() never allocates gradients on 200k-vocab lm_head!
    model.requires_grad_(False)
    backbone = get_text_backbone(model)
    check_no_meta_or_disk_offload(model)

    if "a" in args.scans:
        run_scan_a(model, backbone, tokenizer, splits, sources, out_dir, args.max_seq_len, args.batch_size)
    if "b" in args.scans:
        run_scan_b(model, backbone, tokenizer, splits, out_dir)
    if "c" in args.scans:
        run_scan_c(backbone, tokenizer, splits, out_dir)

    print(f"\n[all done] Outputs saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
