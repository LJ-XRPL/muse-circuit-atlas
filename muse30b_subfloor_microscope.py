#!/usr/bin/env python3
"""
Muse-Glimmer-1.5-30B Sub-Floor Microscope (Levels 1, 2, and 3 across all 52 floors).

Maps the interior of every floor L00..L51 across 5 industry verticals:
  Microscope 1 (Level 1): 104-Sub-Block Causal Mean-Ablation — ablates `self_attn`
                          (post_attention_layernorm) and `mlp` (post_feedforward_layernorm)
                          SEPARATELY on all 52 floors across all 5 verticals.
  Microscope 2 (Level 1→2): Floor-to-Floor Causal Highway Graph — computes direct logit
                          attribution (DLA) and layer-to-layer gradient-aligned residual
                          attribution edges `L_i -> L_j` across all 52 floors per vertical.
  Microscope 3 (Level 2–3): All 1,664 Attention Heads (52 x 32) Functional Taxonomy —
                          measures gate openness, OV residual write norm, BOS-sink score,
                          previous-token score, induction/copying score, and long-range
                          attention score, classifying every head across all 52 floors.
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

from muse30b_circuit_atlas import (
    DEFAULT_MODEL,
    _finite_or_none,
    check_no_meta_or_disk_offload,
    get_layer_types,
    get_text_backbone,
    load_muse_model,
)
from muse30b_deep_anatomy import VERTICALS, _non_bos_mask, load_all_verticals


# ---------------------------------------------------------------------------
# Microscope 1: 104-Sub-Block Causal Mean-Ablation (Attn vs MLP per floor)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_microscope_1_subblocks(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    out_dir: Path,
    ablate_samples: int = 12,
    max_seq_len: int = 384,
    batch_size: int = 2,
):
    print("\n================ MICROSCOPE 1: 104-SUB-BLOCK CAUSAL ABLATION (ATTN vs MLP) ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    num_layers = len(layers)
    hidden_size = layers[0].mlp.down_proj.out_features
    first_device = next(backbone.parameters()).device

    # Identify the exact residual-branch output modules (post_attention_layernorm & post_feedforward_layernorm on Muse)
    attn_mods = [getattr(l, "post_attention_layernorm", l.self_attn) for l in layers]
    mlp_mods = [getattr(l, "post_feedforward_layernorm", l.mlp) for l in layers]

    # Step 1a: Harvest non-BOS FineWeb-Edu mean output for all 52 attn & 52 mlp sub-blocks
    attn_sum = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(num_layers)]
    attn_tok = [0] * num_layers
    mlp_sum = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(num_layers)]
    mlp_tok = [0] * num_layers
    cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
    handles = []
    tokenizer.padding_side = "left"

    try:
        for lid in range(num_layers):
            def mk_h(idx: int, sums, toks):
                def _h(_m, _inp, out):
                    o = (out[0] if isinstance(out, tuple) else out).detach().float()
                    m = cur_mask["mask"]
                    ov = o[m.to(o.device)] if m is not None else o.reshape(-1, o.shape[-1])
                    if ov.numel() > 0:
                        sums[idx] += ov.double().sum(dim=0).cpu()
                        toks[idx] += ov.shape[0]
                return _h
            handles.append(attn_mods[lid].register_forward_hook(mk_h(lid, attn_sum, attn_tok)))
            handles.append(mlp_mods[lid].register_forward_hook(mk_h(lid, mlp_sum, mlp_tok)))

        ctrl_texts = splits["control_generic"][0][:48]
        for s in range(0, len(ctrl_texts), batch_size):
            enc = tokenizer(ctrl_texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            cur_mask["mask"] = _non_bos_mask(mask)
            backbone(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    if any(t == 0 for t in attn_tok) or any(t == 0 for t in mlp_tok):
        raise RuntimeError("Zero non-BOS tokens harvested for sub-block mean ablation.")

    attn_means = [ (attn_sum[l] / float(attn_tok[l])).float() for l in range(num_layers) ]
    mlp_means = [ (mlp_sum[l] / float(mlp_tok[l])).float() for l in range(num_layers) ]

    # Step 1b: Pre-tokenize held-out probe batches for all 5 industry verticals
    target_verts = VERTICALS[:5]
    tokenizer.padding_side = "right"
    eval_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {}
    for v in target_verts:
        ev_texts = splits[v][1][:ablate_samples]
        blist = []
        for s in range(0, len(ev_texts), batch_size):
            enc = tokenizer(ev_texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            if ids.shape[1] < 2:
                continue
            labels = ids.clone()
            labels[mask == 0] = -100
            vtok = int((labels[:, 1:] != -100).sum().item())
            if vtok > 0:
                blist.append((ids, mask, labels, vtok))
        if not blist:
            raise RuntimeError(f"Zero valid eval tokens for '{v}'.")
        eval_batches[v] = blist

    def _eval_nll(blist) -> float:
        tot_nll, tot_tok = 0.0, 0
        for ids, mask, labels, vtok in blist:
            out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            tot_nll += float(out.loss.item()) * vtok
            tot_tok += vtok
            del out
        return tot_nll / float(tot_tok)

    base_nlls = {v: _eval_nll(eval_batches[v]) for v in target_verts}
    print(f"[micro-1] Baseline NLLs: { {k: round(v, 4) for k, v in base_nlls.items()} }", flush=True)

    res = {v: {"attn_delta_nll": [], "mlp_delta_nll": []} for v in target_verts}

    for lid in range(num_layers):
        for kind, mod, mean_vec in [
            ("attn_delta_nll", attn_mods[lid], attn_means[lid]),
            ("mlp_delta_nll", mlp_mods[lid], mlp_means[lid]),
        ]:
            def _ablate_hook(_m, _inp, out, mv=mean_vec):
                orig = out[0] if isinstance(out, tuple) else out
                rep = mv.to(device=orig.device, dtype=orig.dtype).view(1, 1, -1).expand_as(orig)
                if orig.shape[1] > 1:
                    rep = torch.cat([orig[:, :1, :], rep[:, 1:, :]], dim=1)
                else:
                    rep = orig
                return (rep,) + out[1:] if isinstance(out, tuple) else rep

            h = mod.register_forward_hook(_ablate_hook)
            try:
                for v in target_verts:
                    dnll = _eval_nll(eval_batches[v]) - base_nlls[v]
                    res[v][kind].append(_finite_or_none(dnll, 5))
            finally:
                h.remove()

        if (lid + 1) % 13 == 0 or lid == num_layers - 1:
            print(f"[micro-1] Ablated {lid + 1}/{num_layers} floors (208/2 = {(lid+1)*2} sub-blocks) in {time.time() - t0:.1f}s", flush=True)

    out_obj = {
        "verticals": target_verts,
        "layer_types": get_layer_types(model.config, num_layers),
        "base_nlls": {k: _finite_or_none(v, 4) for k, v in base_nlls.items()},
        "subblock_ablation": res,
    }
    (out_dir / "micro_1_subblocks.json").write_text(json.dumps(out_obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[micro-1] Done in {time.time() - t0:.1f}s -> {out_dir / 'micro_1_subblocks.json'}", flush=True)


# ---------------------------------------------------------------------------
# Microscope 2: Floor-to-Floor Causal Highway Graph (Gradient-Aligned Attribution)
# ---------------------------------------------------------------------------

def run_microscope_2_highways(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    out_dir: Path,
    samples_per_v: int = 8,
    max_seq_len: int = 256,
):
    """
    Computes exact first-order floor-to-floor branch attribution edges `edge(i -> j)` (0 <= i < j <= 51):
    For each prompt, captures each layer's residual update `delta_i = h_out_i - h_in_i` AND the
    branch-only gradient entering floor j's `input_layernorm` + `pre_feedforward_layernorm`
    (excluding the skip connection via `view_as()`).
    Backpropagates sum-reduced cross-entropy (`loss * n_valid_tokens`) so scores are invariant
    to sequence length, and excludes position 0 (BOS) and the final zero-grad token.
    """
    print("\n================ MICROSCOPE 2: FLOOR-TO-FLOOR CAUSAL HIGHWAY GRAPH ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    num_layers = len(layers)
    first_device = next(backbone.parameters()).device
    target_verts = VERTICALS[:5]
    tokenizer.padding_side = "right"

    highways_by_v = {}

    for v in target_verts:
        vt0 = time.time()
        edge_acc = np.zeros((num_layers, num_layers), dtype=np.float64)
        rla_acc = np.zeros(num_layers, dtype=np.float64)
        n_used = 0

        for text in splits[v][1][:samples_per_v]:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            if ids.shape[1] < 8:
                continue
            labels = ids.clone()
            labels[mask == 0] = -100
            n_valid = int((labels[:, 1:] != -100).sum().item())
            if n_valid < 4:
                continue

            h_in_list: List[Optional[torch.Tensor]] = [None] * num_layers
            h_out_list: List[Optional[torch.Tensor]] = [None] * num_layers
            branch_in: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
            handles = []

            try:
                for lid, layer in enumerate(layers):
                    def mk_pre(idx: int):
                        def _p(_m, inp, kw):
                            x = inp[0] if inp else kw["hidden_states"]
                            h_in_list[idx] = x
                        return _p

                    def mk_post(idx: int):
                        def _q(_m, _inp, out):
                            y = out[0] if isinstance(out, tuple) else out
                            if idx == num_layers - 1 and y.requires_grad:
                                y.retain_grad()
                            h_out_list[idx] = y
                        return _q

                    def mk_branch(idx: int):
                        def _b(_m, inp):
                            x = inp[0].view_as(inp[0])
                            if x.requires_grad:
                                x.retain_grad()
                            branch_in[idx].append(x)
                            return (x,) + inp[1:]
                        return _b

                    handles.append(layer.register_forward_pre_hook(mk_pre(lid), with_kwargs=True))
                    handles.append(layer.register_forward_hook(mk_post(lid)))
                    handles.append(layer.input_layernorm.register_forward_pre_hook(mk_branch(lid)))
                    if hasattr(layer, "pre_feedforward_layernorm"):
                        handles.append(layer.pre_feedforward_layernorm.register_forward_pre_hook(mk_branch(lid)))

                emb_handle = backbone.embed_tokens.register_forward_hook(
                    lambda _m, _i, o: o.requires_grad_(True)
                )
                handles.append(emb_handle)

                out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
                # Sum-reduced CE so per-token gradients do not shrink by 1/(T-1)
                (out.loss * float(n_valid)).backward()
                del out

                # Move to CPU to avoid any multi-GPU device mismatch; exclude BOS (pos 0) & last zero-grad token (-1)
                with torch.no_grad():
                    deltas = []
                    neg_branch_grads = []
                    for lid in range(num_layers):
                        hi = h_in_list[lid][0, 1:-1, :].detach().float().cpu()
                        ho = h_out_list[lid][0, 1:-1, :].detach().float().cpu()
                        deltas.append((ho - hi)[-32:])
                        g_sum = sum(
                            b.grad[0, 1:-1, :].detach().float().cpu()
                            for b in branch_in[lid]
                            if b.grad is not None
                        )
                        neg_branch_grads.append((-g_sum)[-32:])

                    final_ng = (-h_out_list[-1].grad[0, 1:-1, :].detach().float().cpu())[-32:]
                    for i in range(num_layers):
                        di = deltas[i]
                        rla_acc[i] += float((di * final_ng).sum(dim=-1).mean().item())
                        for j in range(i + 1, num_layers):
                            gj = neg_branch_grads[j]
                            edge_acc[i, j] += float((di * gj).sum(dim=-1).mean().item())
                    n_used += 1
            finally:
                for h in handles:
                    h.remove()
                h_in_list.clear()
                h_out_list.clear()
                branch_in.clear()
                gc.collect()
                torch.cuda.empty_cache()

        if n_used == 0:
            raise RuntimeError(f"No valid sequences for Microscope 2 on '{v}'.")
        edge_mean = edge_acc / float(n_used)
        rla_mean = rla_acc / float(n_used)

        top_edges = []
        candidates = []
        for i in range(num_layers):
            for j in range(i + 2, num_layers):
                candidates.append((float(edge_mean[i, j]), i, j))
        candidates.sort(reverse=True)
        for score, i, j in candidates[:40]:
            top_edges.append({"src": i, "dst": j, "score": _finite_or_none(score, 6)})

        highways_by_v[v] = {
            "residual_loss_attribution": [_finite_or_none(float(x), 6) for x in rla_mean],
            "top_40_highways": top_edges,
        }
        print(f"[micro-2] '{v}': top highway = L{top_edges[0]['src']:02d}->L{top_edges[0]['dst']:02d} ({top_edges[0]['score']}) in {time.time() - vt0:.1f}s", flush=True)

    out_obj = {
        "verticals": target_verts,
        "layer_types": get_layer_types(model.config, num_layers),
        "highways": highways_by_v,
    }
    (out_dir / "micro_2_highways.json").write_text(json.dumps(out_obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[micro-2] Done in {time.time() - t0:.1f}s -> {out_dir / 'micro_2_highways.json'}", flush=True)


# ---------------------------------------------------------------------------
# Microscope 3: All 1,664 Attention Heads QK/OV/Gate Functional Taxonomy
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_microscope_3_heads_1664(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[List[str], List[str]]],
    out_dir: Path,
    probe_samples: int = 12,
    max_seq_len: int = 192,
):
    """
    Classifies every single one of Muse-Glimmer-1.5-30B's 1,664 attention heads (52 x 32):
      - gate_openness:     mean sigmoid(self_attn.gate_proj)
      - ov_write_norm:     mean ||head_attn_out @ W_O_head^T||_2 (actual write strength into residual!)
      - bos_sink_score:    fraction of attention probability mass placed on position 0
      - prev_token_score:  fraction of attention probability mass on position t-1
      - induction_score:   attention probability on repeated-sequence copy positions (synthetic [A B A B] probe!)
      - long_range_score:  fraction of attention mass at distance >= 32 tokens
    """
    print("\n================ MICROSCOPE 3: ALL 1,664 HEADS QK/OV/GATE TAXONOMY ================", flush=True)
    t0 = time.time()
    layers = backbone.layers
    num_layers = len(layers)
    text_cfg = getattr(model.config, "text_config", model.config)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 32))
    head_dim = int(getattr(text_cfg, "head_dim", 128))
    layer_types = get_layer_types(model.config, num_layers)
    first_device = next(backbone.parameters()).device

    # Switch attention implementation temporarily to eager so output_attentions=True returns exact (B, 32, T, T) matrices!
    prev_impl = getattr(text_cfg, "_attn_implementation", None)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    elif hasattr(text_cfg, "_attn_implementation"):
        text_cfg._attn_implementation = "eager"

    gate_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    gate_cnt = torch.zeros(num_layers, dtype=torch.float64)
    ov_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    ov_cnt = torch.zeros(num_layers, dtype=torch.float64)
    bos_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    prev_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    long_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    attn_seqs = 0

    # Precompute per-head o_proj Frobenius/column block norms on CPU: W_O is (H, 32*128) -> (32, H, 128)
    # Exact per-head OV write norm: for input x_h (N, 128), ||x_h @ W_O_h^T||_2
    handles = []
    cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}

    try:
        for lid, layer in enumerate(layers):
            def mk_gate(idx: int):
                def _h(_m, _inp, out):
                    g = torch.sigmoid(out.detach().float())
                    m = cur_mask["mask"]
                    gv = g[m.to(g.device)] if m is not None else g.reshape(-1, g.shape[-1])
                    if gv.numel() > 0:
                        gh = gv.view(-1, num_heads, head_dim).mean(dim=-1)
                        gate_sum[idx] += gh.double().sum(dim=0).cpu()
                        gate_cnt[idx] += gh.shape[0]
                return _h
            handles.append(layer.self_attn.gate_proj.register_forward_hook(mk_gate(lid)))

            def mk_ov(idx: int, o_proj: nn.Linear):
                def _h(_m, inp):
                    x = inp[0].detach()  # (B, T, 32*128)
                    m = cur_mask["mask"]
                    xv = x[m.to(x.device)].float() if m is not None else x.reshape(-1, x.shape[-1]).float()
                    if xv.numel() == 0:
                        return
                    # Subsample up to 32 tokens per sequence for fast exact per-head OV write norm
                    xv = xv[::max(1, xv.shape[0] // 32)][:32].view(-1, num_heads, head_dim)  # (N, 32, 128)
                    wo = o_proj.weight.detach().float().view(-1, num_heads, head_dim)       # (H, 32, 128)
                    # Compute ||x_h @ W_O_h^T||_2 per head via einsum
                    written = torch.einsum("nhd,ohd->nho", xv, wo)  # (N, 32, H)
                    norms = torch.linalg.vector_norm(written, ord=2, dim=-1)  # (N, 32)
                    ov_sum[idx] += norms.double().sum(dim=0).cpu()
                    ov_cnt[idx] += norms.shape[0]
                return _h
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_ov(lid, layer.self_attn.o_proj)))

        # 3a: Natural vertical texts across ALL 5 verticals for BOS sink, prev-token, long-range (excl. BOS!), gate & pre-norm OV
        probe_texts = []
        per_v = max(2, probe_samples // 5)
        for v in VERTICALS[:5]:
            probe_texts.extend(splits[v][1][:per_v])
        tokenizer.padding_side = "right"
        for text in probe_texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            T = ids.shape[1]
            if T < 48:
                continue
            cur_mask["mask"] = _non_bos_mask(mask)
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False, output_attentions=True)
            attns = out.attentions
            if attns is None or len(attns) != num_layers:
                raise RuntimeError("output_attentions=True did not return all 52 attention tensors in eager mode.")
            ar_cpu = torch.arange(T)
            dist_cpu = ar_cpu.unsqueeze(1) - ar_cpu.unsqueeze(0)
            # Exclude BOS (key pos 0) so attention-sink heads never inflate long-range retrieval!
            long_mask_cpu = (dist_cpu >= 32) & (ar_cpu.unsqueeze(0) > 0)
            for lid in range(num_layers):
                a = attns[lid][0].float()
                dev = a.device
                ar = ar_cpu.to(dev)
                lm = long_mask_cpu.to(dev)
                bos_sum[lid] += a[:, 1:, 0].mean(dim=-1).double().cpu()
                prev_sum[lid] += a[:, ar[1:], ar[:-1]].mean(dim=-1).double().cpu()
                long_sum[lid] += a[:, lm].sum(dim=-1).double().cpu() / max(T - 32, 1)
            attn_seqs += 1
            del out, attns

        # Remove gate/OV hooks BEFORE synthetic induction probe so random tokens never contaminate natural stats!
        for h in handles:
            h.remove()
        handles.clear()

        # 3b: Classic Anthropic Induction Head Probe ([BOS] + random 40 tokens + exact repeat of those 40 tokens!)
        print("[micro-3] Running Anthropic-style repeated-sequence Induction Head probe...", flush=True)
        ind_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
        ind_trials = 6
        rng = np.random.default_rng(123)
        half = 40
        q_idx_cpu = torch.arange(1 + half, 1 + 2 * half - 1)
        k_idx_cpu = torch.arange(2, 1 + half)
        for _ in range(ind_trials):
            seq_a = rng.integers(1000, 50000, size=half).tolist()
            bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [1]
            full_ids = torch.tensor([bos + seq_a + seq_a], dtype=torch.long, device=first_device)
            full_mask = torch.ones_like(full_ids)
            out = backbone(input_ids=full_ids, attention_mask=full_mask, use_cache=False, output_attentions=True)
            attns = out.attentions
            for lid in range(num_layers):
                a = attns[lid][0].float()
                ind_sum[lid] += a[:, q_idx_cpu.to(a.device), k_idx_cpu.to(a.device)].mean(dim=-1).double().cpu()
            del out, attns
    finally:
        for h in handles:
            h.remove()
        if prev_impl is not None and hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation(prev_impl)
            except Exception:
                pass

    if attn_seqs == 0:
        raise RuntimeError("No valid sequences processed in Microscope 3.")

    # Build complete 1,664-head taxonomy
    role_counts: Dict[str, int] = {}
    heads_list = []
    for lid in range(num_layers):
        for hid in range(num_heads):
            g = float(gate_sum[lid, hid].item() / max(gate_cnt[lid].item(), 1.0))
            ov = float(ov_sum[lid, hid].item() / max(ov_cnt[lid].item(), 1.0))
            bos = float(bos_sum[lid, hid].item() / float(attn_seqs))
            prv = float(prev_sum[lid, hid].item() / float(attn_seqs))
            lng = float(long_sum[lid, hid].item() / float(attn_seqs))
            ind = float(ind_sum[lid, hid].item() / float(ind_trials))

            if g < 0.06:
                role = "Muted/Dead"
            elif ind >= 0.25:
                role = "Induction/Copying"
            elif bos >= 0.55:
                role = "Attention Sink"
            elif prv >= 0.35:
                role = "Prev-Token/Syntax"
            elif lng >= 0.25:
                role = "Long-Range Retrieval"
            else:
                role = "General Mixing"

            role_counts[role] = role_counts.get(role, 0) + 1
            heads_list.append({
                "l": lid,
                "h": hid,
                "t": "G" if layer_types[lid] == "full_attention" else "L",
                "role": role,
                "gate": round(g, 3),
                "ov": round(ov, 3),
                "bos": round(bos, 3),
                "prev": round(prv, 3),
                "ind": round(ind, 3),
                "long": round(lng, 3),
            })

    top_induction = sorted(heads_list, key=lambda x: x["ind"], reverse=True)[:15]
    top_long_range = sorted(heads_list, key=lambda x: x["long"], reverse=True)[:15]
    top_ov_writers = sorted(heads_list, key=lambda x: x["ov"], reverse=True)[:15]

    out_obj = {
        "total_heads": len(heads_list),
        "role_counts": role_counts,
        "top_15_induction_heads": top_induction,
        "top_15_long_range_heads": top_long_range,
        "top_15_ov_writers": top_ov_writers,
        "heads": heads_list,
    }
    (out_dir / "micro_3_heads_1664.json").write_text(json.dumps(out_obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[micro-3] Done in {time.time() - t0:.1f}s | roles={role_counts}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Sub-Floor Microscope (Levels 1, 2, 3)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out-dir", default="./subfloor_out")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits, _sources = load_all_verticals(cal_samples=64, eval_samples=24, seed=args.seed)
    model, tokenizer = load_muse_model(
        args.model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        dtype="bf16",
        device_map="auto",
        strip_vision_in_memory=True,
    )
    model.requires_grad_(False)
    backbone = get_text_backbone(model)
    check_no_meta_or_disk_offload(model)

    run_microscope_1_subblocks(model, backbone, tokenizer, splits, out_dir)
    run_microscope_2_highways(model, backbone, tokenizer, splits, out_dir)
    run_microscope_3_heads_1664(model, backbone, tokenizer, splits, out_dir)
    print(f"\n[all done] Sub-floor microscope artifacts saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
