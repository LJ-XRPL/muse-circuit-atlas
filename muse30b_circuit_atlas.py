#!/usr/bin/env python3
"""
Muse-Glimmer-1.5-30B Structural Circuit Atlas & Specialist Carver.

Tests whether Meta's dense 30B multimodal model (`meta-models/Muse-Glimmer-1.5-30B`,
52 layers, hidden_size=6656, intermediate_size=19968, [3x sliding + 1x full NoPE]
gated-GQA attention) contains separable, physically carvable domain subnetworks.

Three reproducible stages:
  1. `profile`     — Zero-training 52-layer mechanistic map across 5 differentiated
                     Parquet-native public domains + a FineWeb-Edu generic control:
                       • Wanda MLP channel importance & cross-domain Jaccard overlap
                       • Attention-gate activity (`self_attn.gate_proj`, sliding vs full)
                       • Block Influence (1 - cos(h_in, h_out)) & Attn-vs-MLP residual norms
                       • Representation Geometry (Effective Rank & Participation Ratio)
                       • Logit Lens (KL-to-final & top-1 agreement per layer)
                       • Causal 52-layer Mean-Ablation (52 x N delta-NLL heatmap)
                     Saves `atlas_scores.safetensors` (no pickle!), `atlas_manifest.json`,
                     and `atlas_summary.json`.
  2. `carve`       — Physically slices `mlp.{gate_proj,up_proj,down_proj}` to a target
                     keep ratio (Tensor Core aligned to 128) and saves a clean HF
                     checkpoint (or use the zero-GPU Rust streaming carver `muse-carve/`).
  3. `eval-matrix` — Runs the N x N double-dissociation matrix (held-out token NLL/PPL
                     across every carved specialist vs. full 30B vs. equal-size generic
                     control) to verify true circuit separation before downstream evals.
"""

import argparse
import gc
import hashlib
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
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_DOMAINS = ["code", "math", "tool_json", "long_science", "multilingual", "control_generic"]
MAX_JSONL_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap for --local-jsonl
MAX_JSONL_ROWS = 200_000


# ---------------------------------------------------------------------------
# Backbone & Architecture Introspection (Raptor-style surgical access)
# ---------------------------------------------------------------------------

def get_text_backbone(model: nn.Module) -> nn.Module:
    """Peel MuseGlimmerForConditionalGeneration down to the 52-layer text backbone."""
    cur = model
    for attr in ("base_model", "model", "language_model"):
        if hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if nxt is not None and isinstance(nxt, nn.Module):
                cur = nxt
    if not hasattr(cur, "layers"):
        raise RuntimeError(
            f"Could not locate `.layers` on {type(cur).__name__}. "
            "Check transformers version / Muse-Glimmer model class."
        )
    return cur


def get_lm_head(model: nn.Module) -> Optional[nn.Module]:
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Module):
        return model.lm_head
    if hasattr(model, "get_output_embeddings"):
        out = model.get_output_embeddings()
        if isinstance(out, nn.Module):
            return out
    return None


def strip_vision_tower_in_memory(model: nn.Module) -> bool:
    """
    Detach the ~1.8B ViT-G/14 vision tower & projector in memory ONLY (for profiling/eval).
    Never used when saving a multimodal checkpoint, so reloaded checkpoints have zero missing keys.
    """
    stripped = False
    root = getattr(model, "model", model)
    for attr in ("vision_tower", "multi_modal_projector", "vision_model", "mm_projector"):
        if hasattr(root, attr) and getattr(root, attr) is not None:
            setattr(root, attr, None)
            stripped = True
    if stripped:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return stripped


def get_layer_types(config, num_layers: int) -> List[str]:
    text_cfg = getattr(config, "text_config", config)
    lt = getattr(text_cfg, "layer_types", None)
    if lt and len(lt) == num_layers:
        return list(lt)
    return ["unknown"] * num_layers


def check_no_meta_or_disk_offload(module: nn.Module) -> None:
    """Fail fast before profiling if device_map='auto' offloaded weights to meta/disk."""
    hf_map = getattr(module, "hf_device_map", None)
    if isinstance(hf_map, dict):
        bad = [k for k, v in hf_map.items() if str(v) in {"disk", "meta"}]
        if bad:
            raise RuntimeError(
                f"Model has offloaded/meta modules ({bad[:5]}...). "
                "Use a GPU with >=80GB VRAM or pass --device-map cpu."
            )
    for name, p in module.named_parameters():
        if p.is_meta:
            raise RuntimeError(
                f"Parameter '{name}' is on the 'meta' device (offloaded). "
                "Profiling requires resident weights."
            )


def load_muse_model(
    model_id: str,
    revision: Optional[str] = None,
    trust_remote_code: bool = False,
    dtype: str = "bf16",
    device_map: str = "auto",
    strip_vision_in_memory: bool = False,
):
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    is_local = Path(model_id).exists()
    if not is_local and (model_id.startswith(".") or model_id.startswith("/") or model_id.startswith("~")):
        raise FileNotFoundError(f"Local model path does not exist: {model_id}")

    load_kwargs = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": is_local,
    }
    if revision and not is_local:
        load_kwargs["revision"] = revision

    print(
        f"[load] Loading {model_id} (local={is_local}, revision={revision or 'default'}, "
        f"trust_remote_code={trust_remote_code}, dtype={dtype}, device_map={device_map})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {**load_kwargs, "dtype": torch_dtype, "device_map": device_map}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except TypeError:
        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except ValueError:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)

    model.eval()
    if strip_vision_in_memory and strip_vision_tower_in_memory(model):
        print("[load] Detached vision_tower in memory (~1.8B params freed for text-only pass).", flush=True)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Differentiated Domain Calibration & Holdout Loaders (Parquet-native, no scripts)
# ---------------------------------------------------------------------------

def _dedup_texts(texts: List[str]) -> List[str]:
    """Deduplicate by normalized SHA-256 hash so identical examples never leak across cal/eval."""
    seen = set()
    out = []
    for t in texts:
        norm = " ".join(t.split())
        if len(norm) < 20:
            continue
        h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).digest()
        if h not in seen:
            seen.add(h)
            out.append(t)
    return out


def _load_builtin_texts(domain: str, n_total: int, seed: int = 42) -> Tuple[List[str], str]:
    """
    Fetch `n_total` Parquet-native public texts for a domain (zero remote dataset scripts).
    Returns `(texts, dataset_source_label)`.
    """
    rng = np.random.default_rng(seed)
    texts: List[str] = []
    source = ""

    if domain == "code":
        source = "google-research-datasets/mbpp:sanitized"
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train+validation+test")
        for r in ds:
            prompt = r.get("prompt", "")
            code = r.get("code", "")
            tests = "\n".join(r.get("test_list", [])[:2])
            texts.append(f"# Task: {prompt}\n{code}\n\n# Tests\n{tests}")

    elif domain == "math":
        source = "openai/gsm8k:main"
        ds = load_dataset("openai/gsm8k", "main", split="train")
        for r in ds:
            texts.append(f"Problem:\n{r['question']}\n\nStep-by-step solution:\n{r['answer']}")

    elif domain == "tool_json":
        source = "glaiveai/glaive-function-calling-v2"
        ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
        for r in ds:
            sys_txt = str(r.get("system", "") or "")
            chat_txt = str(r.get("chat", "") or "")
            if sys_txt and chat_txt:
                texts.append(f"{sys_txt}\n{chat_txt}")
            if len(texts) >= n_total * 3:
                break

    elif domain == "long_science":
        # Pack multi-document scientific passages (>2,500-3,500 tokens each) so they
        # genuinely exceed Muse-Glimmer's 2,048-token sliding_attention window and
        # exercise the 13 full_attention (NoPE) global layers!
        source = "qiaojin/PubMedQA:pqa_artificial:packed_8x"
        ds = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train", streaming=True)
        raw_docs: List[str] = []
        for r in ds:
            q = str(r.get("question", "") or "")
            ctx_obj = r.get("context", {})
            ctxs = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else []
            body = "\n".join(str(c) for c in ctxs)
            ans = str(r.get("long_answer", "") or "")
            if body and q:
                raw_docs.append(f"Study:\n{body}\nQuestion: {q}\nConclusion: {ans}")
            if len(raw_docs) >= n_total * 10:
                break
        pack_size = 6
        for i in range(0, len(raw_docs) - pack_size + 1, pack_size):
            chunk = raw_docs[i:i + pack_size]
            # Keep total length ~2,200-2,700 words (~2,500-2,900 tokens) so it exceeds the
            # 2,048-token sliding window while keeping the trailing recall question inside 3,072!
            trimmed = [" ".join(doc.split()[:380]) for doc in chunk]
            first_q = chunk[0].split("Question: ", 1)[-1].split("\nConclusion:", 1)[0]
            packed = "\n\n---\n\n".join(trimmed) + f"\n\nCross-study recall: Based on Study 1 above, answer: {first_q}"
            texts.append(packed)

    elif domain == "multilingual":
        source = "CohereForAI/aya_dataset:non_latin"
        ds = load_dataset("CohereForAI/aya_dataset", split="train", streaming=True)
        target_langs = {"zho", "jpn", "arb", "hin", "kor"}
        for r in ds:
            if r.get("language_code") in target_langs:
                inp = str(r.get("inputs", "") or "")
                tgt = str(r.get("targets", "") or "")
                if inp and tgt:
                    texts.append(f"{inp}\n{tgt}")
            if len(texts) >= n_total * 3:
                break

    elif domain == "control_generic":
        source = "HuggingFaceFW/fineweb-edu:sample-10BT"
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for r in ds:
            t = str(r.get("text", "") or "")
            if len(t) > 200:
                texts.append(t)
            if len(texts) >= n_total * 3:
                break

    else:
        raise ValueError(f"Unknown built-in domain: '{domain}'. Pass --local-jsonl {domain}:/path/to/file.jsonl")

    texts = _dedup_texts(texts)
    if len(texts) < n_total:
        raise RuntimeError(
            f"Domain '{domain}' ({source}) yielded only {len(texts)} unique samples "
            f"(need {n_total} = cal + eval). Reduce --cal-samples/--eval-samples or supply a larger dataset."
        )
    idx = rng.permutation(len(texts))[:n_total]
    return [texts[i] for i in idx], source


def _load_local_jsonl(path_str: str, n_total: int, seed: int) -> List[str]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Local JSONL file not found: {path}")
    size = path.stat().st_size
    if size > MAX_JSONL_BYTES:
        raise ValueError(f"Local JSONL file {path} exceeds {MAX_JSONL_BYTES // (1024*1024)} MiB safety limit.")

    rows: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line_no > MAX_JSONL_ROWS:
                break
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj.get("text"), str):
                rows.append(obj["text"])
            elif isinstance(obj.get("messages"), list):
                parts = [str(m.get("content", "")) for m in obj["messages"] if isinstance(m, dict)]
                rows.append("\n".join(parts))

    rows = _dedup_texts(rows)
    if len(rows) < n_total:
        raise RuntimeError(f"Local JSONL {path} yielded {len(rows)} unique samples (< required {n_total}).")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))[:n_total]
    return [rows[i] for i in idx]


def load_domain_splits(
    domains: List[str],
    cal_samples: int,
    eval_samples: int,
    local_jsonl_map: Dict[str, str],
    seed: int = 42,
) -> Tuple[Dict[str, Tuple[List[str], List[str]]], Dict[str, str]]:
    unknown_local = set(local_jsonl_map.keys()) - set(domains)
    if unknown_local:
        raise ValueError(f"--local-jsonl domain(s) {sorted(unknown_local)} not listed in --domains {domains}.")

    splits: Dict[str, Tuple[List[str], List[str]]] = {}
    sources: Dict[str, str] = {}
    n_total = cal_samples + eval_samples
    for dom in domains:
        if dom in local_jsonl_map:
            texts = _load_local_jsonl(local_jsonl_map[dom], n_total, seed=seed)
            sources[dom] = f"local:{Path(local_jsonl_map[dom]).name}"
        else:
            texts, src = _load_builtin_texts(dom, n_total, seed=seed)
            sources[dom] = src

        cal = texts[:cal_samples]
        ev = texts[cal_samples:cal_samples + eval_samples]
        if not cal or not ev:
            raise RuntimeError(f"Empty calibration ({len(cal)}) or eval ({len(ev)}) split for '{dom}'.")
        splits[dom] = (cal, ev)
        print(f"[data] {dom:16s} ({sources[dom]}): cal={len(cal):4d}, eval={len(ev):4d}", flush=True)
    return splits, sources


# ---------------------------------------------------------------------------
# Phase 1: 52-Layer Mechanistic Map (Wanda + Block Influence + Geometry + Logit Lens)
# ---------------------------------------------------------------------------

def _finite_or_none(val: float, ndigits: int = 5) -> Optional[float]:
    return round(float(val), ndigits) if math.isfinite(val) else None


def _effective_rank_and_pr(mat: torch.Tensor) -> Tuple[float, float]:
    """
    Compute Roy-Vetterli Effective Rank (normalized singular values s_i / sum(s))
    and Participation Ratio ((sum s_i^2)^2 / sum s_i^4) from centered matrix (N, H).
    Note: capped by min(N-1, H); compare across domains with equal sample count N.
    """
    if mat.shape[0] < 2:
        return 1.0, 1.0
    centered = mat.float() - mat.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    s_sum = float(s.sum().item())
    s2 = s * s
    s2_sum = float(s2.sum().item())
    if s_sum <= 1e-12 or s2_sum <= 1e-12:
        return 1.0, 1.0
    p_sv = s / s_sum
    p_pos = p_sv[p_sv > 1e-12]
    eff_rank = float(torch.exp(-(p_pos * torch.log(p_pos)).sum()).item())
    pr = float((s2_sum * s2_sum) / max(float((s2 * s2).sum().item()), 1e-12))
    return eff_rank, pr


@torch.no_grad()
def _compute_logit_lens(
    model: nn.Module,
    backbone: nn.Module,
    layer_last_h_samples: List[torch.Tensor],
    max_samples: int = 64,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """
    Project each layer's last-token hidden states through final norm + lm_head.
    Returns (kl_to_final_per_layer, top1_match_per_layer).
    """
    lm_head = get_lm_head(model)
    norm = getattr(backbone, "norm", None)
    if lm_head is None or norm is None:
        n = len(layer_last_h_samples)
        return [None] * n, [None] * n

    text_cfg = getattr(model.config, "text_config", model.config)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    norm_dev = next(norm.parameters()).device
    norm_dt = next(norm.parameters()).dtype
    head_dev = next(lm_head.parameters()).device
    head_dt = next(lm_head.parameters()).dtype

    def _to_log_probs(h_cpu: torch.Tensor) -> torch.Tensor:
        h = norm(h_cpu[:max_samples].to(device=norm_dev, dtype=norm_dt))
        logits = lm_head(h.to(device=head_dev, dtype=head_dt)).float()
        if softcap and softcap > 0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        return F.log_softmax(logits, dim=-1)

    final_lp = _to_log_probs(layer_last_h_samples[-1])
    final_p = final_lp.exp()
    final_top1 = final_lp.argmax(dim=-1)

    kls: List[Optional[float]] = []
    top1s: List[Optional[float]] = []
    for h_cpu in layer_last_h_samples:
        lp = _to_log_probs(h_cpu)
        kl = float((final_p * (final_lp - lp)).sum(dim=-1).mean().item())
        match = float((lp.argmax(dim=-1) == final_top1).float().mean().item())
        kls.append(_finite_or_none(max(kl, 0.0), 4) if math.isfinite(kl) else None)
        top1s.append(_finite_or_none(match, 4))
    return kls, top1s


@torch.no_grad()
def profile_domain(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    texts: List[str],
    max_seq_len: int,
    batch_size: int,
    collect_mean_delta: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[float]]]:
    """
    Single forward pass per batch across all 52 layers.
    Records:
      - wanda_mlp[L, I]:         RMS(x_down_in) * ||W_down[:, c]||_2
      - act_rms_mlp[L, I]:       RMS(x_down_in)
      - attn_gate_mean[L, G]:    mean sigmoid(self_attn.gate_proj(x))
      - depth_cos_to_final[L]:   cosine similarity of layer L hidden state to final layer
      - block_influence[L]:      mean(1 - cos(h_in, h_out))
      - attn_rel_norm[L]:        mean(||attn_out|| / (||h_in|| + eps))
      - mlp_rel_norm[L]:         mean(||mlp_out|| / (||h_in|| + eps))
      - effective_rank[L], participation_ratio[L]: representation geometry
      - logit_lens_kl[L], logit_lens_top1[L]:      Logit Lens convergence
      - mean_residual_delta[L, H] (if collect_mean_delta=True): for causal mean-ablation
    """
    layers = backbone.layers
    num_layers = len(layers)
    inter_size = layers[0].mlp.down_proj.in_features
    hidden_size = layers[0].mlp.down_proj.out_features

    mlp_sq_sum = [torch.zeros(inter_size, dtype=torch.float64) for _ in range(num_layers)]
    mlp_tokens = [0 for _ in range(num_layers)]

    has_attn_gate = hasattr(layers[0].self_attn, "gate_proj")
    gate_dim = layers[0].self_attn.gate_proj.out_features if has_attn_gate else 0
    attn_gate_sum = [torch.zeros(gate_dim, dtype=torch.float64) for _ in range(num_layers)] if has_attn_gate else []
    attn_gate_tokens = [0 for _ in range(num_layers)]

    bi_sum = torch.zeros(num_layers, dtype=torch.float64)
    bi_tokens = [0 for _ in range(num_layers)]
    attn_rel_sum = torch.zeros(num_layers, dtype=torch.float64)
    attn_rel_tokens = [0 for _ in range(num_layers)]
    mlp_rel_sum = torch.zeros(num_layers, dtype=torch.float64)
    mlp_rel_tokens = [0 for _ in range(num_layers)]

    mean_delta_sum = (
        [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(num_layers)]
        if collect_mean_delta
        else []
    )

    layer_in_norm_cache: List[Optional[torch.Tensor]] = [None] * num_layers
    layer_in_cache: List[Optional[torch.Tensor]] = [None] * num_layers
    layer_last_h_batches: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cos_sum = torch.zeros(num_layers, dtype=torch.float64)
    cos_count = 0

    handles = []
    cur_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
    tokenizer.padding_side = "left"
    first_device = next(backbone.parameters()).device

    # Use batch_size=1 automatically for long contexts (>1536 tokens) to stay well inside 96GB HBM
    eff_bs = 1 if max_seq_len > 1536 else batch_size

    try:
        for lid, layer in enumerate(layers):
            def make_layer_pre_hook(idx: int):
                def _hook(_mod, inputs, kwargs):
                    h_in = (inputs[0] if inputs else kwargs["hidden_states"]).detach()
                    mask = cur_mask["mask"]
                    # Exclude first non-pad position (BOS/attention sink) for clean mean-delta stats
                    if mask is not None:
                        m = mask.to(h_in.device).bool()
                        h_valid = h_in[m].float()
                    else:
                        h_valid = h_in.reshape(-1, h_in.shape[-1]).float()
                    layer_in_cache[idx] = h_valid
                    layer_in_norm_cache[idx] = torch.linalg.vector_norm(h_valid, ord=2, dim=-1).clamp_min(1e-6)
                return _hook

            handles.append(layer.register_forward_pre_hook(make_layer_pre_hook(lid), with_kwargs=True))

            # Hook post_attention_layernorm / post_feedforward_layernorm when present (Muse-Glimmer / Gemma-2 style)
            attn_target = getattr(layer, "post_attention_layernorm", layer.self_attn)
            mlp_target = getattr(layer, "post_feedforward_layernorm", layer.mlp)

            def make_attn_out_hook(idx: int):
                def _hook(_mod, _inputs, output):
                    a = output[0] if isinstance(output, tuple) else output
                    a = a.detach()
                    mask = cur_mask["mask"]
                    a_valid = a[mask.to(a.device).bool()].float() if mask is not None else a.reshape(-1, a.shape[-1]).float()
                    in_norm = layer_in_norm_cache[idx]
                    if in_norm is not None and a_valid.shape[0] == in_norm.shape[0] and a_valid.numel() > 0:
                        rel = torch.linalg.vector_norm(a_valid, ord=2, dim=-1) / in_norm.to(a_valid.device)
                        attn_rel_sum[idx] += rel.double().sum().item()
                        attn_rel_tokens[idx] += a_valid.shape[0]
                return _hook

            handles.append(attn_target.register_forward_hook(make_attn_out_hook(lid)))

            def make_mlp_out_hook(idx: int):
                def _hook(_mod, _inputs, output):
                    m = output[0] if isinstance(output, tuple) else output
                    m = m.detach()
                    mask = cur_mask["mask"]
                    m_valid = m[mask.to(m.device).bool()].float() if mask is not None else m.reshape(-1, m.shape[-1]).float()
                    in_norm = layer_in_norm_cache[idx]
                    if in_norm is not None and m_valid.shape[0] == in_norm.shape[0] and m_valid.numel() > 0:
                        rel = torch.linalg.vector_norm(m_valid, ord=2, dim=-1) / in_norm.to(m_valid.device)
                        mlp_rel_sum[idx] += rel.double().sum().item()
                        mlp_rel_tokens[idx] += m_valid.shape[0]
                return _hook

            handles.append(mlp_target.register_forward_hook(make_mlp_out_hook(lid)))

            def make_mlp_pre_hook(idx: int):
                def _hook(_mod, inputs):
                    x = inputs[0].detach()
                    mask = cur_mask["mask"]
                    x = x[mask.to(x.device).bool()] if mask is not None else x.reshape(-1, x.shape[-1])
                    if x.numel() == 0:
                        return
                    mlp_sq_sum[idx] += (x.float() ** 2).sum(dim=0).double().cpu()
                    mlp_tokens[idx] += x.shape[0]
                return _hook

            handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_mlp_pre_hook(lid)))

            if has_attn_gate:
                def make_gate_hook(idx: int):
                    def _hook(_mod, _inputs, output):
                        g = torch.sigmoid(output.detach().float())
                        mask = cur_mask["mask"]
                        g = g[mask.to(g.device).bool()] if mask is not None else g.reshape(-1, g.shape[-1])
                        if g.numel() == 0:
                            return
                        attn_gate_sum[idx] += g.sum(dim=0).double().cpu()
                        attn_gate_tokens[idx] += g.shape[0]
                    return _hook

                handles.append(layer.self_attn.gate_proj.register_forward_hook(make_gate_hook(lid)))

            def make_layer_out_hook(idx: int):
                def _hook(_mod, _inputs, output):
                    h_out = output[0] if isinstance(output, tuple) else output
                    h_out = h_out.detach()
                    layer_last_h_batches[idx].append(h_out[:, -1, :].float().cpu())

                    mask = cur_mask["mask"]
                    ho_valid = h_out[mask.to(h_out.device).bool()].float() if mask is not None else h_out.reshape(-1, h_out.shape[-1]).float()
                    hi_valid = layer_in_cache[idx]
                    if hi_valid is not None and ho_valid.shape == hi_valid.shape and ho_valid.numel() > 0:
                        hi_dev = hi_valid.to(ho_valid.device)
                        bi = 1.0 - F.cosine_similarity(hi_dev, ho_valid, dim=-1)
                        bi_sum[idx] += bi.double().sum().item()
                        bi_tokens[idx] += ho_valid.shape[0]
                        if collect_mean_delta:
                            mean_delta_sum[idx] += (ho_valid - hi_dev).double().sum(dim=0).cpu()
                    layer_in_cache[idx] = None
                    layer_in_norm_cache[idx] = None
                return _hook

            handles.append(layer.register_forward_hook(make_layer_out_hook(lid)))

        for start in range(0, len(texts), eff_bs):
            batch_txt = texts[start:start + eff_bs]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            )
            input_ids = enc["input_ids"].to(first_device)
            attention_mask = enc["attention_mask"].to(first_device)
            cur_mask["mask"] = attention_mask

            backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            final_h = layer_last_h_batches[-1][-1]
            for lid in range(num_layers):
                c = F.cosine_similarity(layer_last_h_batches[lid][-1], final_h, dim=-1)
                cos_sum[lid] += c.double().sum().item()
            cos_count += final_h.shape[0]
    finally:
        for h in handles:
            h.remove()

    if any(t == 0 for t in mlp_tokens) or any(t == 0 for t in bi_tokens):
        raise RuntimeError(
            f"Zero tokens profiled on one or more layers: min_mlp={min(mlp_tokens)}, min_bi={min(bi_tokens)}."
        )

    wanda_scores = torch.zeros((num_layers, inter_size), dtype=torch.float32)
    act_rms = torch.zeros((num_layers, inter_size), dtype=torch.float32)
    for lid, layer in enumerate(layers):
        rms = torch.sqrt(mlp_sq_sum[lid] / float(mlp_tokens[lid])).float()
        w_down_cpu = layer.mlp.down_proj.weight.detach().cpu().float()
        w_col_norm = torch.linalg.vector_norm(w_down_cpu, ord=2, dim=0)
        act_rms[lid] = rms
        wanda_scores[lid] = rms * w_col_norm

    if not torch.isfinite(wanda_scores).all():
        raise RuntimeError("Non-finite Wanda scores encountered during profiling.")

    # Representation geometry + Logit Lens across all 52 layers
    layer_mats = [torch.cat(layer_last_h_batches[lid], dim=0) for lid in range(num_layers)]
    eff_ranks: List[float] = []
    part_ratios: List[float] = []
    for lid in range(num_layers):
        er, pr = _effective_rank_and_pr(layer_mats[lid])
        eff_ranks.append(round(er, 2))
        part_ratios.append(round(pr, 2))

    ll_kl, ll_top1 = _compute_logit_lens(model, backbone, layer_mats, max_samples=64)

    bi_vec = [round(float(bi_sum[l].item() / max(bi_tokens[l], 1)), 5) for l in range(num_layers)]
    attn_rel_vec = [round(float(attn_rel_sum[l].item() / max(attn_rel_tokens[l], 1)), 5) for l in range(num_layers)]
    mlp_rel_vec = [round(float(mlp_rel_sum[l].item() / max(mlp_rel_tokens[l], 1)), 5) for l in range(num_layers)]
    attn_mlp_ratio = [round(attn_rel_vec[l] / max(mlp_rel_vec[l], 1e-6), 4) for l in range(num_layers)]

    tensors_out: Dict[str, torch.Tensor] = {
        "wanda_mlp": wanda_scores,
        "act_rms_mlp": act_rms,
        "depth_cos_to_final": (cos_sum / max(cos_count, 1)).float(),
    }
    if has_attn_gate:
        tensors_out["attn_gate_mean"] = torch.stack(
            [(attn_gate_sum[lid] / max(attn_gate_tokens[lid], 1)).float() for lid in range(num_layers)],
            dim=0,
        )
    if collect_mean_delta:
        tensors_out["mean_residual_delta"] = torch.stack(
            [(mean_delta_sum[lid] / max(bi_tokens[lid], 1)).float() for lid in range(num_layers)],
            dim=0,
        )

    metrics_out: Dict[str, List[float]] = {
        "block_influence": bi_vec,
        "attn_rel_norm": attn_rel_vec,
        "mlp_rel_norm": mlp_rel_vec,
        "attn_to_mlp_ratio": attn_mlp_ratio,
        "effective_rank": eff_ranks,
        "participation_ratio": part_ratios,
        "logit_lens_kl": ll_kl,
        "logit_lens_top1": ll_top1,
    }
    return tensors_out, metrics_out


# ---------------------------------------------------------------------------
# Phase 1b: Causal 52-Layer Mean-Ablation (52 x N delta-NLL heatmap)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_causal_layer_ablation(
    model: nn.Module,
    backbone: nn.Module,
    tokenizer,
    eval_splits: Dict[str, List[str]],
    mean_residual_delta: torch.Tensor,
    ablate_samples: int = 16,
    ablate_seq_len: int = 512,
    ablate_long_seq_len: int = 2560,
    batch_size: int = 1,
) -> Dict[str, Dict[str, List[Optional[float]]]]:
    """
    For each layer L in 0..num_layers-1, mean-ablate layer L's residual update on positions 1..T-1
    (preserving position 0 / BOS attention sink) and measure per-example delta-NLL (mean + 95%
    bootstrap CI) on each domain's held-out probe batch.
    """
    layers = backbone.layers
    num_layers = len(layers)
    domains = list(eval_splits.keys())
    rng = np.random.default_rng(42)

    tokenizer.padding_side = "right"
    first_device = next(model.parameters()).device
    domain_items: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {}
    for dom in domains:
        texts = eval_splits[dom][:ablate_samples]
        seq_len = ablate_long_seq_len if dom == "long_science" else ablate_seq_len
        eff_bs = 1 if seq_len > 1536 else batch_size
        batches = []
        for start in range(0, len(texts), eff_bs):
            enc = tokenizer(
                texts[start:start + eff_bs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=seq_len,
            )
            ids = enc["input_ids"].to(first_device)
            mask = enc["attention_mask"].to(first_device)
            if ids.shape[1] < 2:
                continue
            labels = ids.clone()
            labels[mask == 0] = -100
            vtok = int((labels[:, 1:] != -100).sum().item())
            if vtok > 0:
                batches.append((ids, mask, labels, vtok))
        if not batches:
            raise RuntimeError(f"Zero valid tokens in ablation batch for domain '{dom}'.")
        domain_items[dom] = batches

    def _eval_per_batch(batches) -> List[Tuple[float, int]]:
        out_list: List[Tuple[float, int]] = []
        for ids, mask, labels, vtok in batches:
            out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            loss_val = float(out.loss.item())
            del out
            out_list.append((loss_val, vtok))
        return out_list

    def _weighted_mean(vals: List[Tuple[float, int]]) -> float:
        tot_tok = sum(t for _, t in vals)
        return sum(v * t for v, t in vals) / max(tot_tok, 1)

    base_per_batch = {dom: _eval_per_batch(domain_items[dom]) for dom in domains}
    base_nll = {dom: _weighted_mean(base_per_batch[dom]) for dom in domains}
    print(f"[ablate] Baseline NLLs: { {k: round(v, 4) for k, v in base_nll.items()} }", flush=True)

    result: Dict[str, Dict[str, List[Optional[float]]]] = {
        dom: {"mean_delta_nll": [], "ci95_halfwidth": []} for dom in domains
    }
    t0 = time.time()
    for lid in range(num_layers):
        layer = layers[lid]
        layer_in_buf: Dict[str, Optional[torch.Tensor]] = {"x": None}
        delta_vec = mean_residual_delta[lid]

        def _pre(_mod, inputs, kwargs):
            layer_in_buf["x"] = inputs[0] if inputs else kwargs["hidden_states"]

        def _post(_mod, _inputs, output):
            x_in = layer_in_buf["x"]
            dv = delta_vec.to(device=x_in.device, dtype=x_in.dtype).view(1, 1, -1)
            replaced = x_in + dv
            # Preserve position 0 (BOS/attention sink) untouched to avoid sink-induced NLL spikes
            orig_h = output[0] if isinstance(output, tuple) else output
            if orig_h.shape[1] > 1:
                replaced = torch.cat([orig_h[:, :1, :], replaced[:, 1:, :]], dim=1)
            else:
                replaced = orig_h
            if isinstance(output, tuple):
                return (replaced,) + output[1:]
            return replaced

        h_pre = layer.register_forward_pre_hook(_pre, with_kwargs=True)
        h_post = layer.register_forward_hook(_post)
        try:
            for dom in domains:
                cur = _eval_per_batch(domain_items[dom])
                deltas = [c[0] - b[0] for c, b in zip(cur, base_per_batch[dom]) if math.isfinite(c[0]) and math.isfinite(b[0])]
                w_mean = _weighted_mean(cur) - base_nll[dom]
                if len(deltas) >= 2:
                    arr = np.array(deltas, dtype=np.float64)
                    boots = rng.choice(arr, size=(200, len(arr)), replace=True).mean(axis=1)
                    ci_hw = float(np.percentile(boots, 97.5) - np.percentile(boots, 2.5)) / 2.0
                else:
                    ci_hw = 0.0
                result[dom]["mean_delta_nll"].append(_finite_or_none(w_mean, 5))
                result[dom]["ci95_halfwidth"].append(_finite_or_none(ci_hw, 5))
        finally:
            h_pre.remove()
            h_post.remove()

        if (lid + 1) % 13 == 0 or lid == num_layers - 1:
            print(f"[ablate] Completed {lid + 1}/{num_layers} layers ({time.time() - t0:.1f}s)", flush=True)

    return result


def jaccard_topk(a: torch.Tensor, b: torch.Tensor, frac: float) -> float:
    k = max(1, int(round(a.numel() * frac)))
    ia = set(torch.topk(a, k, sorted=False).indices.tolist())
    ib = set(torch.topk(b, k, sorted=False).indices.tolist())
    return len(ia & ib) / max(len(ia | ib), 1)


def build_atlas_summary(
    domain_stats: Dict[str, Dict[str, torch.Tensor]],
    domain_metrics: Dict[str, Dict[str, List[float]]],
    causal_ablation: Optional[Dict[str, List[float]]],
    layer_types: List[str],
    sources: Dict[str, str],
    top_fracs: Tuple[float, ...] = (0.25, 0.40, 0.50),
) -> dict:
    domains = list(domain_stats.keys())
    num_layers = len(layer_types)

    summary = {
        "domains": domains,
        "dataset_sources": sources,
        "num_layers": num_layers,
        "layer_types": layer_types,
        "jaccard_by_frac": {},
        "sliding_vs_full_attn_gate": {},
        "depth_cos_to_final": {},
        "layer_mechanistics": domain_metrics,
        "causal_mean_ablation_delta_nll": causal_ablation,
    }

    for dom in domains:
        summary["depth_cos_to_final"][dom] = [
            round(float(v), 4) for v in domain_stats[dom]["depth_cos_to_final"].tolist()
        ]
        if "attn_gate_mean" in domain_stats[dom]:
            gm = domain_stats[dom]["attn_gate_mean"].mean(dim=-1).tolist()
            sl = [gm[i] for i, t in enumerate(layer_types) if t == "sliding_attention"]
            fl = [gm[i] for i, t in enumerate(layer_types) if t == "full_attention"]
            if sl and fl:
                summary["sliding_vs_full_attn_gate"][dom] = {
                    "sliding_mean": round(float(np.mean(sl)), 5),
                    "full_mean": round(float(np.mean(fl)), 5),
                    "full_to_sliding_ratio": round(float(np.mean(fl) / max(np.mean(sl), 1e-8)), 4),
                }

    for frac in top_fracs:
        chance_jaccard = round(frac / (2.0 - frac), 4)
        per_layer_mean: List[Optional[float]] = []
        pair_means: Dict[str, float] = {}
        for i, d1 in enumerate(domains):
            for d2 in domains[i + 1:]:
                vals = [
                    jaccard_topk(domain_stats[d1]["wanda_mlp"][l], domain_stats[d2]["wanda_mlp"][l], frac)
                    for l in range(num_layers)
                ]
                pair_means[f"{d1}__vs__{d2}"] = round(float(np.mean(vals)), 4)

        for l in range(num_layers):
            layer_pairs = [
                jaccard_topk(domain_stats[d1]["wanda_mlp"][l], domain_stats[d2]["wanda_mlp"][l], frac)
                for i, d1 in enumerate(domains)
                for d2 in domains[i + 1:]
                if d1 != "control_generic" and d2 != "control_generic"
            ]
            per_layer_mean.append(round(float(np.mean(layer_pairs)), 4) if layer_pairs else None)

        t1, t2 = num_layers // 3, (2 * num_layers) // 3
        def _mean_or_none(vals: List[Optional[float]]) -> Optional[float]:
            clean = [x for x in vals if x is not None]
            return round(float(np.mean(clean)), 4) if clean else None

        summary["jaccard_by_frac"][f"top_{int(frac * 100)}pct"] = {
            "random_chance_baseline": chance_jaccard,
            "per_layer_mean_cross_domain": per_layer_mean,
            "early_layers_mean": _mean_or_none(per_layer_mean[:t1]),
            "mid_layers_mean": _mean_or_none(per_layer_mean[t1:t2]),
            "late_layers_mean": _mean_or_none(per_layer_mean[t2:]),
            "pairwise_mean": pair_means,
        }

    return summary


# ---------------------------------------------------------------------------
# Phase 2: Physical Structured MLP Weight Carving (Safetensors Atlas, No Pickle)
# ---------------------------------------------------------------------------

def align_dim(dim: int, multiple: int = 128) -> int:
    return max(multiple, (dim // multiple) * multiple)


def _slice_linear_out(linear: nn.Linear, idx: torch.Tensor) -> None:
    linear.weight = nn.Parameter(linear.weight.detach()[idx].contiguous())
    if linear.bias is not None:
        linear.bias = nn.Parameter(linear.bias.detach()[idx].contiguous())
    linear.out_features = int(idx.numel())


def _slice_linear_in(linear: nn.Linear, idx: torch.Tensor) -> None:
    linear.weight = nn.Parameter(linear.weight.detach()[:, idx].contiguous())
    linear.in_features = int(idx.numel())


@torch.no_grad()
def carve_specialist(
    model_id: str,
    revision: Optional[str],
    trust_remote_code: bool,
    atlas_dir: str,
    domain: str,
    keep_ratio: float,
    out_dir: str,
    shared_lower_layers: int = 0,
    dtype: str = "bf16",
    overwrite: bool = False,
):
    if not (0.0 < keep_ratio <= 1.0) or not math.isfinite(keep_ratio):
        raise ValueError(f"--keep-ratio must be finite and in (0, 1], got {keep_ratio}")

    atlas_root = Path(atlas_dir)
    manifest_path = atlas_root / "atlas_manifest.json"
    tensors_path = atlas_root / "atlas_scores.safetensors"
    if not manifest_path.is_file() or not tensors_path.is_file():
        raise FileNotFoundError(f"Expected atlas_manifest.json and atlas_scores.safetensors in {atlas_root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model") != model_id:
        raise ValueError(
            f"Atlas model mismatch: atlas was profiled on '{manifest.get('model')}', "
            f"but --model is '{model_id}'."
        )
    if (manifest.get("revision") or None) != (revision or None):
        raise ValueError(
            f"Atlas revision mismatch: atlas='{manifest.get('revision')}', --revision='{revision}'."
        )

    out_path = Path(out_dir).resolve()
    if Path(model_id).exists() and out_path == Path(model_id).resolve():
        raise ValueError("--out-dir cannot be the same directory as the source --model.")
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out_path} is non-empty. Pass --overwrite to replace.")

    tensors = load_safetensors(str(tensors_path))
    wanda_key = f"{domain}__wanda_mlp"
    if wanda_key not in tensors:
        raise KeyError(f"Key '{wanda_key}' not found in {tensors_path}. Available: {sorted(tensors.keys())}")
    wanda = tensors[wanda_key]
    if not torch.isfinite(wanda).all():
        raise ValueError(f"Non-finite values in '{wanda_key}'.")

    num_layers, orig_inter = wanda.shape
    if not (0 <= shared_lower_layers <= num_layers):
        raise ValueError(f"--shared-lower-layers must be in [0, {num_layers}], got {shared_lower_layers}.")

    control_wanda = None
    if shared_lower_layers > 0:
        ctrl_key = "control_generic__wanda_mlp"
        if ctrl_key not in tensors:
            raise KeyError(
                f"--shared-lower-layers={shared_lower_layers} requires '{ctrl_key}' in {tensors_path}."
            )
        control_wanda = tensors[ctrl_key]
        if control_wanda.shape != wanda.shape or not torch.isfinite(control_wanda).all():
            raise ValueError(f"Invalid control tensor '{ctrl_key}'.")

    if abs(keep_ratio - 1.0) < 1e-12:
        target_inter = orig_inter
    else:
        target_inter = align_dim(int(round(orig_inter * keep_ratio)), multiple=128)
        if target_inter > orig_inter:
            target_inter = orig_inter
    print(
        f"[carve] Carving '{domain}': MLP intermediate_size {orig_inter} -> {target_inter} "
        f"({target_inter / orig_inter:.1%}), shared_lower_layers={shared_lower_layers}",
        flush=True,
    )

    model, tokenizer = load_muse_model(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        device_map="cpu",
        strip_vision_in_memory=False,
    )
    backbone = get_text_backbone(model)
    if len(backbone.layers) != num_layers:
        raise ValueError(f"Layer count mismatch: model has {len(backbone.layers)}, atlas has {num_layers}.")
    if backbone.layers[0].mlp.down_proj.in_features != orig_inter:
        raise ValueError(
            f"MLP width mismatch: model has {backbone.layers[0].mlp.down_proj.in_features}, atlas has {orig_inter}."
        )

    kept_indices: Dict[str, torch.Tensor] = {}
    for lid, layer in enumerate(backbone.layers):
        scores = control_wanda[lid] if (control_wanda is not None and lid < shared_lower_layers) else wanda[lid]
        top_idx = torch.topk(scores, target_inter, sorted=False).indices.sort().values
        kept_indices[f"layer_{lid}"] = top_idx.to(torch.int32)

        _slice_linear_out(layer.mlp.gate_proj, top_idx)
        _slice_linear_out(layer.mlp.up_proj, top_idx)
        _slice_linear_in(layer.mlp.down_proj, top_idx)

    text_cfg = getattr(model.config, "text_config", model.config)
    text_cfg.intermediate_size = target_inter

    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path, safe_serialization=True)
    tokenizer.save_pretrained(out_path)

    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "parent_model": model_id,
        "parent_revision": revision,
        "domain": domain,
        "orig_intermediate_size": orig_inter,
        "carved_intermediate_size": target_inter,
        "keep_ratio_actual": round(target_inter / orig_inter, 4),
        "shared_lower_layers": shared_lower_layers,
        "total_params": total_params,
        "total_params_billions": round(total_params / 1e9, 3),
    }
    (out_path / "carve_metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    save_safetensors(kept_indices, str(out_path / "kept_channel_indices.safetensors"))
    print(f"[carve] Saved carved '{domain}' checkpoint ({meta['total_params_billions']}B params) -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Phase 2b: N x N Double-Dissociation Evaluation Matrix (Held-Out NLL / PPL)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_nll_on_texts(model: nn.Module, tokenizer, texts: List[str], max_seq_len: int, batch_size: int) -> float:
    if not texts:
        raise ValueError("Cannot evaluate NLL on an empty text list.")
    tokenizer.padding_side = "right"
    first_device = next(model.parameters()).device
    total_nll = 0.0
    total_tok = 0
    eff_bs = 1 if max_seq_len > 1536 else batch_size

    for start in range(0, len(texts), eff_bs):
        batch_txt = texts[start:start + eff_bs]
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = enc["input_ids"].to(first_device)
        attention_mask = enc["attention_mask"].to(first_device)
        if input_ids.shape[1] < 2:
            continue
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        valid_tok = int((labels[:, 1:] != -100).sum().item())
        if valid_tok == 0:
            continue

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        loss_val = float(out.loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss ({loss_val}) encountered during evaluation.")
        total_nll += loss_val * valid_tok
        total_tok += valid_tok

    if total_tok == 0:
        raise RuntimeError("Evaluation produced zero valid target tokens.")
    return total_nll / float(total_tok)


def run_eval_matrix(
    model_specs: List[str],
    eval_splits_path: str,
    out_json: str,
    max_seq_len: int,
    long_seq_len: int,
    batch_size: int,
    dtype: str,
    revision: Optional[str],
    trust_remote_code: bool,
):
    eval_splits: Dict[str, List[str]] = json.loads(Path(eval_splits_path).read_text(encoding="utf-8"))
    domains = list(eval_splits.keys())
    if not domains:
        raise ValueError(f"No domains found in {eval_splits_path}.")

    parsed_specs: List[Tuple[str, str]] = []
    seen_labels = set()
    for spec in model_specs:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        if label in seen_labels:
            raise ValueError(f"Duplicate model label '{label}' in --models. Use explicit label=path.")
        seen_labels.add(label)
        parsed_specs.append((label, path))

    results: Dict[str, Dict[str, dict]] = {}
    out_path = Path(out_json)

    for label, path in parsed_specs:
        model, tokenizer = load_muse_model(
            path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            device_map="auto",
            strip_vision_in_memory=True,
        )
        check_no_meta_or_disk_offload(model)
        results[label] = {}
        for dom in domains:
            seq_len = long_seq_len if dom == "long_science" else max_seq_len
            nll = eval_nll_on_texts(model, tokenizer, eval_splits[dom], seq_len, batch_size)
            ppl = math.exp(nll) if nll < 700.0 else float("inf")
            results[label][dom] = {
                "nll": round(nll, 4),
                "ppl": round(ppl, 3) if math.isfinite(ppl) else None,
            }
            ppl_str = f"{ppl:.3f}" if math.isfinite(ppl) else "overflow"
            print(f"[eval] {label:22s} | {dom:16s} | NLL={nll:.4f} | PPL={ppl_str}", flush=True)

        out_path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== Double-Dissociation Perplexity Matrix (lower is better) ===")
    print("| Model | " + " | ".join(domains) + " |")
    print("| :--- | " + " | ".join([":---:"] * len(domains)) + " |")
    for label, row in results.items():
        vals = " | ".join(f"{row[d]['ppl']:.2f}" if row[d]["ppl"] is not None else "inf" for d in domains)
        print(f"| **{label}** | {vals} |")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Structural Circuit Atlas & Carver")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile", help="Phase 1: Profile 52-layer mechanistic map & causal ablation")
    p_prof.add_argument("--model", default=DEFAULT_MODEL)
    p_prof.add_argument("--revision", default=None, help="Optional HF commit SHA / tag to pin model weights")
    p_prof.add_argument("--trust-remote-code", action="store_true", help="Opt-in to remote model code execution")
    p_prof.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    p_prof.add_argument("--local-jsonl", action="append", default=[], help="Custom domain as name:/path.jsonl")
    p_prof.add_argument("--cal-samples", type=int, default=128)
    p_prof.add_argument("--eval-samples", type=int, default=48)
    p_prof.add_argument("--max-seq-len", type=int, default=1024)
    p_prof.add_argument("--long-seq-len", type=int, default=3072, help="Seq len for long_science (>2048 SWA window)")
    p_prof.add_argument("--batch-size", type=int, default=2)
    p_prof.add_argument("--causal-ablate", action="store_true", help="Run 52-layer causal mean-ablation heatmap")
    p_prof.add_argument("--ablate-samples", type=int, default=16)
    p_prof.add_argument("--ablate-seq-len", type=int, default=512)
    p_prof.add_argument("--ablate-long-seq-len", type=int, default=2560, help="Ablation seq len for long_science (>2048 SWA)")
    p_prof.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p_prof.add_argument("--device-map", default="auto")
    p_prof.add_argument("--out-dir", default="./atlas_out")
    p_prof.add_argument("--no-save-eval-splits", action="store_true", help="Do not write raw holdout texts to disk")
    p_prof.add_argument("--overwrite", action="store_true")
    p_prof.add_argument("--seed", type=int, default=42)

    p_carve = sub.add_parser("carve", help="Phase 2: Physically carve a specialist checkpoint (Python)")
    p_carve.add_argument("--model", default=DEFAULT_MODEL)
    p_carve.add_argument("--revision", default=None)
    p_carve.add_argument("--trust-remote-code", action="store_true")
    p_carve.add_argument("--atlas-dir", required=True, help="Directory with atlas_scores.safetensors & atlas_manifest.json")
    p_carve.add_argument("--domain", required=True)
    p_carve.add_argument("--keep-ratio", type=float, default=0.75)
    p_carve.add_argument("--shared-lower-layers", type=int, default=0)
    p_carve.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p_carve.add_argument("--out-dir", required=True)
    p_carve.add_argument("--overwrite", action="store_true")

    p_eval = sub.add_parser("eval-matrix", help="Phase 2b: Run N x N double-dissociation matrix")
    p_eval.add_argument("--models", nargs="+", required=True, help="List of label=path_or_hf_id specs")
    p_eval.add_argument("--revision", default=None)
    p_eval.add_argument("--trust-remote-code", action="store_true")
    p_eval.add_argument("--eval-splits", required=True, help="Path to eval_splits.json saved by Phase 1")
    p_eval.add_argument("--max-seq-len", type=int, default=1024)
    p_eval.add_argument("--long-seq-len", type=int, default=3072)
    p_eval.add_argument("--batch-size", type=int, default=2)
    p_eval.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p_eval.add_argument("--out-json", default="./eval_matrix.json")

    args = p.parse_args()

    if args.cmd == "profile":
        if args.cal_samples < 1 or args.eval_samples < 1:
            raise ValueError("--cal-samples and --eval-samples must be >= 1.")
        if args.max_seq_len < 2 or args.long_seq_len < 2 or args.batch_size < 1:
            raise ValueError("--max-seq-len/--long-seq-len must be >= 2 and --batch-size >= 1.")
        if args.causal_ablate:
            if args.ablate_samples < 1 or args.ablate_seq_len < 2 or args.ablate_long_seq_len < 2:
                raise ValueError("--ablate-samples must be >= 1 and --ablate-seq-len/--ablate-long-seq-len >= 2.")
            if "control_generic" not in args.domains:
                raise ValueError("--causal-ablate requires 'control_generic' in --domains for a domain-agnostic mean delta.")

        out_dir = Path(args.out_dir)
        if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output directory {out_dir} is non-empty. Pass --overwrite to replace.")
        out_dir.mkdir(parents=True, exist_ok=True)

        local_map = dict(item.split(":", 1) for item in args.local_jsonl)
        splits, sources = load_domain_splits(args.domains, args.cal_samples, args.eval_samples, local_map, seed=args.seed)

        eval_only = {d: ev for d, (_cal, ev) in splits.items()}
        eval_splits_file = out_dir / "eval_splits.json"
        if not args.no_save_eval_splits:
            if local_map:
                print("[warn] Writing raw holdout texts (including --local-jsonl) to eval_splits.json.", flush=True)
            eval_splits_file.write_text(json.dumps(eval_only, indent=2, allow_nan=False), encoding="utf-8")
        elif eval_splits_file.exists():
            eval_splits_file.unlink()

        model, tokenizer = load_muse_model(
            args.model,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            dtype=args.dtype,
            device_map=args.device_map,
            strip_vision_in_memory=True,
        )
        backbone = get_text_backbone(model)
        check_no_meta_or_disk_offload(model)
        layer_types = get_layer_types(model.config, len(backbone.layers))

        domain_stats: Dict[str, Dict[str, torch.Tensor]] = {}
        domain_metrics: Dict[str, Dict[str, List[Optional[float]]]] = {}
        t0 = time.time()
        for dom, (cal_texts, _ev) in splits.items():
            dt0 = time.time()
            seq_len = args.long_seq_len if dom == "long_science" else args.max_seq_len
            need_delta = args.causal_ablate and dom == "control_generic"
            print(f"\n[profile] Profiling '{dom}' ({len(cal_texts)} samples, max_len={seq_len})...", flush=True)
            t_dict, m_dict = profile_domain(
                model, backbone, tokenizer, cal_texts, seq_len, args.batch_size, collect_mean_delta=need_delta
            )
            domain_stats[dom] = t_dict
            domain_metrics[dom] = m_dict
            print(f"[profile] Finished '{dom}' in {time.time() - dt0:.1f}s", flush=True)

        # Save safetensors atlas + manifest + pre-ablation summary FIRST so an ablation error never loses profiling!
        flat_tensors: Dict[str, torch.Tensor] = {}
        for dom, stat_dict in domain_stats.items():
            for stat_name, tensor in stat_dict.items():
                flat_tensors[f"{dom}__{stat_name}"] = tensor.contiguous()
        save_safetensors(flat_tensors, str(out_dir / "atlas_scores.safetensors"))

        manifest = {
            "model": args.model,
            "revision": args.revision,
            "num_layers": len(backbone.layers),
            "intermediate_size": backbone.layers[0].mlp.down_proj.in_features,
            "layer_types": layer_types,
            "domains": args.domains,
            "dataset_sources": sources,
            "cal_samples": args.cal_samples,
            "eval_samples": args.eval_samples,
            "max_seq_len": args.max_seq_len,
            "long_seq_len": args.long_seq_len,
            "causal_ablate": args.causal_ablate,
            "ablate_samples": args.ablate_samples if args.causal_ablate else None,
            "ablate_seq_len": args.ablate_seq_len if args.causal_ablate else None,
            "ablate_long_seq_len": args.ablate_long_seq_len if args.causal_ablate else None,
            "ablate_delta_source": "control_generic" if args.causal_ablate else None,
            "seed": args.seed,
        }
        (out_dir / "atlas_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")

        summary = build_atlas_summary(domain_stats, domain_metrics, None, layer_types, sources)
        (out_dir / "atlas_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

        if args.causal_ablate:
            mean_delta = domain_stats["control_generic"]["mean_residual_delta"]
            print("\n[ablate] Running 52-layer causal mean-ablation (mean delta from 'control_generic')...", flush=True)
            causal_ablation = run_causal_layer_ablation(
                model,
                backbone,
                tokenizer,
                eval_only,
                mean_delta,
                ablate_samples=args.ablate_samples,
                ablate_seq_len=args.ablate_seq_len,
                ablate_long_seq_len=args.ablate_long_seq_len,
                batch_size=args.batch_size,
            )
            summary = build_atlas_summary(domain_stats, domain_metrics, causal_ablation, layer_types, sources)
            (out_dir / "atlas_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

        print(f"\n[done] Saved safetensors atlas + manifest + summary to {out_dir} in {time.time() - t0:.1f}s")
        for k, v in summary["jaccard_by_frac"].items():
            print(
                f"  {k} (chance={v['random_chance_baseline']:.4f}): "
                f"early={v['early_layers_mean']} | mid={v['mid_layers_mean']} | late={v['late_layers_mean']}"
            )

    elif args.cmd == "carve":
        carve_specialist(
            model_id=args.model,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            atlas_dir=args.atlas_dir,
            domain=args.domain,
            keep_ratio=args.keep_ratio,
            out_dir=args.out_dir,
            shared_lower_layers=args.shared_lower_layers,
            dtype=args.dtype,
            overwrite=args.overwrite,
        )

    elif args.cmd == "eval-matrix":
        if args.max_seq_len < 2 or args.long_seq_len < 2 or args.batch_size < 1:
            raise ValueError("--max-seq-len/--long-seq-len must be >= 2 and --batch-size >= 1.")
        run_eval_matrix(
            model_specs=args.models,
            eval_splits_path=args.eval_splits,
            out_json=args.out_json,
            max_seq_len=args.max_seq_len,
            long_seq_len=args.long_seq_len,
            batch_size=args.batch_size,
            dtype=args.dtype,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
        )


if __name__ == "__main__":
    main()
