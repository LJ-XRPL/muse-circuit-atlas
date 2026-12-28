# Muse-Glimmer-1.5-30B: 52-Layer Mechanistic & Causal Circuit Map (Run 1)

**Model:** `meta-models/Muse-Glimmer-1.5-30B` (BF16, 52 layers, `hidden_size=6656`, `intermediate_size=19968`, `[3x sliding_attention (RoPE 500k), 1x full_attention (NoPE)]` with `self_attn.gate_proj`)
**Hardware & Runtime:** 1× NVIDIA GH200 (96 GB HBM3), 15m 10s total (`transformers 5.28.0.dev0` @ `f49b28ca`, `torch 2.11.0+cu128`)
**Raw data:** [`results/muse-glimmer-1.5-30b-run1/atlas_summary.json`](results/muse-glimmer-1.5-30b-run1/atlas_summary.json) · [`atlas_manifest.json`](results/muse-glimmer-1.5-30b-run1/atlas_manifest.json)

## Key Findings

### 1. Non-Uniform MLP Channel Specialization (`19,968` channels/layer)
Cross-domain Jaccard overlap of top-25% Wanda MLP channels (random chance = **`0.1429`**, identical = `1.0000`):
- **Early layers (`L00–L16`):** **`0.2982`** *(high specialization — domain syntax, scripts, lexical feature extraction)*
- **Sharp specialization trough at `L21–L23`:** Jaccard drops to **`0.201–0.244`** (`L22` = **`0.201`** is the single most disjoint layer in the entire 52-layer model), before peaking in shared overlap across **`L25–L37`** (mid-third mean **`0.4188`**).
- **Late layers (`L34–L51`):** **`0.3677`** *(diverges again toward domain output/execution)*
- Most disjoint pair: **`code` vs `control_generic` = `0.2759`** (~57% of each domain's top-25% channels are unshared); `code` vs `multilingual` = `0.2863`; `math` vs `multilingual` = `0.3238`.

### 2. Candidate Specialist Layers (Exploratory 52×5 Causal Mean-Ablation, `n=16`/domain)
Replacing each layer's residual update (positions `1..T-1`, preserving BOS sink at position 0) with the `FineWeb-Edu` (`control_generic`) mean delta surfaces distinct layer clusters. *(Note: reported 95% bootstrap CIs are for each domain's raw $\Delta$NLL, not paired cross-domain differences; `long_science` uses `2,560` tokens vs `512` elsewhere to cross the 2,048-token sliding window, so length and domain are intentionally co-varied there.)*

| Domain | Top Interior Candidate Floors (excl. `L00`/`L51`; raw $\Delta$NLL ± 95% CI; ratio vs. median other domain floored at `0.005`) | Notes |
| :--- | :--- | :--- |
| **`multilingual`** *(Aya non-Latin)* | **L02**: `+0.232 ± 0.060` (**12.3×**) · **L03 (Global)**: `+0.113 ± 0.038` (**22.5×**) · **L01**: `+0.149 ± 0.079` (**9.2×**) | Largest impacts at boundaries too (`L00`: `+0.277`, `L51`: `+0.874`); early script ingestion + late decoding. |
| **`long_science`** *(PubMedQA packed >2,048 tok)* | **L03 (1st Global NoPE)**: `+0.064 ± 0.011` (**12.7×**) · **L04**: `+0.040 ± 0.012` (**4.0×**) | Hypothesis: `L03` (first Global NoPE layer) helps route >2,048-token context (note `multilingual` is also high at `L03`–`L04`). |
| **`math`** *(GSM8K)* | **L25**: `+0.058 ± 0.024` (**4.0×**) · **L26**: `+0.080 ± 0.024` (**2.5×**) · **L30**: `+0.077 ± 0.028` (**2.9×**) | Clusters around `L23`, `L25–L26`, `L30`, `L38` (while `L29` is `-0.007`). |
| **`code`** *(MBPP)* | **L22**: `+0.100 ± 0.021` (**1.8×**) · **L23 (Global)**: `+0.070 ± 0.016` (**2.0×**) · **L31 (Global)**: `+0.078 ± 0.018` (**1.7×**) | Highest interior Global/Local causal ratio (`1.07×`, excl. `L00`/`L51`); `L22` is also the lowest-Jaccard layer overall. |
| **`tool_json`** *(Glaive FC v2)* | **L05**: `+0.039 ± 0.008` (**2.9×**) · **L09**: `+0.031 ± 0.004` (**1.9×**) · **L39 (Global)**: `+0.051 ± 0.012` (**1.25×**) | Strong relative sensitivity at `L05`/`L09` (and raw sensitivity at `L21`/`L38`/`L51`); lowest interior Global/Local ratio (`0.72×`, excl. `L00`/`L51`). |

### 3. The `L07–L19` "Quiet Zone" (Mean-Replaceable Layers)
- **`L12`, `L13`, `L14`** are nearly **mean-replaceable** across all 5 domains (replacing their residual update with the `FineWeb-Edu` mean changes NLL by only `+0.004` to `+0.008`).
- **4 consecutive Global NoPE layers (`L07`, `L11`, `L15`, `L19`)** rank in the **bottom 10 least-critical layers** under mean-ablation (even where raw Block Influence is nonzero).
- On `tool_json`, mean-ablating `L11`, `L13`, `L14`, `L15`, or `L19` slightly *improves* NLL (`-0.006` to `-0.015`).

### 4. Attention → MLP Handoff, Gate Sparsity & Late Unembedding Rotation
- **Attention → MLP shift (`control_generic`):** `attn/mlp` residual norm ratio drops from **`1.141`** in Early (`L00–L16`) to **`0.772`** in Mid (`L17–L33`) and **`0.664`** in Late (`L34–L51`), confirming that mid/late computation is strongly MLP-dominated.
- **Built-in dynamic attention sparsity (`self_attn.gate_proj`):** Mean gate openness (`sigmoid`) is only **`0.155–0.192`** (~81–84% closed). `long_science` (>2,048 tokens) shows the highest Global-to-Sliding gate openness ratio (`0.9300`).
- **Late unembedding rotation:** Raw Logit Lens stays `<50%` top-1 agreement until `L49–L51`, and **`L51`** carries the largest single-layer causal impact (`+0.308` mean $\Delta$NLL; `+0.874` on multilingual). Keep `L50–L51` intact when carving.

---

## Complete 52-Layer Table

| Layer | Attn Type | Top-25% Jaccard | Block Infl. (`ctrl`) | Attn/MLP (`ctrl`) | $\Delta$NLL Code | $\Delta$NLL Math | $\Delta$NLL Tool | $\Delta$NLL LongSci | $\Delta$NLL Multi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L00 | local | 0.421 | 0.327 | 1.87 | +0.007 | +0.029 | +0.021 | +0.076 | +0.277 |
| L01 | local | 0.388 | 0.273 | 1.77 | +0.008 | -0.026 | +0.025 | +0.027 | +0.149 |
| L02 | local | 0.248 | 0.234 | 1.38 | +0.022 | +0.012 | +0.016 | +0.034 | +0.232 |
| L03 | GLOBAL | 0.294 | 0.242 | 1.54 | +0.005 | -0.023 | -0.004 | +0.064 | +0.113 |
| L04 | local | 0.332 | 0.227 | 1.18 | +0.016 | +0.004 | -0.001 | +0.040 | +0.065 |
| L05 | local | 0.290 | 0.235 | 1.27 | +0.002 | +0.010 | +0.039 | +0.017 | +0.045 |
| L06 | local | 0.253 | 0.228 | 0.72 | +0.032 | +0.034 | -0.009 | +0.018 | +0.043 |
| L07 | GLOBAL | 0.274 | 0.310 | 0.81 | +0.006 | +0.011 | +0.000 | +0.011 | +0.013 |
| L08 | local | 0.270 | 0.303 | 1.00 | +0.008 | +0.025 | -0.008 | +0.006 | +0.036 |
| L09 | local | 0.271 | 0.229 | 1.16 | +0.018 | +0.025 | +0.031 | +0.003 | +0.013 |
| L10 | local | 0.250 | 0.218 | 0.97 | +0.002 | +0.017 | +0.018 | +0.023 | +0.013 |
| L11 | GLOBAL | 0.280 | 0.129 | 0.95 | +0.012 | +0.025 | -0.011 | +0.005 | +0.015 |
| L12 | local | 0.307 | 0.107 | 1.08 | +0.002 | +0.016 | +0.003 | +0.000 | +0.017 |
| L13 | local | 0.280 | 0.074 | 0.89 | +0.011 | +0.015 | -0.006 | +0.003 | +0.012 |
| L14 | local | 0.279 | 0.087 | 0.97 | +0.010 | +0.015 | -0.009 | +0.003 | +0.003 |
| L15 | GLOBAL | 0.291 | 0.098 | 0.85 | +0.015 | +0.042 | -0.015 | +0.005 | +0.015 |
| L16 | local | 0.341 | 0.107 | 0.98 | +0.022 | +0.058 | +0.009 | +0.005 | +0.048 |
| L17 | local | 0.322 | 0.109 | 0.99 | +0.015 | +0.032 | +0.000 | +0.013 | +0.022 |
| L18 | local | 0.332 | 0.104 | 0.91 | +0.019 | -0.002 | +0.006 | +0.020 | +0.034 |
| L19 | GLOBAL | 0.348 | 0.121 | 0.82 | +0.020 | +0.029 | -0.006 | +0.014 | +0.008 |
| L20 | local | 0.356 | 0.127 | 0.74 | +0.040 | +0.032 | +0.010 | +0.018 | +0.035 |
| L21 | local | 0.209 | 0.138 | 0.73 | +0.049 | +0.053 | +0.063 | +0.065 | +0.073 |
| L22 | local | 0.201 | 0.124 | 0.60 | +0.100 | +0.056 | +0.052 | +0.057 | +0.073 |
| L23 | GLOBAL | 0.244 | 0.146 | 0.65 | +0.070 | +0.076 | +0.019 | +0.035 | +0.036 |
| L24 | local | 0.326 | 0.133 | 0.79 | +0.047 | +0.024 | -0.014 | +0.033 | +0.054 |
| L25 | local | 0.431 | 0.107 | 0.75 | +0.014 | +0.058 | -0.004 | +0.015 | +0.041 |
| L26 | local | 0.416 | 0.084 | 0.80 | +0.050 | +0.080 | +0.021 | +0.022 | +0.041 |
| L27 | GLOBAL | 0.432 | 0.087 | 0.86 | +0.043 | +0.025 | +0.014 | +0.015 | +0.020 |
| L28 | local | 0.499 | 0.073 | 0.77 | +0.020 | +0.033 | +0.006 | +0.017 | +0.032 |
| L29 | local | 0.558 | 0.086 | 0.74 | +0.038 | -0.007 | +0.006 | +0.019 | +0.021 |
| L30 | local | 0.581 | 0.082 | 0.76 | +0.031 | +0.077 | +0.005 | +0.022 | +0.043 |
| L31 | GLOBAL | 0.603 | 0.071 | 0.79 | +0.078 | +0.058 | +0.037 | +0.028 | +0.058 |
| L32 | local | 0.635 | 0.075 | 0.70 | +0.035 | +0.048 | +0.033 | +0.027 | +0.084 |
| L33 | local | 0.629 | 0.065 | 0.74 | +0.060 | +0.066 | +0.042 | +0.020 | +0.042 |
| L34 | local | 0.585 | 0.065 | 0.74 | +0.042 | +0.019 | +0.031 | +0.022 | +0.035 |
| L35 | GLOBAL | 0.513 | 0.102 | 0.77 | +0.064 | +0.018 | +0.051 | +0.043 | +0.054 |
| L36 | local | 0.527 | 0.113 | 0.72 | +0.038 | +0.039 | +0.032 | +0.028 | +0.039 |
| L37 | local | 0.407 | 0.135 | 0.73 | +0.042 | +0.048 | +0.025 | +0.034 | +0.058 |
| L38 | local | 0.271 | 0.097 | 0.81 | +0.069 | +0.074 | +0.066 | +0.046 | +0.076 |
| L39 | GLOBAL | 0.402 | 0.117 | 0.77 | +0.043 | +0.032 | +0.051 | +0.039 | +0.079 |
| L40 | local | 0.250 | 0.099 | 0.69 | +0.055 | +0.036 | +0.034 | +0.063 | +0.097 |
| L41 | local | 0.270 | 0.107 | 0.66 | +0.040 | +0.025 | +0.039 | +0.038 | +0.078 |
| L42 | local | 0.272 | 0.100 | 0.64 | +0.043 | +0.050 | +0.047 | +0.042 | +0.085 |
| L43 | GLOBAL | 0.244 | 0.104 | 0.63 | +0.045 | +0.016 | +0.049 | +0.049 | +0.085 |
| L44 | local | 0.262 | 0.094 | 0.52 | +0.057 | +0.018 | +0.057 | +0.047 | +0.110 |
| L45 | local | 0.333 | 0.099 | 0.64 | +0.050 | +0.016 | +0.035 | +0.039 | +0.139 |
| L46 | local | 0.386 | 0.098 | 0.58 | +0.019 | +0.020 | +0.015 | +0.036 | +0.105 |
| L47 | GLOBAL | 0.406 | 0.094 | 0.67 | +0.039 | +0.015 | +0.001 | +0.021 | +0.089 |
| L48 | local | 0.355 | 0.114 | 0.67 | +0.048 | +0.011 | +0.028 | +0.033 | +0.107 |
| L49 | local | 0.372 | 0.106 | 0.58 | +0.048 | -0.007 | +0.023 | +0.034 | +0.127 |
| L50 | local | 0.360 | 0.109 | 0.59 | +0.081 | +0.053 | +0.059 | +0.063 | +0.134 |
| L51 | GLOBAL | 0.405 | 0.170 | 0.54 | +0.149 | +0.164 | +0.116 | +0.239 | +0.874 |

## Reproduction
```bash
python3 muse30b_circuit_atlas.py profile \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --cal-samples 128 --eval-samples 48 \
  --max-seq-len 1024 --long-seq-len 3072 \
  --batch-size 2 \
  --causal-ablate --ablate-samples 16 --ablate-seq-len 512 --ablate-long-seq-len 2560 \
  --out-dir ./atlas_run1 --overwrite
```
