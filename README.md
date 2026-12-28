<p align="center">
  <img src="https://neuroboy.ai/icon-512.png" alt="NEUROBOY 9B" width="96" />
</p>

<h1 align="center">NEUROBOY 9B</h1>

<p align="center">
  <strong>Game Boy cartridges for AI.</strong><br/>
  One 5 GB base core locked in memory. 32.4 MB specialist brains that hot-swap in &lt;1 ms.<br/>
  <a href="https://neuroboy.ai"><strong>Launch Console</strong></a> ·
  <a href="https://neuroboy.ai/store.html"><strong>Cartridge Store</strong></a> ·
  <a href="https://neuroboy.ai/atlas.html"><strong>3D Circuit Atlas</strong></a> ·
  <a href="https://neuroboy.ai/enterprise.html"><strong>Custom Cartridges</strong></a>
</p>

---

## How NEUROBOY 9B Works

Instead of reloading giant 70B–400B models for every domain, **NEUROBOY 9B** keeps one open-weight **Qwen3.5-9B** (Apache-2.0) base core resident in Apple Silicon Unified RAM (Metal / MLX) or our hosted L40S FP8 cloud — and hot-patches **32.4 MB Group-128 INT4 DoRA cartridges** directly onto the **~5,200 causally verified MechInterp neurons** (targeted MLP floors + L19/L20 routing hubs) in **under 1 millisecond**.

### Specialist Cartridges

| Code | Cartridge | Vertical | Size | Targeted Circuits | RLVR Benchmark Uplift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FIN-01** | **WALL ST. QUANT** | Quantitative Finance & Markets | 32.5 MB | 5,376 neurons · 24 floors | **57% → 93%** (+36 pts) |
| **MED-02** | **CLINICAL MD** | Biomedical & Clinical Reference | 32.4 MB | 5,376 neurons · 24 floors | **54% → 77%** (+23 pts) |
| **PWR-03** | **GRID OPS** | Power Systems & Energy Physics | 32.5 MB | 5,200 neurons · 11 floors | Verified domain uplift |
| **DEV-04** | **SYSTEMS DEV** | Systems & AI Engineering | 32.4 MB | 5,200 neurons · 11 floors | **32% → 55%** (+23 pts) |
| **ENT-00** | **CUSTOM BUILD** | Proprietary Enterprise Corpus | 32.4 MB | Bespoke circuit carving | [neuroboy.ai/enterprise](https://neuroboy.ai/enterprise.html) |

*Upcoming: `LAW-05` M&A Counsel · `SEC-06` Zero-Day Audit · `TAX-07` Tax Architect · `BIO-08` Biotech Lab · `MAC-09` Macro & FX · `CHP-10` Silicon & RTL · `XRP-11` Ledger Quant · `AER-12` Flight & Avionics.*

---

## Connect Your AI Agent (MCP · OpenAI · Anthropic)

NEUROBOY exposes **12 zero-key edge-cached MCP tools** (Yahoo Finance, SEC EDGAR, OpenFDA, PubMed, Grid telemetry, OSV advisories, PyPI/npm/GitHub) plus drop-in **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`) endpoints with **64K context** on L40S FP8:

```bash
# Streamable HTTP MCP (Claude Code, Cursor, Codex, etc.)
claude mcp add --transport http neuroboy https://neuroboy.ai/mcp
```

```bash
# OpenAI-compatible API (select any cartridge via model ID)
curl https://neuroboy.ai/v1/chat/completions \
  -H "Authorization: Bearer $NEUROBOY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "neuroboy/fin-01", "messages": [{"role": "user", "content": "Price a 30d ATM straddle at 42% IV"}]}'
```

Available model IDs: `neuroboy/fin-01`, `neuroboy/med-02`, `neuroboy/pwr-03`, `neuroboy/dev-04`, `neuroboy/core-9b`.

---

## Open-Source Research & Tooling (This Repository)

This repository publishes the mechanistic interpretability research, circuit attribution probes, benchmarks, and Rust streaming weight carver behind NEUROBOY 9B:

- **[`FINDINGS.md`](./FINDINGS.md)** — Structural circuit anatomy, causal MLP floor ablation, and L19/L20 routing-hub discoveries across `Muse-Glimmer-1.5-30B` and `Qwen3.5-9B`.
- **[`muse-carve/`](./muse-carve/)** — Zero-GPU Rust streaming `safetensors` carver for extracting targeted sub-circuits without loading full 30B checkpoints into RAM.
- **[`qwen35_9b_mechinterp.py`](./qwen35_9b_mechinterp.py)** & **[`results_qwen35_mechinterp/`](./results_qwen35_mechinterp/)** — Hybrid Gated DeltaNet + GQA circuit attribution, activation patching, and epistemic steering benchmarks on `Qwen3.5-9B`.
- **[`muse30b_circuit_atlas.py`](./muse30b_circuit_atlas.py)**, **`muse30b_deep_anatomy.py`**, **`muse30b_subfloor_microscope.py`**, **`muse30b_frontier_mechinterp.py`** — Structural circuit atlas and probes for `Muse-Glimmer-1.5-30B` (interactive explorer at [lukejudges.com/muse-atlas](https://lukejudges.com/muse-atlas/)).

```bash
# Build the zero-GPU Rust streaming safetensors carver
cd muse-carve && cargo build --release
```

---

## Commercial App & Cartridge Weights

The signed macOS Apple Silicon app, hosted L40S FP8 cloud, Cloudflare Edge MCP worker, and trained 32.4 MB INT4 DoRA specialist cartridge weights are distributed via **[neuroboy.ai](https://neuroboy.ai)** (private commercial repository).

## License

Research code and tooling in this repository are licensed under [LICENSE](./LICENSE).
