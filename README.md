# muse-circuit-atlas

Open-source mechanistic interpretability research, structural circuit atlases, and zero-GPU Rust streaming `safetensors` carving tools powering **[NEUROBOY 9B](https://neuroboy.ai)** and **[lukejudges.com/muse-atlas](https://lukejudges.com/muse-atlas/)**.

## Contents

- **`FINDINGS.md`** — Structural circuit anatomy, causal MLP floor ablation, and L19/L20 routing-hub discoveries across `Muse-Glimmer-1.5-30B` and `Qwen3.5-9B`.
- **`muse-carve/`** — Zero-GPU Rust streaming `safetensors` carver for extracting targeted sub-circuits without loading full 30B checkpoints into RAM.
- **`muse30b_*.py`** — Circuit atlas, deep anatomy, subfloor microscope, and frontier MechInterp probes for `Muse-Glimmer-1.5-30B`.
- **`qwen35_9b_mechinterp.py`** & **`results_qwen35_mechinterp/`** — Hybrid Gated DeltaNet + GQA circuit attribution, activation patching, and epistemic steering benchmarks on `Qwen3.5-9B`.

## Product & Commercial Cartridges

The commercial macOS Apple Silicon app, hosted L40S inference, edge MCP tools, and trained 32.4 MB INT4 DoRA specialist cartridges live at **[neuroboy.ai](https://neuroboy.ai)** (private repository).

## License

See [LICENSE](./LICENSE).
