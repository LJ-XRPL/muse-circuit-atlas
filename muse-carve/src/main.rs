use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

#[derive(Parser, Debug)]
#[command(
    name = "muse-carve",
    about = "Zero-GPU, streaming low-RAM Rust safetensors carver for Muse-Glimmer-1.5-30B"
)]
struct Args {
    /// Local directory containing the parent Muse-Glimmer Hugging Face checkpoint
    #[arg(long)]
    model_dir: PathBuf,

    /// Directory containing atlas_scores.safetensors and atlas_manifest.json
    #[arg(long)]
    atlas_dir: PathBuf,

    /// Domain name to carve (e.g. code, math, tool_json, long_science, multilingual, control_generic)
    #[arg(long)]
    domain: String,

    /// Fraction of MLP intermediate channels to keep, in (0.0, 1.0]
    #[arg(long, default_value_t = 0.50)]
    keep_ratio: f64,

    /// Align kept intermediate_size to this multiple (128 recommended for Tensor Cores)
    #[arg(long, default_value_t = 128)]
    align: usize,

    /// Number of lower layers (0..K-1) that use control_generic scores (shared lower trunk)
    #[arg(long, default_value_t = 0)]
    shared_lower_layers: usize,

    /// Output directory for the carved Hugging Face checkpoint
    #[arg(long)]
    out_dir: PathBuf,

    /// Allow writing into a non-empty output directory
    #[arg(long, default_value_t = false)]
    overwrite: bool,
}

#[derive(Debug, Deserialize)]
struct AtlasManifest {
    model: String,
    revision: Option<String>,
    num_layers: usize,
    intermediate_size: usize,
}

#[derive(Debug, Serialize)]
struct CarveMetadata {
    parent_model_name: String,
    atlas_model: String,
    atlas_revision: Option<String>,
    domain: String,
    orig_intermediate_size: usize,
    carved_intermediate_size: usize,
    keep_ratio_actual: f64,
    shared_lower_layers: usize,
    total_params: u64,
    total_params_billions: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct SafetensorsIndex {
    #[serde(default)]
    metadata: serde_json::Value,
    weight_map: BTreeMap<String, String>,
}

#[derive(Default, Clone, Copy)]
struct LayerCarveCoverage {
    gate: u32,
    up: u32,
    down: u32,
}

fn align_dim(dim: usize, multiple: usize, max_dim: usize) -> usize {
    let m = multiple.max(1);
    let aligned = (dim / m).max(1) * m;
    aligned.min(max_dim)
}

fn validate_single_shard_filename(shard_rel: &str) -> Result<&str> {
    let p = Path::new(shard_rel);
    let comps: Vec<Component<'_>> = p.components().collect();
    if comps.len() != 1 || !matches!(comps[0], Component::Normal(_)) {
        bail!("Invalid shard filename in index (must be a single normal filename): '{shard_rel}'");
    }
    if !shard_rel.ends_with(".safetensors") {
        bail!("Invalid shard filename in index (must end with .safetensors): '{shard_rel}'");
    }
    Ok(shard_rel)
}

fn load_f32_2d_tensor(st: &SafeTensors<'_>, key: &str) -> Result<(usize, usize, Vec<f32>)> {
    let view = st
        .tensor(key)
        .with_context(|| format!("Missing tensor '{key}' in atlas_scores.safetensors"))?;
    if view.dtype() != Dtype::F32 {
        bail!("Expected F32 tensor for '{key}', got {:?}", view.dtype());
    }
    let shape = view.shape();
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        bail!("Expected non-empty 2D tensor for '{key}', got shape {:?}", shape);
    }
    let bytes = view.data();
    let expected = shape[0]
        .checked_mul(shape[1])
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow!("Tensor size overflow for '{key}'"))?;
    if bytes.len() != expected {
        bail!("Byte length mismatch for '{key}': {} != {}", bytes.len(), expected);
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let vals: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if vals.iter().any(|v| !v.is_finite()) {
        bail!("Non-finite values found in atlas tensor '{key}'");
    }
    Ok((shape[0], shape[1], vals))
}

fn compute_kept_indices(
    wanda: &[f32],
    control: Option<&[f32]>,
    num_layers: usize,
    orig_inter: usize,
    target_inter: usize,
    shared_lower_layers: usize,
) -> Vec<Vec<usize>> {
    (0..num_layers)
        .into_par_iter()
        .map(|lid| {
            let src = if lid < shared_lower_layers {
                control.expect("control scores validated earlier")
            } else {
                wanda
            };
            let row = &src[lid * orig_inter..(lid + 1) * orig_inter];
            let mut idx: Vec<usize> = (0..orig_inter).collect();
            idx.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
            idx.truncate(target_inter);
            idx.sort_unstable();
            idx
        })
        .collect()
}

enum MlpSliceKind {
    GateWeight(usize),
    UpWeight(usize),
    Bias1D(usize),
    DownWeight(usize),
}

fn classify_mlp_tensor(name: &str) -> Result<Option<MlpSliceKind>> {
    // Matches `model.language_model.layers.{L}.mlp.*` and `model.layers.{L}.mlp.*`.
    // Rejects any unrecognized `.mlp.` tensor in text layers so we never silently produce
    // an internally inconsistent checkpoint (e.g. fused MLPs or quant scales).
    let Some(after_layers) = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."))
    else {
        return Ok(None);
    };
    let Some((layer_str, rest)) = after_layers.split_once('.') else {
        return Ok(None);
    };
    let Ok(lid) = layer_str.parse::<usize>() else {
        return Ok(None);
    };
    match rest {
        "mlp.gate_proj.weight" => Ok(Some(MlpSliceKind::GateWeight(lid))),
        "mlp.up_proj.weight" => Ok(Some(MlpSliceKind::UpWeight(lid))),
        "mlp.gate_proj.bias" | "mlp.up_proj.bias" => Ok(Some(MlpSliceKind::Bias1D(lid))),
        "mlp.down_proj.weight" => Ok(Some(MlpSliceKind::DownWeight(lid))),
        "mlp.down_proj.bias" => Ok(None), // output dim is hidden_size (unchanged)
        other if other.starts_with("mlp.") => {
            bail!(
                "Unrecognized text MLP tensor '{name}'. Refusing to leave it unsliced while \
                 shrinking intermediate_size."
            );
        }
        _ => Ok(None),
    }
}

fn elem_size(dtype: Dtype) -> Result<usize> {
    let sz = dtype.size();
    if sz == 0 {
        bail!("Unsupported zero-byte dtype {:?}", dtype);
    }
    Ok(sz)
}

fn slice_tensor_bytes(
    name: &str,
    view: &TensorView<'_>,
    kind: &MlpSliceKind,
    kept: &[Vec<usize>],
    orig_inter: usize,
) -> Result<(Vec<usize>, Vec<u8>)> {
    let shape = view.shape();
    let esz = elem_size(view.dtype())?;
    let raw = view.data();

    match *kind {
        MlpSliceKind::GateWeight(lid) | MlpSliceKind::UpWeight(lid) => {
            if shape.len() != 2 || shape[0] != orig_inter || shape[1] == 0 {
                bail!(
                    "Unexpected shape {:?} for row-sliced tensor '{name}' (expected [{orig_inter}, H>0])",
                    shape
                );
            }
            let idx = kept
                .get(lid)
                .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?;
            let cols = shape[1];
            let row_bytes = cols
                .checked_mul(esz)
                .ok_or_else(|| anyhow!("Overflow on '{name}'"))?;
            let mut out = vec![0u8; idx.len() * row_bytes];
            out.par_chunks_exact_mut(row_bytes)
                .enumerate()
                .for_each(|(out_r, dst)| {
                    let src_r = idx[out_r];
                    let src_off = src_r * row_bytes;
                    dst.copy_from_slice(&raw[src_off..src_off + row_bytes]);
                });
            Ok((vec![idx.len(), cols], out))
        }
        MlpSliceKind::Bias1D(lid) => {
            if shape.len() != 1 || shape[0] != orig_inter {
                bail!(
                    "Unexpected shape {:?} for bias tensor '{name}' (expected [{orig_inter}])",
                    shape
                );
            }
            let idx = kept
                .get(lid)
                .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?;
            let mut out = Vec::with_capacity(idx.len() * esz);
            for &src_i in idx {
                let off = src_i * esz;
                out.extend_from_slice(&raw[off..off + esz]);
            }
            Ok((vec![idx.len()], out))
        }
        MlpSliceKind::DownWeight(lid) => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] != orig_inter {
                bail!(
                    "Unexpected shape {:?} for col-sliced tensor '{name}' (expected [H>0, {orig_inter}])",
                    shape
                );
            }
            let idx = kept
                .get(lid)
                .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?;
            let rows = shape[0];
            let in_row_bytes = orig_inter * esz;
            let out_row_bytes = idx.len() * esz;
            let mut out = vec![0u8; rows * out_row_bytes];
            out.par_chunks_exact_mut(out_row_bytes)
                .enumerate()
                .for_each(|(r, dst_row)| {
                    let src_row_off = r * in_row_bytes;
                    for (out_c, &src_c) in idx.iter().enumerate() {
                        let s = src_row_off + src_c * esz;
                        let d = out_c * esz;
                        dst_row[d..d + esz].copy_from_slice(&raw[s..s + esz]);
                    }
                });
            Ok((vec![rows, idx.len()], out))
        }
    }
}

enum ShardData<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl ShardData<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            ShardData::Borrowed(s) => s,
            ShardData::Owned(v) => v.as_slice(),
        }
    }
}

fn process_shard(
    in_shard: &Path,
    out_shard: &Path,
    kept: &[Vec<usize>],
    orig_inter: usize,
    coverage: &mut [LayerCarveCoverage],
) -> Result<(u64, u64)> {
    let file = File::open(in_shard).with_context(|| format!("Open shard {}", in_shard.display()))?;
    // SAFETY: Caller must ensure parent checkpoint files are not concurrently modified or
    // truncated while `muse-carve` is running (standard invariant for read-only HF checkpoints).
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("Deserialize safetensors {}", in_shard.display()))?;

    let mut entries: Vec<(String, Dtype, Vec<usize>, ShardData<'_>)> = Vec::new();
    let mut total_params: u64 = 0;
    let mut total_bytes: u64 = 0;

    for name in st.names() {
        let view = st.tensor(name)?;
        let dtype = view.dtype();
        let (shape, data) = if let Some(kind) = classify_mlp_tensor(name)? {
            match kind {
                MlpSliceKind::GateWeight(lid) => {
                    coverage
                        .get_mut(lid)
                        .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?
                        .gate += 1;
                }
                MlpSliceKind::UpWeight(lid) => {
                    coverage
                        .get_mut(lid)
                        .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?
                        .up += 1;
                }
                MlpSliceKind::DownWeight(lid) => {
                    coverage
                        .get_mut(lid)
                        .ok_or_else(|| anyhow!("Layer {lid} out of bounds for '{name}'"))?
                        .down += 1;
                }
                MlpSliceKind::Bias1D(_) => {}
            }
            let (s, buf) = slice_tensor_bytes(name, &view, &kind, kept, orig_inter)?;
            (s, ShardData::Owned(buf))
        } else {
            // Zero-copy passthrough directly from mmap for all unchanged tensors!
            (view.shape().to_vec(), ShardData::Borrowed(view.data()))
        };
        let params: u64 = shape.iter().map(|&d| d as u64).product();
        total_params += params;
        total_bytes += data.as_slice().len() as u64;
        entries.push((name.to_string(), dtype, shape, data));
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(entries.len());
    for (name, dtype, shape, data) in &entries {
        let tv = TensorView::new(*dtype, shape.clone(), data.as_slice())?;
        views.push((name.clone(), tv));
    }

    // Write to a sibling temp file and atomically rename into place so hardlinks/symlinks
    // in out_dir can never truncate a mapped parent shard and crashes never leave partial files.
    let tmp_name = format!(
        ".{}.tmp.{}",
        out_shard
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("shard"),
        std::process::id()
    );
    let tmp_path = out_shard.with_file_name(tmp_name);

    let mut metadata = HashMap::new();
    metadata.insert("format".to_string(), "pt".to_string());
    if let Err(e) = safetensors::tensor::serialize_to_file(views, &Some(metadata), &tmp_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| format!("Write temp carved shard {}", tmp_path.display()));
    }
    fs::rename(&tmp_path, out_shard)
        .with_context(|| format!("Rename carved shard into {}", out_shard.display()))?;

    Ok((total_params, total_bytes))
}

fn validate_parent_config(
    cfg: &serde_json::Value,
    expected_layers: usize,
    expected_inter: usize,
) -> Result<()> {
    let section = cfg.get("text_config").unwrap_or(cfg);
    let cfg_layers = section
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("Parent config.json missing num_hidden_layers"))?
        as usize;
    let cfg_inter = section
        .get("intermediate_size")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("Parent config.json missing intermediate_size"))?
        as usize;
    if cfg_layers != expected_layers {
        bail!(
            "Parent config.json num_hidden_layers ({cfg_layers}) != atlas manifest ({expected_layers})"
        );
    }
    if cfg_inter != expected_inter {
        bail!(
            "Parent config.json intermediate_size ({cfg_inter}) != atlas manifest ({expected_inter})"
        );
    }
    Ok(())
}

fn carve_checkpoint(args: &Args) -> Result<CarveMetadata> {
    if !args.keep_ratio.is_finite() || args.keep_ratio <= 0.0 || args.keep_ratio > 1.0 {
        bail!(
            "--keep-ratio must be finite and in (0.0, 1.0], got {}",
            args.keep_ratio
        );
    }
    if !args.model_dir.is_dir() {
        bail!(
            "--model-dir does not exist or is not a directory: {}",
            args.model_dir.display()
        );
    }

    let cfg_path = args.model_dir.join("config.json");
    if !cfg_path.is_file() {
        bail!("Parent checkpoint missing required config.json: {}", cfg_path.display());
    }
    let mut cfg: serde_json::Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;

    let src_canon = fs::canonicalize(&args.model_dir)?;
    if args.out_dir.exists() {
        let out_canon = fs::canonicalize(&args.out_dir)?;
        if out_canon == src_canon {
            bail!("--out-dir cannot be the same directory as --model-dir");
        }
        if fs::read_dir(&args.out_dir)?.next().is_some() && !args.overwrite {
            bail!(
                "Output directory {} is non-empty; pass --overwrite to replace",
                args.out_dir.display()
            );
        }
    }

    let manifest_path = args.atlas_dir.join("atlas_manifest.json");
    let scores_path = args.atlas_dir.join("atlas_scores.safetensors");
    let manifest: AtlasManifest = serde_json::from_str(
        &fs::read_to_string(&manifest_path)
            .with_context(|| format!("Read {}", manifest_path.display()))?,
    )?;
    validate_parent_config(&cfg, manifest.num_layers, manifest.intermediate_size)?;

    if args.shared_lower_layers > manifest.num_layers {
        bail!(
            "--shared-lower-layers ({}) exceeds num_layers ({})",
            args.shared_lower_layers,
            manifest.num_layers
        );
    }

    let scores_file = File::open(&scores_path)
        .with_context(|| format!("Open {}", scores_path.display()))?;
    // SAFETY: Caller must ensure atlas_scores.safetensors is not modified concurrently.
    let scores_mmap = unsafe { Mmap::map(&scores_file)? };
    let atlas_st = SafeTensors::deserialize(&scores_mmap)?;

    let wanda_key = format!("{}__wanda_mlp", args.domain);
    let (nl, orig_inter, wanda) = load_f32_2d_tensor(&atlas_st, &wanda_key)?;
    if nl != manifest.num_layers || orig_inter != manifest.intermediate_size {
        bail!(
            "Atlas tensor shape ({nl}, {orig_inter}) != manifest ({}, {})",
            manifest.num_layers,
            manifest.intermediate_size
        );
    }

    let control = if args.shared_lower_layers > 0 {
        let (cnl, ci, cvals) = load_f32_2d_tensor(&atlas_st, "control_generic__wanda_mlp")?;
        if cnl != nl || ci != orig_inter {
            bail!("control_generic__wanda_mlp shape mismatch");
        }
        Some(cvals)
    } else {
        None
    };

    let target_inter = if (args.keep_ratio - 1.0).abs() < 1e-12 {
        orig_inter
    } else {
        align_dim(
            (orig_inter as f64 * args.keep_ratio).round() as usize,
            args.align,
            orig_inter,
        )
    };
    let kept = compute_kept_indices(
        &wanda,
        control.as_deref(),
        nl,
        orig_inter,
        target_inter,
        args.shared_lower_layers,
    );

    fs::create_dir_all(&args.out_dir)?;

    // Clean stale shards/index when overwriting so old layouts cannot mix with new outputs
    if args.overwrite {
        for entry in fs::read_dir(&args.out_dir)? {
            let p = entry?.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".safetensors") || name == "model.safetensors.index.json" {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }

    let index_path = args.model_dir.join("model.safetensors.index.json");
    let mut coverage = vec![LayerCarveCoverage::default(); nl];
    let mut total_params: u64 = 0;
    let mut total_bytes: u64 = 0;

    if index_path.is_file() {
        let mut idx: SafetensorsIndex =
            serde_json::from_str(&fs::read_to_string(&index_path)?)?;
        let mut unique_shards: Vec<String> = Vec::new();
        for shard_rel in idx.weight_map.values() {
            let valid = validate_single_shard_filename(shard_rel)?;
            unique_shards.push(valid.to_string());
        }
        unique_shards.sort();
        unique_shards.dedup();
        if unique_shards.is_empty() {
            bail!("model.safetensors.index.json has an empty weight_map");
        }

        for (i, shard_name) in unique_shards.iter().enumerate() {
            let in_shard = args.model_dir.join(shard_name);
            let out_shard = args.out_dir.join(shard_name);
            let (p, b) = process_shard(&in_shard, &out_shard, &kept, orig_inter, &mut coverage)?;
            total_params += p;
            total_bytes += b;
            eprintln!(
                "[muse-carve] ({}/{}) carved {}",
                i + 1,
                unique_shards.len(),
                shard_name
            );
        }
        idx.metadata = serde_json::json!({ "total_size": total_bytes });
        fs::write(
            args.out_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&idx)?,
        )?;
    } else {
        let in_single = args.model_dir.join("model.safetensors");
        if !in_single.is_file() {
            bail!(
                "Neither model.safetensors.index.json nor model.safetensors found in {}",
                args.model_dir.display()
            );
        }
        let (p, b) = process_shard(
            &in_single,
            &args.out_dir.join("model.safetensors"),
            &kept,
            orig_inter,
            &mut coverage,
        )?;
        total_params += p;
        total_bytes += b;
    }

    // Verify every single layer had gate_proj, up_proj, and down_proj carved exactly once!
    for (lid, cov) in coverage.iter().enumerate() {
        if cov.gate != 1 || cov.up != 1 || cov.down != 1 {
            bail!(
                "Incomplete MLP carve on layer {lid}: gate={}, up={}, down={} (expected 1 each). \
                 Check parent tensor naming.",
                cov.gate,
                cov.up,
                cov.down
            );
        }
    }

    // Update config.json
    if let Some(tc) = cfg.get_mut("text_config").and_then(|v| v.as_object_mut()) {
        tc.insert("intermediate_size".to_string(), serde_json::json!(target_inter));
    }
    if let Some(obj) = cfg.as_object_mut() {
        if obj.contains_key("intermediate_size") {
            obj.insert("intermediate_size".to_string(), serde_json::json!(target_inter));
        }
    }
    fs::write(args.out_dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    // Copy tokenizer, processor, generation & license metadata files verbatim
    for fname in [
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "LICENSE",
    ] {
        let src = args.model_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, args.out_dir.join(fname))?;
        }
    }

    // Save kept_channel_indices.safetensors (I32)
    let kept_bufs: Vec<(String, Vec<u8>)> = kept
        .iter()
        .enumerate()
        .map(|(lid, idx)| {
            let mut bytes = Vec::with_capacity(idx.len() * 4);
            for &c in idx {
                let ci = i32::try_from(c).context("Channel index exceeds i32::MAX")?;
                bytes.extend_from_slice(&ci.to_le_bytes());
            }
            Ok((format!("layer_{lid}"), bytes))
        })
        .collect::<Result<_>>()?;
    let kept_views: Vec<(String, TensorView<'_>)> = kept_bufs
        .iter()
        .map(|(k, b)| Ok((k.clone(), TensorView::new(Dtype::I32, vec![target_inter], b)?)))
        .collect::<Result<_>>()?;
    safetensors::tensor::serialize_to_file(
        kept_views,
        &None,
        &args.out_dir.join("kept_channel_indices.safetensors"),
    )?;

    let parent_name = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("parent")
        .to_string();
    let meta = CarveMetadata {
        parent_model_name: parent_name,
        atlas_model: manifest.model,
        atlas_revision: manifest.revision,
        domain: args.domain.clone(),
        orig_intermediate_size: orig_inter,
        carved_intermediate_size: target_inter,
        keep_ratio_actual: (target_inter as f64) / (orig_inter as f64),
        shared_lower_layers: args.shared_lower_layers,
        total_params,
        total_params_billions: ((total_params as f64) / 1e9 * 1000.0).round() / 1000.0,
    };
    fs::write(
        args.out_dir.join("carve_metadata.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;

    let _ = total_bytes;
    Ok(meta)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let meta = carve_checkpoint(&args)?;
    println!(
        "[muse-carve] Done! Carved '{}' ({} -> {} MLP channels, {:.1}%, {:.3}B total params) -> {}",
        meta.domain,
        meta.orig_intermediate_size,
        meta.carved_intermediate_size,
        meta.keep_ratio_actual * 100.0,
        meta.total_params_billions,
        args.out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("muse_carve_test_{tag}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn roundtrip_carves_mlp_and_preserves_other_tensors() {
        let root = temp_dir("rt");
        let model_dir = root.join("parent");
        let atlas_dir = root.join("atlas");
        let out_dir = root.join("carved");
        fs::create_dir_all(&model_dir).unwrap();
        fs::create_dir_all(&atlas_dir).unwrap();

        let gate_w = f32_bytes(&[10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]);
        let up_w = gate_w.clone();
        let down_w = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let vision_w = f32_bytes(&[42.0, 43.0]);

        let views = vec![
            ("model.language_model.layers.0.mlp.gate_proj.weight", TensorView::new(Dtype::F32, vec![4, 2], &gate_w).unwrap()),
            ("model.language_model.layers.0.mlp.up_proj.weight", TensorView::new(Dtype::F32, vec![4, 2], &up_w).unwrap()),
            ("model.language_model.layers.0.mlp.down_proj.weight", TensorView::new(Dtype::F32, vec![2, 4], &down_w).unwrap()),
            ("model.vision_tower.layers.0.attn.q_proj.weight", TensorView::new(Dtype::F32, vec![2], &vision_w).unwrap()),
        ];
        safetensors::tensor::serialize_to_file(views, &None, &model_dir.join("model.safetensors")).unwrap();
        fs::write(
            model_dir.join("config.json"),
            r#"{"text_config": {"hidden_size": 2, "intermediate_size": 4, "num_hidden_layers": 1}}"#,
        )
        .unwrap();

        let scores_bytes = f32_bytes(&[0.1, 5.0, 0.2, 9.0]);
        let atlas_views = vec![(
            "code__wanda_mlp",
            TensorView::new(Dtype::F32, vec![1, 4], &scores_bytes).unwrap(),
        )];
        safetensors::tensor::serialize_to_file(atlas_views, &None, &atlas_dir.join("atlas_scores.safetensors")).unwrap();
        fs::write(
            atlas_dir.join("atlas_manifest.json"),
            r#"{"model": "test/muse", "revision": null, "num_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap();

        let args = Args {
            model_dir: model_dir.clone(),
            atlas_dir: atlas_dir.clone(),
            domain: "code".to_string(),
            keep_ratio: 0.50,
            align: 2,
            shared_lower_layers: 0,
            out_dir: out_dir.clone(),
            overwrite: false,
        };
        let meta = carve_checkpoint(&args).unwrap();
        assert_eq!(meta.carved_intermediate_size, 2);

        let data = fs::read(out_dir.join("model.safetensors")).unwrap();
        let st = SafeTensors::deserialize(&data).unwrap();
        let g = st.tensor("model.language_model.layers.0.mlp.gate_proj.weight").unwrap();
        assert_eq!(g.shape(), &[2, 2]);
        let g_vals: Vec<f32> = g.data().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(g_vals, vec![20.0, 21.0, 40.0, 41.0]);

        let d = st.tensor("model.language_model.layers.0.mlp.down_proj.weight").unwrap();
        assert_eq!(d.shape(), &[2, 2]);
        let d_vals: Vec<f32> = d.data().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(d_vals, vec![2.0, 4.0, 6.0, 8.0]);

        let v = st.tensor("model.vision_tower.layers.0.attn.q_proj.weight").unwrap();
        assert_eq!(v.shape(), &[2]);

        let cfg: serde_json::Value = serde_json::from_str(&fs::read_to_string(out_dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(cfg["text_config"]["intermediate_size"], 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_traversal_shard_paths_and_unrecognized_mlp_tensors() {
        assert!(validate_single_shard_filename("../../evil.safetensors").is_err());
        assert!(validate_single_shard_filename("sub/shard.safetensors").is_err());
        assert!(validate_single_shard_filename("shard.bin").is_err());
        assert!(validate_single_shard_filename("model-00001-of-00012.safetensors").is_ok());

        assert!(classify_mlp_tensor("model.language_model.layers.0.mlp.gate_up_proj.weight").is_err());
        assert!(classify_mlp_tensor("model.language_model.layers.0.mlp.down_proj.weight_scale").is_err());
        assert!(classify_mlp_tensor("model.language_model.layers.0.mlp.down_proj.bias").unwrap().is_none());
    }
}
