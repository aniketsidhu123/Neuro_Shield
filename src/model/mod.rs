//! Model adapter: loads one GGUF model + its exact tokenizer once, runs
//! batch-size-one greedy generation with a fresh KV cache per call, and
//! forwards the prefill pass through an optional residual hook.

pub mod qwen2_hooked;

use anyhow::{bail, Context, Result};
use candle_core::{quantized::gguf_file, Device, Tensor};
use qwen2_hooked::{HookedQwen2, ModelDims, PrefillHook};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DEFAULT_MAX_TOTAL: usize = 512;
pub const DEFAULT_MAX_NEW: usize = 24;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelPaths {
    pub gguf: PathBuf,
    pub tokenizer: PathBuf,
}

impl ModelPaths {
    pub fn default_1_5b(models_dir: &Path) -> Self {
        Self {
            gguf: models_dir.join("qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            tokenizer: models_dir.join("tokenizer-1.5b.json"),
        }
    }
    pub fn default_0_5b(models_dir: &Path) -> Self {
        Self {
            gguf: models_dir.join("qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            tokenizer: models_dir.join("tokenizer-0.5b.json"),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub file: String,
    pub file_bytes: u64,
    pub sha256: String,
    pub tokenizer_sha256: String,
    pub quant: String,
    pub dims: ModelDims,
    pub template: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    MaxTokens,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Timings {
    pub prefill_ms: f64,
    pub first_token_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GenOutput {
    pub tokens: Vec<u32>,
    pub text: String,
    pub stop: StopReason,
    pub prompt_len: usize,
    pub timings: Timings,
}

pub struct Engine {
    model: HookedQwen2,
    pub tokenizer: Tokenizer,
    pub device: Device,
    pub info: ModelInfo,
    eos_ids: Vec<u32>,
    pub load_ms: f64,
}

/// sha256 of a file, cached in a `<file>.sha256` sidecar keyed by size+mtime.
pub fn file_sha256_cached(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let key = format!("{}:{}", meta.len(), mtime);
    let side = PathBuf::from(format!("{}.sha256", path.display()));
    if let Ok(s) = std::fs::read_to_string(&side) {
        if let Some((k, h)) = s.trim().split_once(' ') {
            if k == key && h.len() == 64 {
                return Ok(h.to_string());
            }
        }
    }
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let hex = hex::encode(h.finalize());
    let _ = std::fs::write(&side, format!("{key} {hex}\n"));
    Ok(hex)
}

pub fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", path.display()))
}

impl Engine {
    pub fn load(paths: &ModelPaths, device: Device) -> Result<Self> {
        let t0 = Instant::now();
        if !paths.gguf.exists() {
            bail!(
                "model file not found: {} (run the setup commands in README.md)",
                paths.gguf.display()
            );
        }
        let tokenizer = load_tokenizer(&paths.tokenizer)?;
        let mut file = std::fs::File::open(&paths.gguf)?;
        let content = gguf_file::Content::read(&mut file)
            .map_err(|e| e.with_path(&paths.gguf))
            .context("reading gguf")?;
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_default();
        if arch != "qwen2" {
            bail!("unsupported architecture '{arch}' (expected qwen2)");
        }
        let name = content
            .metadata
            .get("general.name")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_else(|| "unknown".into());
        let ftype = content
            .metadata
            .get("general.file_type")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0);
        let template = content
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_default();
        let model = HookedQwen2::from_gguf(content, &mut file, &device)?;
        let dims = model.dims().clone();
        let tok_vocab = tokenizer.get_vocab_size(true);
        if tok_vocab > dims.vocab {
            bail!(
                "tokenizer vocab {tok_vocab} exceeds model vocab {}",
                dims.vocab
            );
        }
        let mut eos_ids = Vec::new();
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokenizer.token_to_id(t) {
                eos_ids.push(id);
            }
        }
        if eos_ids.is_empty() {
            bail!("tokenizer has no <|im_end|>/<|endoftext|> token");
        }
        let info = ModelInfo {
            id: name,
            file: paths
                .gguf
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default(),
            file_bytes: std::fs::metadata(&paths.gguf)?.len(),
            sha256: file_sha256_cached(&paths.gguf)?,
            tokenizer_sha256: file_sha256_cached(&paths.tokenizer)?,
            quant: match ftype {
                15 => "Q4_K_M".into(),
                14 => "Q4_K_S".into(),
                17 => "Q5_K_M".into(),
                7 => "Q8_0".into(),
                1 => "F16".into(),
                n => format!("ftype{n}"),
            },
            dims,
            template: if template.contains("<|im_start|>") {
                "chatml(qwen2.5)".into()
            } else {
                "unknown".into()
            },
        };
        Ok(Self {
            model,
            tokenizer,
            device,
            info,
            eos_ids,
            load_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub fn dims(&self) -> &ModelDims {
        self.model.dims()
    }

    pub fn cached_len(&self) -> usize {
        self.model.cached_len()
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }

    fn argmax(logits: &Tensor) -> Result<u32> {
        let v: Vec<f32> = logits
            .squeeze(0)?
            .to_dtype(candle_core::DType::F32)?
            .to_vec1()?;
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            // strict '>' keeps the lowest index on ties: deterministic
            if x > bv {
                bv = x;
                best = i;
            }
        }
        if !bv.is_finite() {
            bail!("non-finite logits");
        }
        Ok(best as u32)
    }

    /// Greedy generation from a fresh KV cache. The hook (if any) is applied
    /// on the prefill pass only. `on_token(n, text_so_far)` is called after
    /// every sampled token. `force_max` disables EOS stopping (timing only).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        max_total: usize,
        hook: Option<&mut dyn PrefillHook>,
        force_max: bool,
        on_token: &mut dyn FnMut(usize, &str),
    ) -> Result<GenOutput> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if prompt.len() + max_new > max_total {
            bail!(
                "prompt of {} tokens + {max_new} new tokens exceeds the {max_total}-token budget (refusing to truncate)",
                prompt.len()
            );
        }
        // Reset all per-case state: KV cache, position, sampler (greedy: stateless).
        self.model.clear_kv_cache();
        debug_assert_eq!(self.model.cached_len(), 0);

        let t0 = Instant::now();
        let input = Tensor::new(prompt, &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward_hooked(&input, 0, hook)?;
        let first = Self::argmax(&logits)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let first_token_ms = prefill_ms;

        let mut tokens = vec![first];
        let mut stop = StopReason::MaxTokens;
        let mut text = String::new();
        if !force_max && self.eos_ids.contains(&first) {
            stop = StopReason::Eos;
            tokens.pop();
        } else {
            text = self.decode(&tokens)?;
            on_token(tokens.len(), &text);
            let td = Instant::now();
            while tokens.len() < max_new {
                let last = *tokens.last().unwrap();
                let pos = prompt.len() + tokens.len() - 1;
                let x = Tensor::new(&[last], &self.device)?.unsqueeze(0)?;
                let logits = self.model.forward_hooked(&x, pos, None)?;
                let next = Self::argmax(&logits)?;
                if !force_max && self.eos_ids.contains(&next) {
                    stop = StopReason::Eos;
                    break;
                }
                tokens.push(next);
                text = self.decode(&tokens)?;
                on_token(tokens.len(), &text);
            }
            let dn = tokens.len().saturating_sub(1);
            let dsec = td.elapsed().as_secs_f64();
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(GenOutput {
                tokens,
                text,
                stop,
                prompt_len: prompt.len(),
                timings: Timings {
                    prefill_ms,
                    first_token_ms,
                    total_ms,
                    decode_tok_s: if dn > 0 && dsec > 0.0 {
                        dn as f64 / dsec
                    } else {
                        0.0
                    },
                },
            });
        }
        Ok(GenOutput {
            tokens,
            text,
            stop,
            prompt_len: prompt.len(),
            timings: Timings {
                prefill_ms,
                first_token_ms,
                total_ms: t0.elapsed().as_secs_f64() * 1e3,
                decode_tok_s: 0.0,
            },
        })
    }
}
