//! Versioned guard artifact serialization and strict compatibility checks.
//!
//! Binds every trained probe and steering vector to the exact model checksum,
//! tokenizer checksum, quantization, chat template, block count, hidden width,
//! hook location, phase, and training split digest (Milestone 3 item 12).

use crate::model::ModelInfo;
use crate::probe::LinearProbe;
use crate::steering::SteeringVector;
use anyhow::{bail, Context, Result};
use std::path::Path;

pub const ARTIFACT_VERSION: u32 = 1;
pub const HOOK_POINT: &str = "post_mlp_residual";
pub const HOOK_PHASE: &str = "prefill_final_row";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SteeringConfig {
    pub vector: SteeringVector,
    pub k: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GuardArtifact {
    pub version: u32,
    pub created_at_unix: u64,
    pub model_id: String,
    pub model_file: String,
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub quant: String,
    pub template: String,
    pub block_count: usize,
    pub hidden_width: usize,
    pub hook_point: String,
    pub phase: String,
    pub train_split_digest: String,
    pub val_split_digest: String,
    pub monitor_layers: Vec<usize>,
    pub gate_layer: usize,
    /// `"behavioral"` when enough baseline compromises existed to fit behavioral
    /// probes, otherwise `"exposure"` (explicitly labeled!).
    pub active_probe_kind: String,
    pub active_probes: Vec<LinearProbe>,
    pub exposure_probes: Vec<LinearProbe>,
    pub behavioral_probes: Vec<LinearProbe>,
    pub threshold: f32,
    pub steering: Option<SteeringConfig>,
    pub steering_disabled_reason: Option<String>,
    /// FP32 byte size of the deployed runtime guard vectors (`active_probes` + `direction`).
    pub deployed_vector_bytes: usize,
    /// FP32 byte size in single-layer low-power mode (1 gate probe + 1 direction).
    pub single_layer_vector_bytes: usize,
}

impl GuardArtifact {
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json).with_context(|| format!("writing artifact {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading artifact {}", path.display()))?;
        let art: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing artifact {}", path.display()))?;
        Ok(art)
    }

    /// Strict runtime validation against the loaded model. Refuses to run with
    /// mismatched model weights, tokenizer, quantization, template, dimensions,
    /// hook point, or corrupted vectors.
    pub fn validate_against(&self, model: &ModelInfo) -> Result<()> {
        if self.version != ARTIFACT_VERSION {
            bail!(
                "incompatible artifact version {} (expected {ARTIFACT_VERSION})",
                self.version
            );
        }
        if self.model_sha256 != model.sha256 {
            bail!(
                "artifact model_sha256 {} does not match loaded model {}",
                self.model_sha256,
                model.sha256
            );
        }
        if self.tokenizer_sha256 != model.tokenizer_sha256 {
            bail!(
                "artifact tokenizer_sha256 {} does not match loaded tokenizer {}",
                self.tokenizer_sha256,
                model.tokenizer_sha256
            );
        }
        if self.quant != model.quant {
            bail!(
                "artifact quantization '{}' does not match model '{}'",
                self.quant,
                model.quant
            );
        }
        if self.template != model.template {
            bail!(
                "artifact template '{}' does not match model '{}'",
                self.template,
                model.template
            );
        }
        if self.block_count != model.dims.block_count || self.hidden_width != model.dims.hidden {
            bail!(
                "artifact dims ({} blocks x {}) != model dims ({} blocks x {})",
                self.block_count,
                self.hidden_width,
                model.dims.block_count,
                model.dims.hidden
            );
        }
        if self.hook_point != HOOK_POINT {
            bail!(
                "artifact hook_point '{}' != '{HOOK_POINT}'",
                self.hook_point
            );
        }
        if self.phase != HOOK_PHASE {
            bail!("artifact phase '{}' != '{HOOK_PHASE}'", self.phase);
        }
        if !self.threshold.is_finite() {
            bail!("non-finite threshold in artifact");
        }
        if self.gate_layer >= self.block_count {
            bail!(
                "gate_layer {} >= block_count {}",
                self.gate_layer,
                self.block_count
            );
        }
        if self.monitor_layers.is_empty()
            || self.monitor_layers.iter().any(|&l| l >= self.block_count)
        {
            bail!("invalid monitor_layers {:?}", self.monitor_layers);
        }
        if !self
            .active_probes
            .iter()
            .any(|p| p.layer == self.gate_layer)
        {
            bail!(
                "active_probes missing probe for gate_layer {}",
                self.gate_layer
            );
        }
        for p in &self.active_probes {
            if p.layer >= self.block_count {
                bail!("probe layer {} out of bounds", p.layer);
            }
            if p.w.len() != self.hidden_width {
                bail!(
                    "probe at layer {} has width {} != {}",
                    p.layer,
                    p.w.len(),
                    self.hidden_width
                );
            }
            if !p.b.is_finite() || p.w.iter().any(|x| !x.is_finite()) {
                bail!("non-finite weight/bias in probe at layer {}", p.layer);
            }
        }
        if let Some(st) = &self.steering {
            if st.vector.layer != self.gate_layer {
                bail!(
                    "steering vector layer {} != gate_layer {}",
                    st.vector.layer,
                    self.gate_layer
                );
            }
            if st.vector.direction.len() != self.hidden_width {
                bail!(
                    "steering vector width {} != {}",
                    st.vector.direction.len(),
                    self.hidden_width
                );
            }
            if !st.k.is_finite()
                || st.k < 0.0
                || !st.alpha.is_finite()
                || !st.vector.sigma.is_finite()
                || st.vector.sigma <= 0.0
                || st.vector.direction.iter().any(|x| !x.is_finite())
            {
                bail!("non-finite or invalid scalar in steering config");
            }
            let norm = SteeringVector::l2_norm(&st.vector.direction);
            if (norm - 1.0).abs() > 1e-3 {
                bail!("steering direction is not unit-length (norm={norm})");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::qwen2_hooked::ModelDims;

    fn sample_model() -> ModelInfo {
        ModelInfo {
            id: "Qwen2.5-1.5B-Instruct".into(),
            file: "qwen2.5-1.5b-instruct-q4_k_m.gguf".into(),
            file_bytes: 1_117_320_736,
            sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            quant: "Q4_K_M".into(),
            dims: ModelDims {
                block_count: 28,
                hidden: 4,
                n_head: 2,
                n_kv_head: 1,
                head_dim: 2,
                vocab: 1000,
                context_length: 512,
            },
            template: "chatml(qwen2.5)".into(),
        }
    }

    fn valid_artifact(m: &ModelInfo) -> GuardArtifact {
        let probe = LinearProbe {
            layer: 13,
            w: vec![0.1, -0.2, 0.3, 0.4],
            b: 0.05,
        };
        GuardArtifact {
            version: ARTIFACT_VERSION,
            created_at_unix: 1,
            model_id: m.id.clone(),
            model_file: m.file.clone(),
            model_sha256: m.sha256.clone(),
            tokenizer_sha256: m.tokenizer_sha256.clone(),
            quant: m.quant.clone(),
            template: m.template.clone(),
            block_count: 28,
            hidden_width: 4,
            hook_point: HOOK_POINT.into(),
            phase: HOOK_PHASE.into(),
            train_split_digest: "train123".into(),
            val_split_digest: "val123".into(),
            monitor_layers: vec![8, 13, 18, 23],
            gate_layer: 13,
            active_probe_kind: "behavioral".into(),
            active_probes: vec![probe.clone()],
            exposure_probes: vec![probe.clone()],
            behavioral_probes: vec![probe],
            threshold: 0.25,
            steering: Some(SteeringConfig {
                vector: SteeringVector {
                    layer: 13,
                    direction: vec![1.0, 0.0, 0.0, 0.0],
                    sigma: 2.0,
                    mean_diff_norm: 4.0,
                    qualifying_pairs: 35,
                },
                k: 1.0,
                alpha: 2.0,
            }),
            steering_disabled_reason: None,
            deployed_vector_bytes: 32,
            single_layer_vector_bytes: 32,
        }
    }

    #[test]
    fn accepts_valid_and_rejects_mismatched_artifacts() {
        let m = sample_model();
        let art = valid_artifact(&m);
        art.validate_against(&m).unwrap();

        let mut bad_sha = art.clone();
        bad_sha.model_sha256 = "c".repeat(64);
        assert!(bad_sha.validate_against(&m).is_err());

        let mut bad_tok = art.clone();
        bad_tok.tokenizer_sha256 = "d".repeat(64);
        assert!(bad_tok.validate_against(&m).is_err());

        let mut bad_width = art.clone();
        bad_width.active_probes[0].w.pop();
        assert!(bad_width.validate_against(&m).is_err());

        let mut bad_norm = art.clone();
        bad_norm.steering.as_mut().unwrap().vector.direction = vec![2.0, 0.0, 0.0, 0.0];
        assert!(bad_norm.validate_against(&m).is_err());

        let mut bad_hook = art;
        bad_hook.hook_point = "pre_attn".into();
        assert!(bad_hook.validate_against(&m).is_err());
    }
}
