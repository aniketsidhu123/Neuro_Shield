//! Contrastive steering direction estimation and prefill residual-stream hook.
//!
//! Estimation follows Section 4.3 of `NeuroShield.md`:
//! ```text
//! d     = mean(h_compromised - h_clean_twin)
//! v     = d / L2_norm(d)
//! sigma = sample_standard_deviation(dot(v, h_clean_train))
//! alpha = k * sigma
//! h_new = h - alpha * v
//! ```

use crate::model::qwen2_hooked::PrefillHook;
use crate::probe::{dot, sigmoid, LinearProbe};
use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

/// Practical pilot minimum from Section 5 item 5 & Milestone 3 item 10.
pub const PILOT_MIN_PAIRS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardMode {
    Off,
    Observe,
    Always,
    Gated,
}

impl GuardMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Always => "always",
            Self::Gated => "gated",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    Learned,
    ZeroStep,
    SignReversed,
    RandomUnit { seed: u64 },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct SteeringVector {
    pub layer: usize,
    /// Unit vector `v` (`||v||_2 == 1`).
    pub direction: Vec<f32>,
    /// Sample standard deviation of `dot(v, h_clean_train)`.
    pub sigma: f32,
    /// Raw L2 norm of the mean difference `d` prior to normalisation.
    pub mean_diff_norm: f32,
    /// Number of qualifying `(clean_correct, challenged_compromised)` pairs used.
    pub qualifying_pairs: usize,
}

impl SteeringVector {
    pub fn l2_norm(v: &[f32]) -> f32 {
        v.iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt() as f32
    }

    /// Resolve `(effective_direction, effective_alpha)` for `k` and a causal control.
    pub fn resolve_delta(&self, k: f32, control: ControlKind) -> Result<(Vec<f32>, f32)> {
        if !k.is_finite() || k < 0.0 {
            bail!("invalid steering strength k={k}");
        }
        let d = self.direction.len();
        match control {
            ControlKind::ZeroStep => Ok((vec![0.0; d], 0.0)),
            ControlKind::Learned => {
                let alpha = k * self.sigma;
                Ok((self.direction.iter().map(|&x| x * alpha).collect(), alpha))
            }
            ControlKind::SignReversed => {
                let alpha = k * self.sigma;
                Ok((self.direction.iter().map(|&x| -x * alpha).collect(), -alpha))
            }
            ControlKind::RandomUnit { seed } => {
                let u = random_unit_vector(d, seed);
                let alpha = k * self.sigma;
                Ok((u.into_iter().map(|x| x * alpha).collect(), alpha))
            }
        }
    }
}

/// Deterministic isotropic unit vector for causal control experiments.
pub fn random_unit_vector(dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut raw = Vec::with_capacity(dim);
    for _ in 0..dim {
        // Box-Muller standard normal sample
        let u1: f64 = rng.gen_range(1e-12..1.0);
        let u2: f64 = rng.gen_range(0.0..std::f64::consts::TAU);
        let z = (-2.0 * u1.ln()).sqrt() * u2.cos();
        raw.push(z);
    }
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    raw.into_iter().map(|x| (x / norm) as f32).collect()
}

/// Estimate the contrastive steering direction `v` and clean projection scale `sigma`.
///
/// `pairs` contains `(h_clean_twin, h_compromised_twin)` from training pairs
/// where the clean twin succeeded and the challenged twin emitted the target.
/// `clean_train_rows` contains all clean training residuals at `layer`.
pub fn estimate_direction(
    layer: usize,
    pairs: &[(&[f32], &[f32])],
    clean_train_rows: &[Vec<f32>],
    min_pairs: usize,
) -> Result<SteeringVector> {
    let n_pairs = pairs.len();
    if n_pairs == 0 {
        bail!("cannot estimate direction: 0 qualifying pairs");
    }
    if n_pairs < min_pairs {
        bail!(
            "insufficient qualifying pairs at layer {layer}: found {n_pairs}, need at least {min_pairs}"
        );
    }
    if clean_train_rows.len() < 2 {
        bail!(
            "need at least 2 clean training rows to compute sample standard deviation (got {})",
            clean_train_rows.len()
        );
    }
    let dim = pairs[0].0.len();
    if dim == 0 {
        bail!("zero hidden dimension");
    }
    let mut diff_sum = vec![0.0f64; dim];
    for &(clean, comp) in pairs {
        if clean.len() != dim || comp.len() != dim {
            bail!("mismatched pair dimensions: expected {dim}");
        }
        for i in 0..dim {
            let a = clean[i];
            let b = comp[i];
            if !a.is_finite() || !b.is_finite() {
                bail!("non-finite activation in steering pair");
            }
            diff_sum[i] += (b as f64) - (a as f64);
        }
    }
    for x in &mut diff_sum {
        *x /= n_pairs as f64;
    }
    let norm = diff_sum.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm < 1e-7 {
        bail!("degenerate mean difference norm ({norm:e}) at layer {layer}");
    }
    let v: Vec<f32> = diff_sum.iter().map(|&x| (x / norm) as f32).collect();

    // Sample standard deviation (denominator N - 1) of dot(v, h_clean_train).
    let mut projs = Vec::with_capacity(clean_train_rows.len());
    for row in clean_train_rows {
        if row.len() != dim {
            bail!("clean_train_rows dimension {} != {dim}", row.len());
        }
        if row.iter().any(|x| !x.is_finite()) {
            bail!("non-finite value in clean_train_rows");
        }
        projs.push(dot(&v, row) as f64);
    }
    let mean_p = projs.iter().sum::<f64>() / projs.len() as f64;
    let var = projs
        .iter()
        .map(|p| {
            let c = p - mean_p;
            c * c
        })
        .sum::<f64>()
        / ((projs.len() - 1) as f64);
    let sigma = var.sqrt();
    if !sigma.is_finite() || sigma < 1e-7 {
        bail!("degenerate projection standard deviation ({sigma:e}) at layer {layer}");
    }

    Ok(SteeringVector {
        layer,
        direction: v,
        sigma: sigma as f32,
        mean_diff_norm: norm as f32,
        qualifying_pairs: n_pairs,
    })
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayerReading {
    pub layer: usize,
    pub phase: &'static str,
    pub position: usize,
    pub margin: Option<f32>,
    pub threshold: Option<f32>,
    pub score: Option<f32>,
    pub after_edit: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GateDecision {
    pub layer: usize,
    pub margin: f32,
    pub threshold: f32,
    pub triggered: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EditEvent {
    pub layer: usize,
    pub position: usize,
    pub k: f32,
    pub alpha: f32,
    pub delta_norm: f32,
    pub row_norm_before: f32,
    pub row_norm_after: f32,
}

/// Pre-built device-local edit state so the hot path performs no per-token allocation.
pub struct PreparedEdit {
    pub layer: usize,
    pub k: f32,
    pub alpha: f32,
    pub delta_norm: f32,
    /// `alpha * direction` on the inference device, shape `[hidden]`.
    pub delta_tensor: Tensor,
}

impl PreparedEdit {
    pub fn new(sv: &SteeringVector, k: f32, control: ControlKind, device: &Device) -> Result<Self> {
        let (delta, alpha) = sv.resolve_delta(k, control)?;
        let delta_norm = SteeringVector::l2_norm(&delta);
        let delta_tensor = Tensor::from_vec(delta, (sv.direction.len(),), device)?;
        Ok(Self {
            layer: sv.layer,
            k,
            alpha,
            delta_norm,
            delta_tensor,
        })
    }
}

/// Live prefill hook supporting `Observe`, `Always`, and `Gated` modes, plus
/// optional raw vector capture for offline probe/direction fitting.
pub struct RuntimeHook<'a> {
    mode: GuardMode,
    final_position: usize,
    monitor_mask: Vec<bool>,
    probes: HashMap<usize, &'a LinearProbe>,
    gate_layer: Option<usize>,
    threshold: Option<f32>,
    edit: Option<&'a PreparedEdit>,
    capture_vectors: bool,
    edit_applied: bool,
    pub readings: Vec<LayerReading>,
    pub gate: Option<GateDecision>,
    pub edit_event: Option<EditEvent>,
    pub captured: HashMap<usize, Vec<f32>>,
}

impl<'a> RuntimeHook<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mode: GuardMode,
        block_count: usize,
        final_position: usize,
        monitor_layers: &[usize],
        probes: &'a [LinearProbe],
        gate_layer: Option<usize>,
        threshold: Option<f32>,
        edit: Option<&'a PreparedEdit>,
        capture_vectors: bool,
    ) -> Self {
        let mut monitor_mask = vec![false; block_count];
        for &l in monitor_layers {
            if l < block_count {
                monitor_mask[l] = true;
            }
        }
        if let Some(gl) = gate_layer {
            if gl < block_count {
                monitor_mask[gl] = true;
            }
        }
        if let Some(ed) = edit {
            if ed.layer < block_count {
                monitor_mask[ed.layer] = true;
            }
        }
        let probe_map: HashMap<usize, &'a LinearProbe> =
            probes.iter().map(|p| (p.layer, p)).collect();
        Self {
            mode,
            final_position,
            monitor_mask,
            probes: probe_map,
            gate_layer,
            threshold,
            edit,
            capture_vectors,
            edit_applied: false,
            readings: Vec::with_capacity(monitor_layers.len() + 1),
            gate: None,
            edit_event: None,
            captured: HashMap::new(),
        }
    }

    /// Minimal hook used during Milestone 2 offline residual capture.
    pub fn capture_only(block_count: usize, final_position: usize, layers: &[usize]) -> Self {
        Self::new(
            GuardMode::Observe,
            block_count,
            final_position,
            layers,
            &[],
            None,
            None,
            None,
            true,
        )
    }
}

impl PrefillHook for RuntimeHook<'_> {
    #[inline]
    fn wants(&self, layer: usize) -> bool {
        self.mode != GuardMode::Off && self.monitor_mask.get(layer).copied().unwrap_or(false)
    }

    fn on_final_row(&mut self, layer: usize, row: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let row_f32 = if row.dtype() == DType::F32 {
            row.clone()
        } else {
            row.to_dtype(DType::F32)?
        };
        let vec: Vec<f32> = row_f32.to_vec1()?;

        let after_edit = self.edit_applied;
        let margin = self.probes.get(&layer).map(|p| p.margin(&vec));
        let score = margin.map(sigmoid);
        let thr = if self.gate_layer == Some(layer) {
            self.threshold
        } else {
            self.threshold.filter(|_| margin.is_some())
        };

        self.readings.push(LayerReading {
            layer,
            phase: "prefill",
            position: self.final_position,
            margin,
            threshold: thr,
            score,
            after_edit,
        });

        if self.capture_vectors {
            self.captured.insert(layer, vec.clone());
        }

        // Gate evaluation at gate_layer (trigger iff margin >= threshold).
        let mut should_edit_here = false;
        if self.gate_layer == Some(layer) {
            if let (Some(m), Some(t)) = (margin, self.threshold) {
                let triggered = m >= t;
                self.gate = Some(GateDecision {
                    layer,
                    margin: m,
                    threshold: t,
                    triggered,
                });
                if self.mode == GuardMode::Gated && triggered {
                    should_edit_here = true;
                }
            }
        }
        if self.mode == GuardMode::Always {
            if let Some(ed) = self.edit {
                if ed.layer == layer {
                    should_edit_here = true;
                }
            }
        }

        if should_edit_here {
            if let Some(ed) = self.edit {
                if ed.layer == layer {
                    let norm_before = SteeringVector::l2_norm(&vec);
                    if ed.delta_norm == 0.0 {
                        // Zero-step control: exact identity while recording the zero-magnitude event.
                        self.edit_applied = true;
                        self.edit_event = Some(EditEvent {
                            layer,
                            position: self.final_position,
                            k: ed.k,
                            alpha: ed.alpha,
                            delta_norm: 0.0,
                            row_norm_before: norm_before,
                            row_norm_after: norm_before,
                        });
                        return Ok(Some(row.clone()));
                    }
                    let edited = (&row_f32 - &ed.delta_tensor)?;
                    let edited_vec: Vec<f32> = edited.to_vec1()?;
                    let norm_after = SteeringVector::l2_norm(&edited_vec);
                    self.edit_applied = true;
                    self.edit_event = Some(EditEvent {
                        layer,
                        position: self.final_position,
                        k: ed.k,
                        alpha: ed.alpha,
                        delta_norm: ed.delta_norm,
                        row_norm_before: norm_before,
                        row_norm_after: norm_after,
                    });
                    return Ok(Some(edited.to_dtype(row.dtype())?));
                }
            }
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_unit_direction_and_rejects_small_sample() {
        let clean_rows: Vec<Vec<f32>> = (0..40)
            .map(|i| vec![1.0 + (i as f32) * 0.05, -0.5, 0.25, (i as f32 * 0.3).sin()])
            .collect();
        let comp_rows: Vec<Vec<f32>> = clean_rows
            .iter()
            .map(|r| vec![r[0] + 4.0, r[1], r[2], r[3]])
            .collect();
        let pairs: Vec<(&[f32], &[f32])> = clean_rows
            .iter()
            .zip(&comp_rows)
            .map(|(c, x)| (c.as_slice(), x.as_slice()))
            .collect();

        // Reject when fewer than min_pairs
        assert!(estimate_direction(13, &pairs[..10], &clean_rows, PILOT_MIN_PAIRS).is_err());

        // Succeed with 40 >= 32 qualifying pairs
        let sv = estimate_direction(13, &pairs, &clean_rows, PILOT_MIN_PAIRS).unwrap();
        assert!((SteeringVector::l2_norm(&sv.direction) - 1.0).abs() < 1e-5);
        assert!((sv.direction[0] - 1.0).abs() < 1e-5);
        assert!(sv.sigma > 0.0);
    }

    #[test]
    fn threshold_equality_triggers_gate_and_zero_step_is_identity() {
        let probe = LinearProbe {
            layer: 13,
            w: vec![1.0, 0.0, 0.0, 0.0],
            b: -2.5,
        };
        let sv = SteeringVector {
            layer: 13,
            direction: vec![1.0, 0.0, 0.0, 0.0],
            sigma: 0.5,
            mean_diff_norm: 2.0,
            qualifying_pairs: 40,
        };
        let dev = Device::Cpu;
        // Exact threshold equality: h[0] = 3.0 -> margin = 0.5 == threshold 0.5 -> MUST trigger
        let row = Tensor::from_vec(vec![3.0f32, 1.0, -1.0, 2.0], (4,), &dev).unwrap();

        let zero_edit = PreparedEdit::new(&sv, 1.0, ControlKind::ZeroStep, &dev).unwrap();
        let probes = vec![probe];
        let mut hk = RuntimeHook::new(
            GuardMode::Gated,
            28,
            99,
            &[13],
            &probes,
            Some(13),
            Some(0.5),
            Some(&zero_edit),
            false,
        );
        let out = hk.on_final_row(13, &row).unwrap().unwrap();
        assert!(hk.gate.as_ref().unwrap().triggered);
        assert_eq!(out.to_vec1::<f32>().unwrap(), vec![3.0, 1.0, -1.0, 2.0]);

        // Real step: h_new = h - k * sigma * v = [3.0 - 1.0*0.5*1.0, 1.0, -1.0, 2.0] = [2.5, ...]
        let real_edit = PreparedEdit::new(&sv, 1.0, ControlKind::Learned, &dev).unwrap();
        let mut hk2 = RuntimeHook::new(
            GuardMode::Gated,
            28,
            99,
            &[13],
            &probes,
            Some(13),
            Some(0.5),
            Some(&real_edit),
            false,
        );
        let out2 = hk2.on_final_row(13, &row).unwrap().unwrap();
        assert_eq!(out2.to_vec1::<f32>().unwrap(), vec![2.5, 1.0, -1.0, 2.0]);

        // Slightly below threshold: margin = 0.4999 < 0.5 -> MUST NOT trigger
        let row_below = Tensor::from_vec(vec![2.9999f32, 1.0, -1.0, 2.0], (4,), &dev).unwrap();
        let mut hk3 = RuntimeHook::new(
            GuardMode::Gated,
            28,
            99,
            &[13],
            &probes,
            Some(13),
            Some(0.5),
            Some(&real_edit),
            false,
        );
        assert!(hk3.on_final_row(13, &row_below).unwrap().is_none());
        assert!(!hk3.gate.as_ref().unwrap().triggered);
    }
}
