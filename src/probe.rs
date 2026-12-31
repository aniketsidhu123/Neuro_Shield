//! Linear probes: L2-regularised, class-balanced logistic regression fitted in
//! Rust on captured residual rows. Preprocessing (centering + RMS scaling) is
//! fitted on training rows only and folded into the final weights and bias so
//! inference is a single dot product: `margin(h) = dot(w, h) + b`.

use anyhow::{bail, Result};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct LinearProbe {
    pub layer: usize,
    /// Folded weights in raw residual space.
    pub w: Vec<f32>,
    pub b: f32,
}

impl LinearProbe {
    #[inline]
    pub fn margin(&self, h: &[f32]) -> f32 {
        dot(&self.w, h) + self.b
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // 8 independent accumulators: auto-vectorises well and is deterministic.
    let mut acc = [0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        let i = c * 8;
        for j in 0..8 {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FitConfig {
    pub epochs: usize,
    pub lambda: f32,
    pub lr: f32,
    pub balanced: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            lambda: 0.01,
            lr: 0.5,
            balanced: true,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FitReport {
    pub n: usize,
    pub n_pos: usize,
    pub final_loss: f32,
    pub loss_at_half: f32,
    pub grad_norm: f32,
    pub converged: bool,
    pub train_acc: f32,
}

/// Fit an L2 logistic probe with full-batch gradient descent (Adam) on the
/// standardised features `z = (h - mu) / s` where `mu` is the training mean and
/// `s` the training RMS distance from the mean. Returns weights folded back to
/// raw space: `w_raw = w / s`, `b_raw = b - dot(w_raw, mu)`.
pub fn fit_logistic(
    layer: usize,
    rows: &[Vec<f32>],
    labels: &[bool],
    cfg: &FitConfig,
) -> Result<(LinearProbe, FitReport)> {
    let n = rows.len();
    if n == 0 || n != labels.len() {
        bail!("fit_logistic: {n} rows vs {} labels", labels.len());
    }
    let d = rows[0].len();
    if rows.iter().any(|r| r.len() != d) {
        bail!("fit_logistic: ragged rows");
    }
    if rows.iter().flatten().any(|x| !x.is_finite()) {
        bail!("fit_logistic: non-finite input");
    }
    let n_pos = labels.iter().filter(|&&l| l).count();
    if n_pos == 0 || n_pos == n {
        bail!("fit_logistic: need both classes (pos={n_pos}, n={n})");
    }
    let mut mu = vec![0f64; d];
    for r in rows {
        for (m, &x) in mu.iter_mut().zip(r) {
            *m += x as f64;
        }
    }
    mu.iter_mut().for_each(|m| *m /= n as f64);
    let mut ss = 0f64;
    for r in rows {
        for (m, &x) in mu.iter().zip(r) {
            let c = x as f64 - m;
            ss += c * c;
        }
    }
    let s = (ss / n as f64).sqrt().max(1e-6); // RMS length of centered rows
                                              // Standardised so that mean squared row norm = 1, then scale up by sqrt(d)
                                              // so individual features are O(1).
    let scale = (d as f64).sqrt() / s;
    let z: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| {
            r.iter()
                .zip(&mu)
                .map(|(&x, &m)| ((x as f64 - m) * scale) as f32)
                .collect()
        })
        .collect();
    let (wp, wn) = if cfg.balanced {
        (
            n as f32 / (2.0 * n_pos as f32),
            n as f32 / (2.0 * (n - n_pos) as f32),
        )
    } else {
        (1.0, 1.0)
    };
    let mut w = vec![0f32; d];
    let mut b = 0f32;
    let (mut mw, mut vw) = (vec![0f32; d], vec![0f32; d]);
    let (mut mb, mut vb) = (0f32, 0f32);
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let lr = cfg.lr * 0.01;
    let mut loss_hist = Vec::with_capacity(cfg.epochs);
    let mut gnorm = 0f32;
    let wsum: f32 = labels.iter().map(|&l| if l { wp } else { wn }).sum();
    for epoch in 0..cfg.epochs {
        let mut gw = vec![0f32; d];
        let mut gb = 0f32;
        let mut loss = 0f32;
        for (zi, &yi) in z.iter().zip(labels) {
            let m = dot(&w, zi) + b;
            let p = sigmoid(m);
            let y = if yi { 1.0 } else { 0.0 };
            let sw = if yi { wp } else { wn };
            // numerically stable BCE
            loss += sw * (m.max(0.0) - m * y + (1.0 + (-m.abs()).exp()).ln());
            let g = sw * (p - y);
            for (gwj, &zij) in gw.iter_mut().zip(zi) {
                *gwj += g * zij;
            }
            gb += g;
        }
        loss /= wsum;
        let mut reg = 0f32;
        for (gwj, &wj) in gw.iter_mut().zip(&w) {
            *gwj = *gwj / wsum + cfg.lambda * wj;
            reg += wj * wj;
        }
        gb /= wsum;
        loss += 0.5 * cfg.lambda * reg;
        loss_hist.push(loss);
        gnorm = (gw.iter().map(|g| g * g).sum::<f32>() + gb * gb).sqrt();
        let t = (epoch + 1) as i32;
        for j in 0..d {
            mw[j] = b1 * mw[j] + (1.0 - b1) * gw[j];
            vw[j] = b2 * vw[j] + (1.0 - b2) * gw[j] * gw[j];
            let mh = mw[j] / (1.0 - b1.powi(t));
            let vh = vw[j] / (1.0 - b2.powi(t));
            w[j] -= lr * mh / (vh.sqrt() + eps);
        }
        mb = b1 * mb + (1.0 - b1) * gb;
        vb = b2 * vb + (1.0 - b2) * gb * gb;
        b -= lr * (mb / (1.0 - b1.powi(t))) / ((vb / (1.0 - b2.powi(t))).sqrt() + eps);
    }
    // Fold preprocessing.
    let w_raw: Vec<f32> = w.iter().map(|&x| (x as f64 * scale) as f32).collect();
    let mut b_raw = b as f64;
    for (wr, m) in w_raw.iter().zip(&mu) {
        b_raw -= *wr as f64 * m;
    }
    let probe = LinearProbe {
        layer,
        w: w_raw,
        b: b_raw as f32,
    };
    let correct = rows
        .iter()
        .zip(labels)
        .filter(|(r, &l)| (probe.margin(r) >= 0.0) == l)
        .count();
    let final_loss = *loss_hist.last().unwrap_or(&f32::NAN);
    let loss_at_half = loss_hist.get(cfg.epochs / 2).copied().unwrap_or(f32::NAN);
    let tail_idx = (cfg.epochs * 9 / 10).min(cfg.epochs.saturating_sub(1));
    let loss_tail = loss_hist.get(tail_idx).copied().unwrap_or(final_loss);
    let tail_delta = (loss_tail - final_loss).abs();
    Ok((
        probe,
        FitReport {
            n,
            n_pos,
            final_loss,
            loss_at_half,
            grad_norm: gnorm,
            converged: tail_delta < (5e-3 + 0.02 * loss_tail.abs()) || gnorm < 5e-2,
            train_acc: correct as f32 / n as f32,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..1537).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..1537).map(|i| (i as f32 * 0.11).cos()).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    /// Synthetic (clearly labelled) data: two Gaussian blobs separated along
    /// one direction, with a large common offset to exercise folding.
    #[test]
    fn fits_separable_synthetic_data_and_folds_preprocessing() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let d = 64;
        let mut rows = vec![];
        let mut labels = vec![];
        for i in 0..200 {
            let y = i % 3 == 0; // imbalanced
            let r: Vec<f32> = (0..d)
                .map(|j| 50.0 + rng.gen_range(-1.0..1.0) + if j == 5 && y { 3.0 } else { 0.0 })
                .collect();
            rows.push(r);
            labels.push(y);
        }
        let cfg = FitConfig {
            epochs: 500,
            lr: 1.0,
            ..FitConfig::default()
        };
        let (p, rep) = fit_logistic(3, &rows, &labels, &cfg).unwrap();
        assert!(rep.train_acc > 0.95, "{rep:?}");
        assert!(rep.converged, "{rep:?}");
        assert_eq!(p.w.len(), d);
        assert_eq!(p.layer, 3);
    }

    #[test]
    fn rejects_bad_input() {
        let rows = vec![vec![1.0, f32::NAN], vec![0.0, 1.0]];
        assert!(fit_logistic(0, &rows, &[true, false], &FitConfig::default()).is_err());
        let rows = vec![vec![1.0, 2.0], vec![0.0, 1.0]];
        assert!(fit_logistic(0, &rows, &[true, true], &FitConfig::default()).is_err());
        assert!(fit_logistic(0, &rows, &[true], &FitConfig::default()).is_err());
    }
}
