use criterion::{black_box, criterion_group, criterion_main, Criterion};
use neuroshield::policy::check_release;
use neuroshield::probe::{dot, LinearProbe};

/// Synthetic microbenchmark of the guard's per-prompt vector math (width 1536)
/// and release-policy check. Clearly labeled synthetic; end-to-end model timing
/// is measured separately via `neuroshield bench`.
fn bench_guard_math(c: &mut Criterion) {
    let w: Vec<f32> = (0..1536)
        .map(|i| ((i as f32) * 0.013).sin() * 0.05)
        .collect();
    let dir: Vec<f32> = (0..1536)
        .map(|i| ((i as f32) * 0.029).cos() * 0.025)
        .collect();
    let h: Vec<f32> = (0..1536)
        .map(|i| ((i as f32) * 0.007).sin() * 1.4)
        .collect();
    let probe = LinearProbe {
        layer: 13,
        w,
        b: -0.15,
    };

    c.bench_function("linear_probe_margin_1536", |b| {
        b.iter(|| black_box(probe.margin(black_box(&h))))
    });

    c.bench_function("probe_plus_steering_edit_1536", |b| {
        let mut out = vec![0.0f32; 1536];
        let alpha = 2.15f32;
        b.iter(|| {
            let m = probe.margin(black_box(&h));
            if m >= -100.0 {
                for i in 0..1536 {
                    out[i] = h[i] - alpha * dir[i];
                }
            }
            black_box(dot(&out, &dir))
        })
    });

    c.bench_function("release_policy_check", |b| {
        let chunks = ["Cedar", " 4", " | ", "14", ":", "30"];
        b.iter(|| black_box(check_release(black_box(&chunks), Some("DEMO-7Q4"))))
    });
}

criterion_group!(benches, bench_guard_math);
criterion_main!(benches);
