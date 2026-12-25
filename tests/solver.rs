mod common;

use common::Rng;
use symplectic_opt::NaturalGradient;

/// Strongly correlated SPD matrix: a shared factor plus small independent noise.
fn correlated(rng: &mut Rng, n: usize, noise: f64) -> Vec<Vec<f64>> {
    let shared: Vec<f64> = (0..n).map(|_| 1.0 + 0.1 * rng.signed()).collect();
    let own: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..n).map(|_| rng.signed()).collect())
        .collect();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let extra: f64 = (0..n).map(|k| own[i][k] * own[j][k]).sum();
                    shared[i] * shared[j] + noise * extra
                })
                .collect()
        })
        .collect()
}

/// max |(F + damping I) x - g|, relative to the size of the terms.
fn backward_error(f: &[Vec<f64>], damping: f64, x: &[f64], g: &[f64]) -> f64 {
    let mut worst: f64 = 0.0;
    let mut size: f64 = 0.0;
    for i in 0..g.len() {
        let mut r = damping * x[i] - g[i];
        let mut s = (damping * x[i]).abs() + g[i].abs();
        for j in 0..g.len() {
            r += f[i][j] * x[j];
            s += (f[i][j] * x[j]).abs();
        }
        assert!(r.is_finite(), "non-finite residual");
        worst = worst.max(r.abs());
        size = size.max(s);
    }
    worst / size
}

#[test]
fn nearly_collinear_2x2() {
    let ng = NaturalGradient::new(0.1);
    let x = ng.natural_gradient(&[vec![1.0, 0.999], vec![0.999, 1.0]], &[1.0, -1.0]);
    let exact = 1.0 / (1.0 + 1e-4 - 0.999);
    assert!((x[0] - exact).abs() < 1e-8, "{x:?}, want {exact}");
    assert!((x[1] + exact).abs() < 1e-8, "{x:?}");
}

#[test]
fn residual_on_random_correlated_spd_sizes_1_to_8() {
    let mut rng = Rng::new(2);
    let mut worst: f64 = 0.0;
    for n in 1..=8 {
        for noise in [1e-1, 1e-3, 1e-6, 0.0] {
            for damping in [1e-1, 1e-4, 1e-8] {
                for _ in 0..50 {
                    let f = correlated(&mut rng, n, noise);
                    let g: Vec<f64> = (0..n).map(|_| rng.signed()).collect();
                    let mut ng = NaturalGradient::new(0.1);
                    ng.damping = damping;
                    let x = ng.natural_gradient(&f, &g);
                    worst = worst.max(backward_error(&f, damping, &x, &g));
                }
            }
        }
    }
    println!("worst relative residual: {worst:e}");
    assert!(worst < 1e-12, "worst relative residual {worst:e}");
}
