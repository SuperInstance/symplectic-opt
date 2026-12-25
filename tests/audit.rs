//! Checks on the rest of the public interface.

mod common;

use common::Rng;
use symplectic_opt::{
    EnergyTracker, HamiltonianSystem, NaturalGradient, SeparableHamiltonian, SymplecticMatrix,
};

fn random_system(rng: &mut Rng, n: usize) -> SeparableHamiltonian {
    let masses = (0..n).map(|_| 2.0f64.powf(rng.signed())).collect();
    let coeffs = (0..n).map(|_| 0.5 * 2.0f64.powf(rng.signed())).collect();
    SeparableHamiltonian::new(masses, coeffs)
}

fn random_vec(rng: &mut Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.signed()).collect()
}

type Integrator = fn(&SeparableHamiltonian, &[f64], &[f64], f64, usize) -> (Vec<f64>, Vec<f64>);

const EULER: Integrator = SeparableHamiltonian::symplectic_euler;
const VERLET: Integrator = SeparableHamiltonian::stormer_verlet;

// ---- Hamiltonian derivatives ----

#[test]
fn derivatives_match_finite_differences() {
    let mut rng = Rng::new(3);
    let h = 1e-5;
    for n in 1..=4 {
        let sys = random_system(&mut rng, n);
        let q = random_vec(&mut rng, n);
        let p = random_vec(&mut rng, n);
        for i in 0..n {
            let shift = |v: &[f64], d: f64| {
                let mut v = v.to_vec();
                v[i] += d;
                v
            };
            let dv = (sys.potential(&shift(&q, h)) - sys.potential(&shift(&q, -h))) / (2.0 * h);
            let dt = (sys.kinetic(&shift(&p, h)) - sys.kinetic(&shift(&p, -h))) / (2.0 * h);
            assert!((sys.dq(&q)[i] - dv).abs() < 1e-8, "dq is +dV/dq");
            assert!((sys.dp(&p)[i] - dt).abs() < 1e-8, "dp is +dT/dp");
        }
    }
}

// ---- Integrators ----

/// Error against the exact harmonic solution at t = 1.
fn error_at(step: Integrator, dt: f64) -> f64 {
    let (m, c): (f64, f64) = (1.7, 0.8);
    let sys = SeparableHamiltonian::new(vec![m], vec![c]);
    let w = (2.0 * c / m).sqrt();
    let (q0, p0): (f64, f64) = (0.6, -0.9);
    let q = q0 * w.cos() + p0 / (m * w) * w.sin();
    let p = p0 * w.cos() - q0 * m * w * w.sin();
    let (qn, pn) = step(&sys, &[q0], &[p0], dt, (1.0 / dt).round() as usize);
    (qn[0] - q).hypot(pn[0] - p)
}

#[test]
fn symplectic_euler_is_first_order() {
    let order = (error_at(EULER, 1e-2) / error_at(EULER, 5e-3)).log2();
    assert!((order - 1.0).abs() < 0.05, "order {order}");
}

#[test]
fn stormer_verlet_is_second_order() {
    let order = (error_at(VERLET, 1e-2) / error_at(VERLET, 5e-3)).log2();
    assert!((order - 2.0).abs() < 0.05, "order {order}");
}

#[test]
fn stormer_verlet_is_time_reversible() {
    let mut rng = Rng::new(4);
    for n in 1..=4 {
        let sys = random_system(&mut rng, n);
        let q0 = random_vec(&mut rng, n);
        let p0 = random_vec(&mut rng, n);
        let (q, p) = sys.stormer_verlet(&q0, &p0, 0.05, 1000);
        let back: Vec<f64> = p.iter().map(|v| -v).collect();
        let (q, p) = sys.stormer_verlet(&q, &back, 0.05, 1000);
        for i in 0..n {
            assert!((q[i] - q0[i]).abs() < 1e-10);
            assert!((p[i] + p0[i]).abs() < 1e-10);
        }
    }
}

#[test]
fn both_integrators_are_symplectic_maps() {
    // The system is linear, so the images of the basis vectors give the Jacobian.
    let mut rng = Rng::new(5);
    for step in [EULER, VERLET] {
        for n in 1..=4 {
            let sys = random_system(&mut rng, n);
            let mut data = vec![vec![0.0; 2 * n]; 2 * n];
            for col in 0..2 * n {
                let mut z = vec![0.0; 2 * n];
                z[col] = 1.0;
                let (q, p) = step(&sys, &z[..n], &z[n..], 0.1, 25);
                for (row, v) in q.iter().chain(&p).enumerate() {
                    data[row][col] = *v;
                }
            }
            assert!(SymplecticMatrix { data, n }.is_symplectic());
        }
    }
}

#[test]
#[should_panic]
fn energy_of_a_wrong_sized_state_is_refused() {
    SeparableHamiltonian::harmonic_oscillator(1).energy(&[1.0, 1.0], &[0.0, 0.0]);
}

// ---- is_symplectic ----

#[test]
fn nan_matrix_is_not_symplectic() {
    let data = vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]];
    assert!(SymplecticMatrix::new(data).is_err());
}

#[test]
fn large_symplectic_matrices_are_accepted() {
    // Rotation * squeeze diag(k, 1/k) * rotation has determinant 1.
    let mut rng = Rng::new(6);
    let rotation = |angle: f64| {
        let (s, c) = angle.sin_cos();
        SymplecticMatrix {
            data: vec![vec![c, -s], vec![s, c]],
            n: 1,
        }
    };
    let k = 3e5;
    let squeeze = SymplecticMatrix {
        data: vec![vec![k, 0.0], vec![0.0, 1.0 / k]],
        n: 1,
    };
    let mut refused = 0;
    for _ in 0..1000 {
        let m = rotation(3.0 * rng.signed())
            .mul(&squeeze)
            .mul(&rotation(3.0 * rng.signed()));
        refused += usize::from(!m.is_symplectic());
    }
    assert_eq!(refused, 0, "{refused} of 1000 refused");
}

#[test]
fn large_non_symplectic_matrices_are_rejected() {
    let cases = [
        vec![vec![1e9, 0.0], vec![0.0, 2e-9]],
        vec![vec![1e9, 1e9], vec![1e9, 1e9]],
        vec![vec![1e200, 0.0], vec![0.0, 1e200]],
        vec![vec![1.0, 1e12], vec![0.0, 1.001]],
    ];
    for data in cases {
        assert!(SymplecticMatrix::new(data.clone()).is_err(), "{data:?}");
    }
}

#[test]
#[should_panic]
fn multiplying_different_sizes_is_refused() {
    SymplecticMatrix::identity(1).mul(&SymplecticMatrix::identity(2));
}

#[test]
#[should_panic]
fn applying_to_a_wrong_sized_vector_is_refused() {
    SymplecticMatrix::identity(1).mul_vec(&[1.0, 2.0, 3.0]);
}

// ---- Energy tracker ----

#[test]
fn a_nan_energy_shows_up_in_the_drift() {
    let mut t = EnergyTracker::from_energy(1.0);
    t.record(f64::NAN);
    t.record(1.0);
    assert!(!t.is_conserved());
    assert!(t.avg_drift().is_nan());
    assert!(t.max_drift().is_nan(), "max_drift = {}", t.max_drift());
}

// ---- Natural gradient helpers ----

#[test]
#[should_panic]
fn step_does_not_silently_drop_parameters() {
    let ng = NaturalGradient::new(0.1);
    ng.step(&[1.0, 2.0, 3.0], &[vec![1.0]], &[1.0]);
}

#[test]
#[should_panic]
fn fisher_matrix_refuses_ragged_samples() {
    NaturalGradient::fisher_matrix(&[vec![1.0], vec![1.0, 2.0]]);
}

#[test]
#[should_panic]
fn kl_divergence_refuses_different_lengths() {
    NaturalGradient::kl_divergence(&[1.0, 5.0], &[0.0], &[vec![1.0]]);
}

#[test]
fn kl_divergence_matches_quadrature_for_equal_covariance() {
    let (mu1, mu2, var): (f64, f64, f64) = (0.7, -0.4, 1.8);
    let log_pdf = |x: f64, mu: f64| -(x - mu).powi(2) / (2.0 * var);
    let norm = (2.0 * std::f64::consts::PI * var).sqrt();
    let h = 1e-3;
    let integral: f64 = (-20_000..=20_000)
        .map(|i| {
            let x = i as f64 * h;
            log_pdf(x, mu1).exp() / norm * (log_pdf(x, mu1) - log_pdf(x, mu2)) * h
        })
        .sum();
    let kl = NaturalGradient::kl_divergence(&[mu1], &[mu2], &[vec![1.0 / var]]);
    assert!((kl - integral).abs() < 1e-9, "{kl} vs {integral}");
}
