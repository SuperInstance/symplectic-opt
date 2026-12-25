mod common;

use common::Rng;
use symplectic_opt::SymplecticMatrix;

type Mat = Vec<Vec<f64>>;

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|k| (0..n).map(|j| a[i][j] * b[j][k]).sum())
                .collect()
        })
        .collect()
}

/// Shear [I, S; 0, I] or [I, 0; S, I] with S symmetric.
fn shear(rng: &mut Rng, n: usize, upper: bool) -> Mat {
    let mut m = SymplecticMatrix::identity(n).data;
    for i in 0..n {
        for j in i..n {
            let s = rng.signed();
            for (a, b) in [(i, j), (j, i)] {
                if upper {
                    m[a][n + b] = s;
                } else {
                    m[n + a][b] = s;
                }
            }
        }
    }
    m
}

/// Block diagonal [A, 0; 0, A^-T] with A = L U, both triangular with unit-ish diagonals.
fn block_diag(rng: &mut Rng, n: usize) -> Mat {
    // Elementary factors: A = prod(I + c e_i e_j^T), A^-T = prod(I - c e_j e_i^T).
    let mut m = SymplecticMatrix::identity(n).data;
    for i in 0..n {
        for j in 0..n {
            let mut e = SymplecticMatrix::identity(n).data;
            if i == j {
                let d = 1.5f64.powf(rng.signed());
                e[i][i] = d;
                e[n + i][n + i] = 1.0 / d;
            } else {
                let c = rng.signed();
                e[i][j] = c;
                e[n + j][n + i] = -c;
            }
            m = matmul(&m, &e);
        }
    }
    m
}

fn random_symplectic(rng: &mut Rng, n: usize) -> Mat {
    let a = shear(rng, n, true);
    let b = block_diag(rng, n);
    let c = shear(rng, n, false);
    let d = shear(rng, n, true);
    matmul(&matmul(&a, &b), &matmul(&c, &d))
}

fn assert_identity(m: &Mat, scale: f64, what: &str) {
    for (i, row) in m.iter().enumerate() {
        for (k, v) in row.iter().enumerate() {
            let want = if i == k { 1.0 } else { 0.0 };
            assert!(
                (v - want).abs() <= 1e-13 * scale,
                "{what}: entry ({i},{k}) = {v}, want {want}"
            );
        }
    }
}

fn max_abs(m: &Mat) -> f64 {
    m.iter().flatten().fold(1.0, |a, v| a.max(v.abs()))
}

#[test]
fn shear_times_inverse_is_identity() {
    let m = SymplecticMatrix::new(vec![vec![1.0, 0.5], vec![0.0, 1.0]]).unwrap();
    assert_identity(&m.mul(&m.inverse()).data, 1.0, "M M^-1");
}

#[test]
fn random_symplectic_times_inverse_is_identity_both_orders() {
    let mut rng = Rng::new(1);
    for n in 1..=4 {
        for _ in 0..500 {
            let data = random_symplectic(&mut rng, n);
            let m = SymplecticMatrix { data, n };
            let inv = m.inverse();
            let scale = max_abs(&m.data) * max_abs(&inv.data) * (2 * n) as f64;
            assert_identity(&m.mul(&inv).data, scale, "M M^-1");
            assert_identity(&inv.mul(&m).data, scale, "M^-1 M");
        }
    }
}
