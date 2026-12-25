//! Natural gradient descent using Fisher information matrix.

/// Why [`NaturalGradient::try_natural_gradient`] could not solve the system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveError {
    /// The Fisher matrix is not n×n for a gradient of length n.
    ShapeMismatch,
    /// An input or the solution is NaN or infinite.
    NonFinite,
    /// The Fisher matrix is not symmetric.
    NotSymmetric,
    /// The damped matrix F + λI is not positive definite to working precision.
    NotPositiveDefinite,
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ShapeMismatch => "Fisher matrix and gradient sizes do not match",
            Self::NonFinite => "NaN or infinite value",
            Self::NotSymmetric => "Fisher matrix is not symmetric",
            Self::NotPositiveDefinite => "damped Fisher matrix is not positive definite",
        })
    }
}

impl std::error::Error for SolveError {}

/// Natural gradient descent on Riemannian manifolds.
///
/// Uses the Fisher information matrix as the Riemannian metric,
/// providing the "steepest" descent direction in probability space.
pub struct NaturalGradient {
    /// Learning rate.
    pub lr: f64,
    /// Damping factor for Fisher matrix inversion (for numerical stability).
    pub damping: f64,
}

impl NaturalGradient {
    pub fn new(lr: f64) -> Self {
        Self { lr, damping: 1e-4 }
    }

    /// Compute the Fisher information matrix from gradients.
    /// F = E[∇log p(x|θ) ∇log p(x|θ)^T]
    /// Simplified: use outer product of gradient vectors.
    ///
    /// Panics if the gradients differ in length.
    pub fn fisher_matrix(gradients: &[Vec<f64>]) -> Vec<Vec<f64>> {
        if gradients.is_empty() {
            return vec![];
        }
        let n = gradients[0].len();
        let mut fisher = vec![vec![0.0; n]; n];
        for g in gradients {
            assert_eq!(g.len(), n, "gradients differ in length");
            for i in 0..n {
                for j in 0..n {
                    fisher[i][j] += g[i] * g[j];
                }
            }
        }
        let m = gradients.len() as f64;
        for row in &mut fisher {
            for v in row.iter_mut() {
                *v /= m;
            }
        }
        fisher
    }

    /// Compute natural gradient: F^{-1} ∇L.
    /// Solves (F + λI) x = g by Cholesky factorization, λ being `damping`.
    ///
    /// If F + λI is not positive definite to working precision, or F is not
    /// symmetric, or a value is NaN or infinite, **every entry of the result
    /// is NaN**. Use [`Self::try_natural_gradient`] to get the reason instead.
    ///
    /// Panics if `fisher` is not n×n for a gradient of length n > 0.
    pub fn natural_gradient(&self, fisher: &[Vec<f64>], gradient: &[f64]) -> Vec<f64> {
        if gradient.is_empty() {
            return vec![];
        }
        match self.try_natural_gradient(fisher, gradient) {
            Ok(x) => x,
            Err(e @ SolveError::ShapeMismatch) => panic!("{e}"),
            Err(_) => vec![f64::NAN; gradient.len()],
        }
    }

    /// Like [`Self::natural_gradient`], but says why there is no solution.
    pub fn try_natural_gradient(
        &self,
        fisher: &[Vec<f64>],
        gradient: &[f64],
    ) -> Result<Vec<f64>, SolveError> {
        let n = gradient.len();
        if fisher.len() != n || fisher.iter().any(|row| row.len() != n) {
            return Err(SolveError::ShapeMismatch);
        }
        let finite = |v: &f64| v.is_finite();
        if !self.damping.is_finite()
            || !gradient.iter().all(finite)
            || !fisher.iter().flatten().all(finite)
        {
            return Err(SolveError::NonFinite);
        }

        // Lower triangular L with L L^T = F + λI.
        let mut l = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let (a, b) = (fisher[i][j], fisher[j][i]);
                let diagonal = fisher[i][i].abs().sqrt() * fisher[j][j].abs().sqrt();
                if (a - b).abs() > 1e-8 * a.abs().max(b.abs()).max(diagonal) {
                    return Err(SolveError::NotSymmetric);
                }
                let mut sum = 0.5 * a + 0.5 * b;
                if i == j {
                    sum += self.damping;
                }
                let entry = sum;
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i != j {
                    l[i][j] = sum / l[j][j];
                } else if sum > n as f64 * f64::EPSILON * entry && sum > 0.0 {
                    l[i][i] = sum.sqrt();
                } else {
                    // A pivot this small is rounding noise, or negative.
                    return Err(SolveError::NotPositiveDefinite);
                }
            }
        }

        // Forward substitution L y = g, then back substitution L^T x = y.
        let mut x = gradient.to_vec();
        for i in 0..n {
            for k in 0..i {
                x[i] -= l[i][k] * x[k];
            }
            x[i] /= l[i][i];
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                x[i] -= l[k][i] * x[k];
            }
            x[i] /= l[i][i];
        }

        if x.iter().all(finite) {
            Ok(x)
        } else {
            Err(SolveError::NonFinite)
        }
    }

    /// Perform one natural gradient step.
    /// Returns updated parameters.
    ///
    /// The new parameters are all NaN when [`Self::natural_gradient`] is.
    /// Panics if the sizes of `params`, `fisher` and `gradient` do not match.
    pub fn step(&self, params: &[f64], fisher: &[Vec<f64>], gradient: &[f64]) -> Vec<f64> {
        assert_eq!(
            params.len(),
            gradient.len(),
            "one gradient entry per parameter"
        );
        let ng = self.natural_gradient(fisher, gradient);
        params
            .iter()
            .zip(ng.iter())
            .map(|(p, g)| p - self.lr * g)
            .collect()
    }

    /// KL divergence between two Gaussians with the same covariance Σ.
    /// KL(N(μ₁,Σ) || N(μ₂,Σ)) = 0.5 * (μ₁-μ₂)^T Σ^{-1} (μ₁-μ₂)
    ///
    /// If the covariances differ, this is only the mean term. It leaves out
    /// the trace and log-determinant terms.
    ///
    /// Panics if the sizes of the means and `sigma_inv` do not match.
    pub fn kl_divergence(mu1: &[f64], mu2: &[f64], sigma_inv: &[Vec<f64>]) -> f64 {
        let n = mu1.len();
        assert_eq!(mu2.len(), n, "means differ in length");
        assert!(
            sigma_inv.len() == n && sigma_inv.iter().all(|row| row.len() == n),
            "sigma_inv must be n×n"
        );
        let diff: Vec<f64> = mu1.iter().zip(mu2).map(|(a, b)| a - b).collect();
        let mut kl = 0.0;
        for i in 0..diff.len() {
            for j in 0..diff.len() {
                kl += diff[i] * sigma_inv[i][j] * diff[j];
            }
        }
        0.5 * kl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fisher_matrix() {
        let gradients = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let fisher = NaturalGradient::fisher_matrix(&gradients);
        assert_eq!(fisher.len(), 2);
        // F = average of outer products
        // [[1,0],[0,0]] + [[0,0],[0,1]] + [[1,1],[1,1]] all / 3
        assert!((fisher[0][0] - 2.0 / 3.0).abs() < 1e-10);
        assert!((fisher[0][1] - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_natural_gradient() {
        let ng = NaturalGradient::new(0.01);
        let fisher = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let gradient = vec![1.0, 2.0];
        let result = ng.natural_gradient(&fisher, &gradient);
        // With identity Fisher, natural gradient = gradient
        assert!((result[0] - 1.0).abs() < 0.1);
        assert!((result[1] - 2.0).abs() < 0.1);
    }

    #[test]
    fn test_step() {
        let ng = NaturalGradient::new(0.1);
        let fisher = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let gradient = vec![1.0, 1.0];
        let params = vec![5.0, 5.0];
        let new_params = ng.step(&params, &fisher, &gradient);
        assert!(new_params[0] < params[0]); // Should decrease
    }

    #[test]
    fn test_kl_divergence() {
        let mu1 = vec![1.0, 0.0];
        let mu2 = vec![0.0, 0.0];
        let sigma_inv = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let kl = NaturalGradient::kl_divergence(&mu1, &mu2, &sigma_inv);
        assert!((kl - 0.5).abs() < 1e-10); // 0.5 * 1^2 = 0.5
    }
}
