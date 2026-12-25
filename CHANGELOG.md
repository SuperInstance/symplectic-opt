# Changelog

## [0.1.2] - 2026-12-25

### Documentation

- README: install instructions, the latest version, and a version history.

## 0.1.1

### Fixed

- **`SymplecticMatrix::inverse()` in 0.1.0 had the wrong sign.** It returned
  minus the inverse, so `m.mul(&m.inverse())` was minus the identity. Every
  result computed with it is negated. If you negated it yourself to make up for
  this, remove that.
- `NaturalGradient::natural_gradient()` ran 20 Gauss-Seidel rounds and often
  stopped far from the answer. For Fisher `[[1, .999], [.999, 1]]`, gradient
  `(1, -1)` and damping 1e-4 it returned about `(39, -40)` instead of
  `(909, -909)`. It now uses a Cholesky solve. `step()` was affected too.
- `is_symplectic()` accepted matrices containing NaN.
- `is_symplectic()` refused some large symplectic matrices because of rounding.
  The 1e-6 limit now grows with the size of the entries, up to 1e-3.
- `EnergyTracker::max_drift()` ignored NaN energies.
- `MomentumConservation` was documented but not exported.
- Documentation: `dq` returns `+dV/dq`, not `-dV/dq`. `kl_divergence` is exact
  only for equal covariances. There is no angular momentum tracking and there
  are no neural networks.

### Changed

- `natural_gradient()` returns all NaN if the damped matrix is not positive
  definite to working precision, if the Fisher matrix is not symmetric, or if a
  value is not finite. 0.1.0 returned numbers that could be meaningless.
- Mismatched sizes now panic. 0.1.0 silently dropped entries in some of these
  cases. This covers `mul`, `mul_vec`, the `SeparableHamiltonian` methods and
  integrators, `fisher_matrix`, `natural_gradient`, `step` and `kl_divergence`.

### Added

- `NaturalGradient::try_natural_gradient()` and `SolveError`.

## 0.1.0

- First release.
