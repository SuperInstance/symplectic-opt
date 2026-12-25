# symplectic-opt

Symplectic optimization and Hamiltonian dynamics for conservation-law-aware training.

## Install

```sh
cargo add symplectic-opt
```

or in Cargo.toml:

```toml
[dependencies]
symplectic-opt = "0.1.2"
```

Latest release: **0.1.2** — [docs.rs](https://docs.rs/symplectic-opt) · [source](https://github.com/SuperInstance/symplectic-opt) · [CHANGELOG](CHANGELOG.md)

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.1.2 | 2026-12-25 | Released 2026-12-25. |
| 0.1.1 | 2026-12-25 | **`SymplecticMatrix::inverse()` in 0.1.0 had the wrong sign.** It returned minus the inverse, so `m.mul(&m.inverse())` was minus the identit |
| 0.1.0 (yanked) | 2026-05-28 | First release. |


**If you used 0.1.0:** `SymplecticMatrix::inverse()` had the wrong sign. It returned minus the inverse. 0.1.1 fixes it. If you negated the result yourself to make up for it, remove that. See [CHANGELOG.md](CHANGELOG.md).

## Usage

```rust
use symplectic_opt::{SymplecticMatrix, SeparableHamiltonian};

// Symplectic matrices preserve the canonical form J
let m = SymplecticMatrix::identity(2);
assert!(m.is_symplectic());

// Separable Hamiltonian: H(q,p) = T(p) + V(q)
let h = SeparableHamiltonian::harmonic_oscillator(1);

// Störmer-Verlet keeps the energy error small and bounded
let (q, p) = h.stormer_verlet(&[1.0], &[0.0], 0.01, 1000);
```

## Features

- **Symplectic matrices**: 2n×2n with M^T J M = J verification
- **Hamiltonian systems**: Separable H(q,p) = T(p) + V(q), with a diagonal quadratic V
- **Symplectic Euler** (1st order) and **Störmer-Verlet** (2nd order) integrators
- **Conservation law tracking**: Energy and momentum monitoring
- **Natural gradient descent**: Fisher information matrix optimization on Riemannian manifolds. Solved by Cholesky; `try_natural_gradient` reports a matrix it cannot solve

## Tests

`cargo test` runs them, including the code above.

## License

MIT

Part of the [SuperInstance OpenConstruct](https://github.com/SuperInstance/OpenConstruct) ecosystem.
