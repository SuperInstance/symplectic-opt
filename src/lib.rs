#![allow(
    clippy::needless_range_loop,
    clippy::new_without_default,
    clippy::type_complexity,
    dead_code
)]
#![forbid(unsafe_code)]
//! # Symplectic Opt
//!
//! Symplectic optimization and Hamiltonian dynamics for conservation-law-aware training.
//!
//! # Key Concepts
//! - **Symplectic matrices**: 2n×2n matrices preserving the canonical symplectic form
//! - **Hamiltonian systems**: H(q,p) = T(p) + V(q), separable into kinetic and potential energy
//! - **Symplectic integrators**: Numerical methods that exactly preserve symplectic structure
//! - **Conservation laws**: Energy and momentum tracking

mod conservation;
mod hamiltonian;
mod natural_gradient;
mod symplectic;

pub use conservation::{ConservationLaw, EnergyTracker, MomentumConservation};
pub use hamiltonian::{HamiltonianSystem, SeparableHamiltonian};
pub use natural_gradient::{NaturalGradient, SolveError};
pub use symplectic::SymplecticMatrix;

/// Compiles and runs the code in the README as part of `cargo test`.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
