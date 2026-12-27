// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use symplectic_opt::{SeparableHamiltonian, SymplecticMatrix};
    assert!(SymplecticMatrix::identity(2).is_symplectic());
    let h = SeparableHamiltonian::harmonic_oscillator(1);
    let (q, p) = h.stormer_verlet(&[1.0], &[0.0], 0.01, 1000);
    assert!(q[0].abs() <= 1.01 && p[0].abs() <= 1.01);
}
