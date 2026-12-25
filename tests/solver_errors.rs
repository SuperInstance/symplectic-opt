use symplectic_opt::{MomentumConservation, NaturalGradient, SolveError};

fn with_damping(damping: f64) -> NaturalGradient {
    let mut ng = NaturalGradient::new(0.1);
    ng.damping = damping;
    ng
}

fn refuses(fisher: &[Vec<f64>], gradient: &[f64], damping: f64, why: SolveError) {
    let ng = with_damping(damping);
    assert_eq!(ng.try_natural_gradient(fisher, gradient), Err(why));
}

#[test]
fn reasons_for_no_solution() {
    use SolveError::*;
    let indefinite = [vec![1.0, 2.0], vec![2.0, 1.0]];
    let singular = [vec![1.0, 1.0], vec![1.0, 1.0]];
    let skew = [vec![1.0, 0.5], vec![0.0, 1.0]];
    refuses(&indefinite, &[1.0, 0.0], 1e-4, NotPositiveDefinite);
    refuses(&singular, &[1.0, 0.0], 0.0, NotPositiveDefinite);
    refuses(&[vec![0.0]], &[1.0], 0.0, NotPositiveDefinite);
    refuses(&skew, &[1.0, 0.0], 1e-4, NotSymmetric);
    refuses(&[vec![f64::NAN]], &[1.0], 1e-4, NonFinite);
    refuses(&[vec![1.0]], &[f64::INFINITY], 1e-4, NonFinite);
    refuses(&[vec![1e-300]], &[1e300], 0.0, NonFinite);
    refuses(&[vec![1.0]], &[1.0, 2.0], 1e-4, ShapeMismatch);
}

#[test]
fn no_solution_gives_nan_of_the_right_length() {
    let ng = with_damping(0.0);
    let x = ng.natural_gradient(&[vec![1.0, 2.0], vec![2.0, 1.0]], &[1.0, 0.0]);
    assert_eq!(x.len(), 2);
    assert!(x.iter().all(|v| v.is_nan()));
}

#[test]
#[should_panic]
fn a_wrong_sized_fisher_matrix_panics() {
    with_damping(1e-4).natural_gradient(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1.0]);
}

#[test]
fn an_empty_gradient_gives_an_empty_result() {
    assert!(with_damping(1e-4).natural_gradient(&[], &[]).is_empty());
}

#[test]
fn momentum_tracker_is_public() {
    assert!(MomentumConservation::new(&[1.0]).is_conserved(&[1.0], 1e-12));
}
