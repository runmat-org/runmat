use super::*;

fn opts() -> LcpOptions {
    LcpOptions {
        max_iter: 1000,
        tie_break: TieBreak::First,
        tol_piv: 1e-9,
    }
}

#[test]
fn lemke_solves_a_small_lcp() {
    // M = [2 1; 1 2], q = [-5; -6]: z = [4/3; 7/3], w = 0.
    let r = lemke(&[2.0, 1.0, 1.0, 2.0], &[-5.0, -6.0], &opts());
    assert_eq!(r.status, LcpStatus::Solved);
    assert!((r.z[0] - 4.0 / 3.0).abs() < 1e-12 && (r.z[1] - 7.0 / 3.0).abs() < 1e-12);
    // w = M z + q vanishes at this solution.
    assert!((2.0 * r.z[0] + r.z[1] - 5.0).abs() < 1e-12);
    assert!((r.z[0] + 2.0 * r.z[1] - 6.0).abs() < 1e-12);
}

#[test]
fn lemke_reports_a_ray_for_an_infeasible_lcp() {
    // w = -z - 1 has no nonnegative solution.
    let r = lemke(&[-1.0], &[-1.0], &opts());
    assert_eq!(r.status, LcpStatus::Ray);
}

#[test]
fn qp_with_budget_and_bounds_matches_the_closed_form() {
    // min x1^2 + 2 x2^2 s.t. x1 + x2 = 1, 0 <= x <= 1: x = [2/3; 1/3].
    let h = [2.0, 0.0, 0.0, 4.0];
    for tie_break in [TieBreak::First, TieBreak::Last, TieBreak::Random] {
        let o = LcpOptions {
            tie_break,
            ..opts()
        };
        let (x, status, _) = solve_qp(
            &Qp {
                h: &h,
                c: &[0.0, 0.0],
                ineq: &[],
                eq: &[(vec![1.0, 1.0], 1.0)],
                lb: &[0.0, 0.0],
                ub: &[1.0, 1.0],
            },
            &o,
        );
        assert_eq!(status, LcpStatus::Solved);
        assert!((x[0] - 2.0 / 3.0).abs() < 1e-10, "{x:?}");
        assert!((x[1] - 1.0 / 3.0).abs() < 1e-10, "{x:?}");
    }
}

#[test]
fn qp_with_free_variables_and_an_active_inequality() {
    // min (x1-1)^2 + (x2-2)^2 s.t. x1 + x2 <= 1, x free: x = [0; 1].
    let (x, status, _) = solve_qp(
        &Qp {
            h: &[2.0, 0.0, 0.0, 2.0],
            c: &[-2.0, -4.0],
            ineq: &[(vec![1.0, 1.0], 1.0)],
            eq: &[],
            lb: &[f64::NEG_INFINITY; 2],
            ub: &[f64::INFINITY; 2],
        },
        &opts(),
    );
    assert_eq!(status, LcpStatus::Solved);
    assert!(x[0].abs() < 1e-10 && (x[1] - 1.0).abs() < 1e-10, "{x:?}");
}

#[test]
fn infeasible_qp_ends_in_a_ray() {
    let (_, status, _) = solve_qp(
        &Qp {
            h: &[1.0, 0.0, 0.0, 1.0],
            c: &[0.0, 0.0],
            ineq: &[],
            eq: &[(vec![1.0, 1.0], 3.0)],
            lb: &[0.0, 0.0],
            ub: &[1.0, 1.0],
        },
        &opts(),
    );
    assert_eq!(status, LcpStatus::Ray);
}

#[test]
fn iteration_limit_is_reported() {
    let o = LcpOptions {
        max_iter: 1,
        ..opts()
    };
    let r = lemke(&[2.0, 1.0, 1.0, 2.0], &[-5.0, -6.0], &o);
    assert_eq!(r.status, LcpStatus::IterationLimit);
}
