use super::*;

#[test]
fn integer_method_grid_is_bounded_and_preserves_distinct_unit_edges() {
    assert_eq!(
        unit_integer_edges(0.0, 3.0, false),
        Ok(vec![0.0, 1.0, 2.0, 3.0])
    );
    assert_eq!(
        unit_integer_edges(0.5, 2.5, true),
        Ok(vec![0.5, 1.0, 2.0, 2.5])
    );
    assert_eq!(
        unit_integer_edges(-3.0, -1.0, false),
        Ok(vec![-3.0, -2.0, -1.0])
    );
    assert_eq!(
        unit_integer_edges(-0.5, 0.5, false),
        Ok(vec![-0.5, 0.0, 0.5])
    );
    assert_eq!(unit_integer_edges(1.0, 2.0, true), Ok(vec![1.0, 2.0]));
    assert_eq!(
        unit_integer_edges(9_007_199_254_740_992.0, 9_007_199_254_740_994.0, false),
        Err(UnitEdgeError::UnrepresentableBoundary)
    );
    assert_eq!(
        unit_integer_edges(-9_007_199_254_740_992.0, 9_007_199_254_740_992.0, false),
        Err(UnitEdgeError::TooManyEdges)
    );
}

#[test]
fn generated_double_edges_compact_only_equal_rounding() {
    assert_eq!(
        distinct_generated_double_edges(vec![1.0, 1.0, 2.0]),
        Ok(vec![1.0, 2.0])
    );
    assert_eq!(
        distinct_generated_double_edges(vec![1.0, 0.0, 2.0]),
        Err(GeneratedEdgeError::Unrepresentable)
    );
    assert_eq!(
        distinct_generated_double_edges(vec![1.0, f64::NAN]),
        Err(GeneratedEdgeError::Nonfinite)
    );
}

#[test]
fn adjacent_wide_edges_and_mixed_integer_classes_remain_distinct() {
    let base = 9_007_199_254_740_992_u64;
    let edges = [
        IntValue::U64(base),
        IntValue::U64(base + 1),
        IntValue::U64(base + 2),
    ];
    assert!(validate_exact_edges(&edges));
    assert_eq!(exact_edge_bin(&IntValue::U64(base), &edges), Some(0));
    assert_eq!(exact_edge_bin(&IntValue::U64(base + 1), &edges), Some(1));
    assert_eq!(exact_edge_bin(&IntValue::U64(base + 2), &edges), Some(1));
    assert_eq!(exact_edge_bin(&IntValue::I64(-1), &edges), None);
    assert_eq!(
        exact_edge_bin(
            &IntValue::I64(0),
            &[IntValue::U8(0), IntValue::U64(u64::MAX)]
        ),
        Some(0)
    );
    assert!(!validate_exact_edges(&[
        IntValue::U64(base),
        IntValue::U64(base)
    ]));
}

#[test]
fn float_edges_do_not_round_integer_observations() {
    let base = 9_007_199_254_740_992_u64;
    let edges = [base as f64, (base + 2) as f64, (base + 4) as f64];
    assert_eq!(floating_edge_bin(&IntValue::U64(base + 1), &edges), Some(0));
    assert_eq!(floating_edge_bin(&IntValue::U64(base + 2), &edges), Some(1));
    assert_eq!(floating_edge_bin(&IntValue::U64(u64::MAX), &edges), None);
    assert_eq!(
        floating_edge_bin(&IntValue::I64(i64::MIN), &[f64::NEG_INFINITY, -1.0]),
        Some(0)
    );
    assert_eq!(floating_edge_bin(&IntValue::U8(0), &[-0.0, 1.0]), Some(0));
    assert_eq!(floating_edge_bin(&IntValue::U8(0), &[f64::NAN, 1.0]), None);
    let exact = [IntValue::U64(base + 1), IntValue::U64(base + 2)];
    assert_eq!(floating_observation_exact_bin(base as f64, &exact), None);
    assert_eq!(
        floating_observation_exact_bin((base + 2) as f64, &exact),
        Some(0)
    );
}

#[test]
fn generated_display_bounds_cover_rounded_extremes() {
    let mut edges = [9_007_199_254_740_992.0, 9_007_199_254_740_996.0];
    cover_exact_integer_range(&mut edges, &[IntValue::U64(9_007_199_254_740_993)]);
    assert_eq!(edges, [9_007_199_254_740_992.0, 9_007_199_254_740_996.0]);

    let mut upper = [18_446_744_073_709_547_520.0, 18_446_744_073_709_549_568.0];
    cover_exact_integer_range(&mut upper, &[IntValue::U64(u64::MAX)]);
    assert_eq!(floating_edge_bin(&IntValue::U64(u64::MAX), &upper), Some(0));
}
