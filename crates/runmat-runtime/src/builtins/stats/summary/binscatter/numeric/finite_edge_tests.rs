use super::*;

#[test]
fn automatic_width_reuses_scaled_finite_dispersion() {
    for scale in [1e200, 1e-200] {
        let width = scott_width(&[scale, 2.0 * scale]);
        assert!(width.is_finite() && width > 0.0, "{width}");
    }
    assert_eq!(scott_width(&[1.0]), 0.0);
    assert_eq!(scott_width(&[2.0, 2.0]), 0.0);
}

#[test]
fn opposite_finite_extremes_have_finite_monotone_edges() {
    let edges = linspace(-f64::MAX, f64::MAX, 5);
    validate_edges(&edges, "XBinEdges", true).unwrap();
    assert_eq!(edges.first().copied(), Some(-f64::MAX));
    assert_eq!(edges[2], 0.0);
    assert_eq!(edges.last().copied(), Some(f64::MAX));
}

#[test]
fn constant_realmax_has_one_sided_finite_padding() {
    let limits = derive_axis_limits(&[f64::MAX, f64::MAX], None, "XLimits").unwrap();
    assert!(limits.0.is_finite() && limits.0 < limits.1);
    assert_eq!(limits.1, f64::MAX);
    let edges = linspace(limits.0, limits.1, 3);
    validate_edges(&edges, "XBinEdges", true).unwrap();
}

#[test]
fn extreme_observations_publish_finite_chart_edges() {
    let data = Tensor::new(vec![-f64::MAX, f64::MAX], vec![2, 1]).unwrap();
    let chart =
        build_binscatter_chart(&data, &data, [2, 2], None, None, false, 1.0, None, None).unwrap();
    validate_edges(&chart.x_bin_edges, "XBinEdges", true).unwrap();
    validate_edges(&chart.y_bin_edges, "YBinEdges", true).unwrap();
    assert_eq!(chart.x_bin_edges, vec![-f64::MAX, 0.0, f64::MAX]);
    assert_eq!(chart.values.materialize_f64(), vec![1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn unrepresentable_floating_bin_boundary_rejects_before_publication() {
    let adjacent = f64::from_bits(1.0f64.to_bits() + 1);
    let x = Tensor::new(vec![1.0, adjacent], vec![2, 1]).unwrap();
    let y = Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap();
    let error = build_binscatter_chart(&x, &y, [2, 2], None, None, false, 1.0, None, None)
        .err()
        .expect("a binary64 midpoint does not exist between adjacent numbers");
    assert!(error.message().contains("distinct finite bin boundaries"));
}
