use super::*;

#[test]
fn shape_preflight_rejects_overflow_without_allocating_output() {
    let error = planned_output_shape(
        "quantile",
        &[usize::MAX, 2],
        &ReductionAxes::Dimensions(vec![1]),
        2,
    )
    .expect_err("output cardinality exceeds structural range");
    assert!(error.message().contains("structural range"), "{error}");

    let error = planned_output_shape(
        "quantile",
        &[1, 1],
        &ReductionAxes::Dimensions(vec![usize::MAX]),
        1,
    )
    .expect_err("dimension cannot increase rank beyond usize");
    assert!(error.message().contains("structural range"), "{error}");
}

#[test]
fn empty_vecdim_rejects_without_attempting_shape_extension() {
    let empty = Value::Tensor(Tensor::new(vec![], vec![0, 1]).unwrap());
    let error = parse_axes("quantile", &empty)
        .err()
        .expect("vecdim requires dimensions");
    assert!(
        error.message().contains("vecdim cannot be empty"),
        "{error}"
    );
}
