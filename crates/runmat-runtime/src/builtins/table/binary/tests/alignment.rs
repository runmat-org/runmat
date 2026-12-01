use super::*;

#[test]
fn aligns_variable_and_named_row_order_to_the_left_operand() {
    let mut left = table(&["A", "B"], &[&[1.0, 2.0], &[3.0, 4.0]]);
    let mut right = table(&["B", "A"], &[&[40.0, 30.0], &[20.0, 10.0]]);
    set_row_names(&mut left, &["first", "second"]);
    set_row_names(&mut right, &["second", "first"]);

    let BinaryInputPlan::Structured(plan) = super::super::plan_binary(left, right).unwrap() else {
        panic!("expected tabular plan")
    };
    assert_eq!(plan.variables[0].0, "A");
    assert_eq!(plan.variables[1].0, "B");
    let Value::Tensor(right_a) = &plan.right_values.values()[0] else {
        panic!("expected numeric A")
    };
    let Value::Tensor(right_b) = &plan.right_values.values()[1] else {
        panic!("expected numeric B")
    };
    assert_eq!(right_a.materialize_f64(), vec![10.0, 20.0]);
    assert_eq!(right_b.materialize_f64(), vec![30.0, 40.0]);
}

#[test]
fn rejects_mismatched_variable_and_row_identities() {
    let error = match super::super::plan_binary(table(&["A"], &[&[1.0]]), table(&["B"], &[&[1.0]]))
    {
        Err(error) => error,
        Ok(_) => panic!("mismatched variables must reject"),
    };
    assert!(error.contains("same variable names"));

    let mut left = table(&["A"], &[&[1.0, 2.0]]);
    let mut right = table(&["A"], &[&[3.0, 4.0]]);
    set_row_names(&mut left, &["first", "second"]);
    set_row_names(&mut right, &["first", "other"]);
    let error = match super::super::plan_binary(left, right) {
        Err(error) => error,
        Ok(_) => panic!("mismatched rows must reject"),
    };
    assert!(error.contains("same row names"));
}

#[test]
fn aligns_timetable_rows_without_rounding_wide_integer_times() {
    let first = (1_u64 << 53) + 1;
    let second = u64::MAX;
    let left = timetable(&[1.0, 2.0], vec![first, second]);
    let right = timetable(&[20.0, 10.0], vec![second, first]);

    let BinaryInputPlan::Structured(plan) = super::super::plan_binary(left, right).unwrap() else {
        panic!("expected timetable plan")
    };
    let Value::Tensor(right_a) = &plan.right_values.values()[0] else {
        panic!("expected numeric A")
    };
    assert_eq!(right_a.materialize_f64(), vec![10.0, 20.0]);
}
