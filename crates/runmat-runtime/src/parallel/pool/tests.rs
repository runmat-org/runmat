use super::*;

#[test]
fn worker_ranges_validate_shape_order_and_exact_values() {
    let range =
        |values: Vec<f64>, shape: Vec<usize>| Value::Tensor(Tensor::new(values, shape).unwrap());
    assert_eq!(
        worker_size(&range(vec![1., 4.], vec![1, 2])),
        Some((Some(1), 4))
    );
    assert_eq!(
        worker_size(&range(vec![2., 4.], vec![2, 1])),
        Some((Some(2), 4))
    );
    for value in [
        range(vec![4., 1.], vec![1, 2]),
        range(vec![0., 1.], vec![1, 2]),
        range(vec![1., 2.5], vec![1, 2]),
        range(vec![1., f64::INFINITY], vec![1, 2]),
        range(vec![1., 2.], vec![1, 1, 2]),
        range(vec![1., 2., 3., 4.], vec![2, 2]),
    ] {
        assert_eq!(worker_size(&value), None);
    }
    assert_eq!(numeric_worker_count(NumericScalar::U64(u64::MAX)), None);
    assert_eq!(numeric_worker_count(NumericScalar::I64(-1)), None);
    assert_eq!(numeric_worker_count(NumericScalar::F32(2.)), Some(2));
}
