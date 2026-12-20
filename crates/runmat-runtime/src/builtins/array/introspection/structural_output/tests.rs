use super::*;

#[test]
fn exact_double_accepts_only_exact_structural_integers() {
    assert_eq!(
        exact_double(9_007_199_254_740_992),
        Some(9_007_199_254_740_992.0)
    );
    assert_eq!(exact_double(9_007_199_254_740_993), None);
    assert_eq!(
        exact_double(9_007_199_254_740_994),
        Some(9_007_199_254_740_994.0)
    );
}

#[test]
fn empty_row_has_one_by_zero_shape() {
    let Value::Tensor(value) = row_vector(&[]).expect("empty row") else {
        panic!("expected tensor");
    };
    assert_eq!(value.shape(), [1, 0]);
}
