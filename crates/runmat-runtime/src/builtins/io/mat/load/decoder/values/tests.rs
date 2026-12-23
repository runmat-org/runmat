use super::*;

#[test]
fn mat_double_singleton_retains_explicit_higher_rank_axes() {
    let decode = |dims| {
        mat_array_to_value(MatArray {
            class: MatClass::Double,
            dims,
            data: MatData::Numeric {
                real: NumericStorage::F64(vec![7.0]),
                imag: None,
            },
        })
        .unwrap()
    };
    assert_eq!(decode(vec![1, 1]), Value::Num(7.0));
    let Value::Tensor(array) = decode(vec![1, 1, 1, 1]) else {
        panic!("higher-rank singleton must retain its axes")
    };
    assert_eq!(array.shape(), [1, 1, 1, 1]);
    assert_eq!(array.as_f64_slice(), Some([7.0].as_slice()));
}
