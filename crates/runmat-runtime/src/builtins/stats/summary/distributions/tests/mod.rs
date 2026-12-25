use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

mod provider_preflight;

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual} expected={expected}"
    );
}

fn icdf_scalar(name: &str, p: f64, rest: Vec<Value>) -> f64 {
    match block_on(icdf::icdf_builtin(Value::from(name), Value::Num(p), rest)).unwrap() {
        Value::Num(value) => value,
        other => panic!("expected scalar icdf result, got {other:?}"),
    }
}

fn mirrorless_int_tensor(storage: IntegerStorage, shape: Vec<usize>) -> Value {
    let tensor = Tensor::new_integer(storage, shape).unwrap();
    Value::Tensor(tensor)
}

fn all_integer_binocdf_storages(value: i8) -> Vec<IntegerStorage> {
    vec![
        IntegerStorage::I8(vec![value]),
        IntegerStorage::I16(vec![i16::from(value)]),
        IntegerStorage::I32(vec![i32::from(value)]),
        IntegerStorage::I64(vec![i64::from(value)]),
        IntegerStorage::U8(vec![value as u8]),
        IntegerStorage::U16(vec![value as u16]),
        IntegerStorage::U32(vec![value as u32]),
        IntegerStorage::U64(vec![value as u64]),
    ]
}

mod normal;
#[path = "icdf.rs"]
mod inverse_distribution;
mod student_t;
mod binomial;
mod chi_square;
mod weibull;
mod shared;

#[test]
fn probability_boundaries_and_shapes() {
    use super::probabilities::{
        betainc_builtin, betaincinv_builtin, chi2inv_builtin, fcdf_builtin,
    };
    use test_support::builtin_arguments as args;
    let upper = block_on(fcdf_builtin(
        Value::Num(1e20),
        args(vec![Value::Num(2.), Value::Num(2.), Value::from("upper")]),
    ))
    .unwrap();
    let Value::Num(p) = upper else {
        panic!("expected scalar probability")
    };
    assert_close(p, 1e-20, 1e-33);
    let array = Value::Tensor(Tensor::from_f32(vec![0., 0.5, 1.], vec![3, 1]).unwrap());
    let Value::Tensor(y) =
        block_on(chi2inv_builtin(array.clone(), args(vec![Value::Num(2.)]))).unwrap()
    else {
        panic!("expected quantiles")
    };
    assert_eq!(y.shape(), &[3, 1]);
    assert_eq!(y.numeric_dtype(), NumericDType::F32);
    let data = y.materialize_f64();
    assert_eq!(data[0], 0.);
    assert_close(data[1], 2. * 2f64.ln(), 1e-6);
    assert_eq!(data[2], f64::INFINITY);
    let Value::Num(p) = block_on(betainc_builtin(
        Value::Num(0.5),
        args(vec![Value::Num(2.), Value::Num(2.), Value::from("lower")]),
    ))
    .unwrap() else {
        panic!("expected scalar")
    };
    assert_close(p, 0.5, 1e-12);
    assert!(block_on(betainc_builtin(
        Value::Num(1.1),
        args(vec![Value::Num(2.), Value::Num(2.)])
    ))
    .is_err());
    for (tail, expected) in [("lower", 0.25), ("upper", 0.75)] {
        let Value::Num(x) = block_on(betaincinv_builtin(
            Value::Num(0.15625),
            args(vec![Value::Num(2.), Value::Num(2.), Value::from(tail)]),
        ))
        .unwrap() else {
            panic!("expected scalar quantile")
        };
        assert_close(x, expected, 1e-13);
    }
    let Value::Num(x) = block_on(betaincinv_builtin(
        Value::Num(1e-40),
        args(vec![Value::Num(1.), Value::Num(20.), Value::from("upper")]),
    ))
    .unwrap() else {
        panic!("expected upper-tail quantile")
    };
    assert_close(x, 0.99, 1e-15);
    let row = Value::Tensor(Tensor::new(vec![1., 2., 3.], vec![1, 3]).unwrap());
    assert!(block_on(fcdf_builtin(Value::Num(1.), args(vec![array, row]))).is_err());
}
