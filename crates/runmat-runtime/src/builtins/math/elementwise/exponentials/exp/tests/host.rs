use super::*;
use runmat_builtins::{EXP_DESCRIPTOR, EXP_ERROR_INVALID_INPUT};
use runmat_value::{
    CharArray, ComplexStorage, ComplexTensor, IntValue, IntegerStorage, LogicalArray, NumericDType,
    NumericStorage, SparseTensor, SymbolicExpr, Tensor,
};

#[test]
fn descriptor_and_invalid_input_are_catalog_owned() {
    assert_eq!(EXP_DESCRIPTOR.signatures[0].label, "Y = exp(X)");
    let error = call(Value::from("bad")).expect_err("string must be rejected");
    assert_eq!(error.identifier(), EXP_ERROR_INVALID_INPUT.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn exp_preserves_rank_zero_scalar_and_rank_one_real_geometry() {
    let scalar = call(Value::Tensor(
        Tensor::new(vec![1.0], Vec::new()).expect("rank-zero input"),
    ))
    .expect("rank-zero exp");
    assert!(matches!(scalar, Value::Num(value) if (value - std::f64::consts::E).abs() < 1.0e-12));

    let vector = call(Value::Tensor(
        Tensor::new(vec![0.0, 1.0], vec![2]).expect("rank-one input"),
    ))
    .expect("rank-one exp");
    let Value::Tensor(vector) = vector else {
        panic!("rank-one tensor expected")
    };
    assert_eq!(vector.shape(), &[2]);
    let values = vector.materialize_f64();
    assert_eq!(values[0], 1.0);
    assert!((values[1] - std::f64::consts::E).abs() < 1.0e-12);
}

#[test]
fn scalar_dense_and_single_inputs_preserve_expected_shape_and_class() {
    let Value::Num(value) = call(Value::Num(1.0)).expect("exp") else {
        panic!("expected scalar");
    };
    assert!((value - std::f64::consts::E).abs() < 1e-12);

    let tensor = Tensor::from_f32(vec![0.0, 1.0], vec![2, 1]).expect("single tensor");
    let Value::Tensor(output) = call(Value::Tensor(tensor)).expect("single exp") else {
        panic!("expected tensor");
    };
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(
        output.into_numeric_storage().expect("storage"),
        NumericStorage::F32(vec![1.0, 1.0_f32.exp()])
    );
}

#[test]
fn complex_inputs_preserve_precision_and_signed_zero() {
    let Value::Complex(real, imag) = call(Value::Complex(f64::INFINITY, -0.0)).expect("exp") else {
        panic!("expected complex scalar");
    };
    assert_eq!(real, f64::INFINITY);
    assert!(imag.is_sign_negative());

    let input =
        ComplexTensor::from_f32(vec![(0.0, 0.0), (1.0, 0.5)], vec![1, 2]).expect("complex single");
    let Value::ComplexTensor(output) = call(Value::ComplexTensor(input)).expect("complex exp")
    else {
        panic!("expected complex tensor");
    };
    assert!(matches!(
        output.into_complex_storage(),
        ComplexStorage::F32(_)
    ));
}

#[test]
fn integer_extensions_are_exact_and_compatibility_gated() {
    for storage in [
        IntegerStorage::I8(vec![-1, 1]),
        IntegerStorage::I16(vec![-1, 1]),
        IntegerStorage::I32(vec![-1, 1]),
        IntegerStorage::I64(vec![-9_007_199_254_740_992, 9_007_199_254_740_992]),
        IntegerStorage::U8(vec![0, 1]),
        IntegerStorage::U16(vec![0, 1]),
        IntegerStorage::U32(vec![0, 1]),
        IntegerStorage::U64(vec![0, 9_007_199_254_740_992]),
    ] {
        let input = Tensor::new_integer(storage, vec![1, 2]).expect("integer tensor");
        let Value::Tensor(output) = call(Value::Tensor(input)).expect("integer exp") else {
            panic!("expected double tensor");
        };
        assert_eq!(output.numeric_dtype(), NumericDType::F64);
    }
    let input = Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
        .expect("wide integer");
    assert_eq!(
        call(Value::Tensor(input))
            .expect_err("inexact integer must fail")
            .identifier(),
        EXP_ERROR_INVALID_INPUT.identifier
    );
    assert_eq!(
        call_matlab(Value::Int(IntValue::I8(1)))
            .expect_err("compatibility gate")
            .identifier(),
        Some("RunMat:compatibility:ExpIntegerInputExtension")
    );
}

#[test]
fn sparse_input_expands_implicit_zeros_without_losing_single_class() {
    let input = SparseTensor::new_f32(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0])
        .expect("sparse single");
    let Value::SparseTensor(output) = call(Value::SparseTensor(input)).expect("sparse exp") else {
        panic!("expected sparse exp");
    };
    assert_eq!(
        output
            .to_dense()
            .unwrap()
            .into_numeric_storage()
            .expect("storage"),
        NumericStorage::F32(vec![1.0_f32.exp(), 1.0, 1.0, 2.0_f32.exp()])
    );
}

#[test]
fn table_and_character_inputs_map_elementwise() {
    let chars =
        CharArray::from_unicode_scalars_with_shape("abcdefgh".chars().collect(), vec![2, 2, 2])
            .expect("character input");
    let Value::Tensor(output) = call(Value::CharArray(chars)).expect("character exp") else {
        panic!("expected tensor");
    };
    assert_eq!(output.shape(), &[2, 2, 2]);
    assert_eq!(
        output.materialize_f64(),
        "acbdegfh"
            .chars()
            .map(|character| (character as u32 as f64).exp())
            .collect::<Vec<_>>()
    );

    let table = crate::builtins::table::table_from_columns(
        vec!["Double".into(), "Single".into()],
        vec![
            Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap()),
            Value::Tensor(Tensor::from_f32(vec![0.0, 1.0], vec![2, 1]).unwrap()),
        ],
    )
    .expect("table");
    let Value::Object(output) = call(table).expect("table exp") else {
        panic!("expected table");
    };
    let variables = crate::builtins::table::table_variables(&output).expect("variables");
    assert!(matches!(
        variables.fields.get("Single"),
        Some(Value::Tensor(tensor)) if tensor.numeric_dtype() == NumericDType::F32
    ));
}

#[test]
fn logical_character_and_symbolic_contracts_remain_distinct() {
    let logical = LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical input");
    let Value::Tensor(output) = call(Value::LogicalArray(logical)).expect("logical exp") else {
        panic!("expected tensor");
    };
    assert_eq!(output.materialize_f64(), &[std::f64::consts::E, 1.0]);

    let character_error = call_matlab(Value::CharArray(
        CharArray::from_unicode_scalars(vec!['A'], 1, 1).expect("character input"),
    ))
    .expect_err("character compatibility gate");
    assert_eq!(
        character_error.identifier(),
        Some("RunMat:compatibility:ExpCharacterInputExtension")
    );
    let logical_error = call_matlab(Value::Bool(true)).expect_err("logical compatibility gate");
    assert_eq!(
        logical_error.identifier(),
        Some("RunMat:compatibility:ExpLogicalInputExtension")
    );

    let symbolic = Value::Symbolic(SymbolicExpr::variable("x"));
    assert!(matches!(call(symbolic), Ok(Value::Symbolic(_))));
}
