use super::*;
use runmat_value::{IntValue, IntegerStorage, Tensor};

#[test]
fn str2func_rejects_character_pages_and_excess_outputs() {
    let pages =
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2])
            .unwrap();
    let error = dispatch_str2func(Value::CharArray(pages)).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Str2FuncNameShapeInvalid"));
    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let error = str2func_builtin_registered(Value::string("sin")).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:str2func:TooManyOutputs"));
}

#[test]
fn func2str_returns_a_char_row_of_the_handle_name_without_resolving() {
    for (value, expected) in [
        (
            Value::function_handle("unresolved_text_target".into()),
            "unresolved_text_target",
        ),
        (
            Value::external_function_handle("pkg.unresolved_target".into()),
            "pkg.unresolved_target",
        ),
        (
            Value::method_function_handle("Class.method".into()),
            "Class.method",
        ),
    ] {
        let result = dispatch_func2str(value).unwrap();
        let Value::CharArray(chars) = result else {
            panic!("char row expected, got {result:?}")
        };
        assert_eq!(chars.rows, 1);
        assert_eq!(chars.row_string().as_deref(), Some(expected));
    }
}

#[test]
fn func2str_rejects_excess_outputs_before_input_inspection() {
    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let error = func2str_builtin_registered(Value::Num(1.0)).unwrap_err();
    assert_eq!(
        error.identifier(),
        FUNC2STR_ERROR_TOO_MANY_OUTPUTS.identifier
    );
}

fn unregistered_resident_value() -> Value {
    Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("valid unregistered resident fixture")
            .handle,
    )
}

#[test]
fn str2func_integer_audit_is_inapplicable() {
    assert_eq!(
        STR2FUNC_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    assert!(STR2FUNC_INTEGER_AUDIT.canonical_builtin.is_none());
}

#[test]
fn str2func_rejects_integer_and_resident_values_before_provider_access() {
    for value in [
        Value::Int(IntValue::U64(u64::MAX)),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
                .expect("integer tensor"),
        ),
        unregistered_resident_value(),
    ] {
        let error = dispatch_str2func(value).expect_err("non-text must reject");
        assert_eq!(error.identifier(), Some("RunMat:Str2FuncNameTypeInvalid"));
    }
}

#[test]
fn func2str_integer_audit_is_inapplicable() {
    assert_eq!(
        FUNC2STR_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    assert!(FUNC2STR_INTEGER_AUDIT.canonical_builtin.is_none());
}

#[test]
fn func2str_rejects_integer_and_resident_values_before_provider_access() {
    let integers = [
        IntValue::I8(1),
        IntValue::I16(1),
        IntValue::I32(1),
        IntValue::I64(1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(1),
    ];
    for value in integers.into_iter().map(Value::Int).chain([
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
                .expect("integer tensor"),
        ),
        unregistered_resident_value(),
    ]) {
        let error = dispatch_func2str(value).expect_err("non-handle rejection");
        assert_eq!(
            error.identifier(),
            FUNC2STR_ERROR_HANDLE_TYPE_INVALID.identifier
        );
        assert!(!error.message().to_ascii_lowercase().contains("provider"));
    }
}
