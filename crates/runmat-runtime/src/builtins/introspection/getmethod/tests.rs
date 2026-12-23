use super::*;

#[test]
fn callable_is_registered_as_a_runmat_only_extension() {
    assert_eq!(GETMETHOD_EXTENSIONS, [GETMETHOD_EXTENSION]);
    assert_eq!(GETMETHOD_EXTENSION.mode, BuiltinExtensionMode::RunMatOnly);
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = futures::executor::block_on(getmethod_builtin(
        Value::ClassRef("Example".into()),
        Value::String("method".into()),
    ))
    .expect_err("strict compatibility rejects RunMat getmethod");
    assert_eq!(error.identifier(), GETMETHOD_EXTENSION.error_identifier);
}

#[test]
fn integer_audit_rejects_all_integer_receivers_and_resident_numeric() {
    assert_eq!(
        GETMETHOD_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    for value in [
        Value::Int(runmat_value::IntValue::I8(1)),
        Value::Int(runmat_value::IntValue::I16(1)),
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::Int(runmat_value::IntValue::I64(1)),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Int(runmat_value::IntValue::U32(1)),
        Value::Int(runmat_value::IntValue::U64(1)),
    ] {
        let error =
            futures::executor::block_on(getmethod_builtin(value, Value::String("method".into())))
                .expect_err("integer receiver");
        assert_eq!(
            error.identifier(),
            GETMETHOD_ERROR_RECEIVER_UNSUPPORTED.identifier
        );
    }
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("valid unregistered resident fixture")
            .handle,
    );
    let error =
        futures::executor::block_on(getmethod_builtin(resident, Value::String("method".into())))
            .expect_err("resident receiver");
    assert_eq!(
        error.identifier(),
        GETMETHOD_ERROR_RECEIVER_UNSUPPORTED.identifier
    );

    let name_error = futures::executor::block_on(getmethod_builtin(
        Value::ClassRef("Example".into()),
        Value::Int(runmat_value::IntValue::U64(u64::MAX)),
    ))
    .expect_err("integer method name rejects without text conversion");
    assert_eq!(
        name_error.identifier(),
        GETMETHOD_ERROR_NAME_INVALID.identifier
    );
}
