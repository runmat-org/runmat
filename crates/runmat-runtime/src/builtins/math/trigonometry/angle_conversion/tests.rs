use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_builtins::{DEG2RAD_ERROR_INVALID_INPUT, RAD2DEG_ERROR_INVALID_INPUT};
use runmat_value::Value;

#[test]
fn registered_conversions_reject_resident_complex_integers_before_provider_lookup() {
    let _guard = test_support::accel_test_lock();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for (builtin, error_descriptor) in [
        ("deg2rad", &DEG2RAD_ERROR_INVALID_INPUT),
        ("rad2deg", &RAD2DEG_ERROR_INVALID_INPUT),
    ] {
        let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 2],
                runmat_accelerate_api::NumericElementType::U64,
                runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
            )
            .unwrap();
        assert!(runmat_accelerate_api::provider().is_none());
        let error = block_on(crate::call_builtin_async(
            builtin,
            &[Value::GpuTensor(allocation.handle.clone())],
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), error_descriptor.identifier);
        assert!(error
            .message()
            .contains("complex numbers with integer types"));
        assert_eq!(allocation.probe.retirements(), 0);
        assert!(allocation.handle.allocation_lease().validate_live().is_ok());
        drop(allocation.handle);
        assert_eq!(allocation.probe.retirements(), 1);
    }
}

#[test]
fn radian_functions_preserve_endpoints_and_handle_large_imaginary_angles() {
    use std::f64::consts::{PI, TAU};
    for (name, x, expected) in [
        ("cot", PI / 4., 1.),
        ("csc", PI / 6., 2.),
        ("wrapToPi", 3. * PI, PI),
        ("wrapToPi", -3. * PI, -PI),
        ("wrapTo2Pi", TAU, TAU),
        ("wrapTo2Pi", -TAU, 0.),
    ] {
        let Value::Num(y) = *block_on(crate::call_builtin_async(name, &[Value::Num(x)])).unwrap()
        else {
            panic!()
        };
        assert!((y - expected).abs() < 1e-12);
    }
    let z = block_on(crate::call_builtin_async(
        "cot",
        &[Value::Complex(0., 800.)],
    ))
    .unwrap();
    assert_eq!(z, Value::Complex(0., -1.));
    assert!(block_on(crate::call_builtin_async(
        "wrapToPi",
        &[Value::Complex(1., 1.)]
    ))
    .is_err());
}
