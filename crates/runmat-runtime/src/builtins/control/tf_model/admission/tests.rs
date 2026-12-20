use super::*;
use futures::executor::block_on;
use runmat_accelerate_api::{HostIntegerDataView, HostIntegerTensorView};
use runmat_value::{ComplexTensor, IntegerStorage, LogicalArray, Tensor};

fn ss_object(properties: impl IntoIterator<Item = (&'static str, Value)>) -> ObjectInstance {
    let mut object = runmat_value::UnboundedObjectBuilder::new("ss");
    for (name, value) in properties {
        object.insert(name.to_owned(), value);
    }
    object.finish()
}

#[test]
fn generic_ss_admission_accepts_complex_logical_and_zero_delay_arrays() {
    for a in [
        Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 2.0)], vec![1, 1]).unwrap()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ] {
        let object = ss_object([
            ("A", a),
            ("Ts", Value::Num(0.0)),
            (
                "InputDelay",
                Value::Tensor(Tensor::new(vec![0.0, 0.0], vec![1, 2]).unwrap()),
            ),
            (
                "OutputDelay",
                Value::LogicalArray(LogicalArray::new(vec![0, 0], vec![2, 1]).unwrap()),
            ),
        ]);
        preflight_ss_host_properties(&object, &["A", "Ts", "InputDelay", "OutputDelay"], "pzmap")
            .expect("consumed values admitted");
    }
}

#[test]
fn consumed_ss_integer_properties_require_exact_binary64_values() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let wide = || {
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
                .unwrap(),
        )
    };
    for name in ["A", "B", "C", "D", "Ts", "InputDelay", "OutputDelay"] {
        let object = ss_object([(name, wide())]);
        let error = preflight_ss_host_properties(&object, &[name], "pole")
            .expect_err("inexact consumed model property");
        assert_eq!(error.identifier(), Some("RunMat:pole:InvalidModel"));
    }
    let exact = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_992]), vec![1, 1]).unwrap(),
    );
    let object = ss_object([("A", exact)]);
    preflight_ss_host_properties(&object, &["A"], "pole").expect("aligned wide integer is exact");
}

#[test]
fn consumed_ss_integer_class_is_gated_before_resident_download() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let value = [1_u64];
        let resident = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&value),
                shape: &[1, 1],
            })
            .expect("resident integer state matrix");
        let object = ss_object([("A", Value::GpuTensor(resident)), ("Ts", Value::Num(0.0))]);
        provider.reset_telemetry();
        let error = block_on(super::super::ss_poles_from_object_async(&object, "pole"))
            .expect_err("integer state matrix extension disabled");
        assert_eq!(
            error.identifier(),
            SS_INTEGER_MATRIX_EXTENSION.error_identifier
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn consumed_ss_resident_integer_is_checked_after_one_owning_gather() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let value = [9_007_199_254_740_993_u64];
        let resident = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&value),
                shape: &[1, 1],
            })
            .expect("resident integer state matrix");
        let object = ss_object([("A", Value::GpuTensor(resident)), ("Ts", Value::Num(0.0))]);
        provider.reset_telemetry();
        let error = block_on(super::super::ss_poles_from_object_async(&object, "pole"))
            .expect_err("inexact resident state matrix");
        assert_eq!(error.identifier(), Some("RunMat:pole:InvalidModel"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 8);

        // Exactness is significant-bit based, not an abs(value)<=2^53
        // cutoff. This wider integer must still pass one owning gather.
        let exact = [1_u64 << 54];
        let resident = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&exact),
                shape: &[1, 1],
            })
            .expect("exact wide resident state matrix");
        let exact_object = ss_object([("A", Value::GpuTensor(resident)), ("Ts", Value::Num(0.0))]);
        provider.reset_telemetry();
        let (poles, sample) = block_on(super::super::ss_poles_from_object_async(
            &exact_object,
            "pole",
        ))
        .expect("exact wide resident state matrix is supported");
        assert_eq!(poles.len(), 1);
        assert_eq!(poles[0].re, exact[0] as f64);
        assert_eq!(poles[0].im, 0.0);
        assert_eq!(sample, 0.0);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 8);

        let value = [1_u64];
        let resident = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&value),
                shape: &[1, 1],
            })
            .expect("resident integer state matrix");
        let object = ss_object([
            ("A", Value::GpuTensor(resident)),
            (
                "B",
                Value::Tensor(
                    Tensor::new_integer(
                        IntegerStorage::U64(vec![9_007_199_254_740_993]),
                        vec![1, 1],
                    )
                    .unwrap(),
                ),
            ),
            ("Ts", Value::Num(0.0)),
        ]);
        provider.reset_telemetry();
        let error = block_on(super::super::gather_ss_property_values(
            &object,
            ["A", "B", "Ts"],
            "pzmap",
        ))
        .expect_err("host B invalid before resident A gather");
        assert_eq!(error.identifier(), Some("RunMat:pzmap:InvalidModel"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}
