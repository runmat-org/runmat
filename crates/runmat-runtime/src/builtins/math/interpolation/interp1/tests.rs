use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).expect("tensor"))
}

fn int_row(storage: IntegerStorage) -> Value {
    let len = storage.len();
    let tensor = Tensor::new_integer(storage, vec![1, len]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn run(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    block_on(interp1_builtin(args))
}

#[test]
fn interp1_linear_midpoints() {
    let result = run(vec![
        row(&[1.0, 2.0, 3.0]),
        row(&[10.0, 20.0, 40.0]),
        row(&[1.5, 2.5]),
    ])
    .expect("interp1");
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![15.0, 30.0]);
}

#[test]
fn interp1_pairs_distinct_unsorted_x_with_each_sample_channel() {
    let y = Value::Tensor(
        Tensor::new(vec![30.0, 10.0, 20.0, 300.0, 100.0, 200.0], vec![3, 2])
            .expect("two sample channels"),
    );
    let result = run(vec![
        row(&[3.0, 1.0, 2.0]),
        y,
        row(&[0.0, 1.5, 3.5]),
        Value::String("linear".to_string().into()),
        Value::String("extrap".to_string().into()),
    ])
    .expect("distinct unsorted interp1");
    let Value::Tensor(tensor) = result else {
        panic!("expected query-by-channel output");
    };
    assert_eq!(tensor.shape(), &[1, 3, 2]);
    assert_eq!(
        tensor.materialize_f64(),
        vec![0.0, 15.0, 35.0, 0.0, 150.0, 350.0]
    );

    let nd = run(vec![
        row(&[3.0, 1.0, 2.0]),
        Value::Tensor(
            Tensor::new(vec![30.0, 10.0, 20.0, 300.0, 100.0, 200.0], vec![3, 1, 2])
                .expect("N-D sample channels"),
        ),
        row(&[1.5, 2.5]),
    ])
    .expect("N-D paired sample ordering");
    let Value::Tensor(tensor) = nd else {
        panic!("expected N-D query-by-channel output");
    };
    assert_eq!(tensor.shape(), &[1, 2, 1, 2]);
    assert_eq!(tensor.materialize_f64(), vec![15.0, 25.0, 150.0, 250.0]);

    let descending = run(vec![
        row(&[3.0, 2.0, 1.0]),
        row(&[30.0, 20.0, 10.0]),
        row(&[0.0, 1.5, 3.5]),
        Value::String("linear".to_string().into()),
        Value::String("extrap".to_string().into()),
    ])
    .expect("descending interp1");
    let Value::Tensor(tensor) = descending else {
        panic!("expected query-shaped descending output");
    };
    assert_eq!(tensor.materialize_f64(), vec![0.0, 15.0, 35.0]);

    for method in ["pchip", "spline"] {
        let unordered = run(vec![
            row(&[3.0, 1.0, 4.0, 2.0]),
            row(&[9.0, 1.0, 16.0, 4.0]),
            Value::Num(2.5),
            Value::String(method.to_string().into()),
        ])
        .expect("higher-order unordered interpolation");
        let ordered = run(vec![
            row(&[1.0, 2.0, 3.0, 4.0]),
            row(&[1.0, 4.0, 9.0, 16.0]),
            Value::Num(2.5),
            Value::String(method.to_string().into()),
        ])
        .expect("higher-order ordered reference");
        assert_eq!(unordered, ordered, "paired ordering for {method}");
    }

    let duplicate = run(vec![row(&[-0.0, 0.0]), row(&[1.0, 2.0]), Value::Num(0.5)])
        .expect_err("signed-zero duplicate points must be rejected");
    assert!(duplicate.message().contains("distinct"));
    let nonfinite = run(vec![
        row(&[1.0, f64::INFINITY]),
        row(&[10.0, 20.0]),
        Value::Num(1.5),
    ])
    .expect_err("nonfinite sample point must be rejected");
    assert!(nonfinite.message().contains("finite"));
}

#[test]
fn interp1_nonascending_host_x_with_resident_y_uses_paired_host_path() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[30.0, 10.0, 20.0],
                shape: &[1, 3],
            })
            .expect("upload unordered samples");
        let result = run(vec![
            row(&[3.0, 1.0, 2.0]),
            Value::GpuTensor(y.clone()),
            row(&[1.5, 2.5]),
        ])
        .expect("host ordering of resident Y");
        let Value::Tensor(tensor) = result else {
            panic!("nonascending X must not reach the ascending-only provider hook");
        };
        assert_eq!(tensor.materialize_f64(), vec![15.0, 25.0]);
        let duplicate = run(vec![
            row(&[2.0, 1.0, 2.0]),
            Value::GpuTensor(y.clone()),
            Value::Num(1.5),
        ])
        .expect_err("duplicate host X must fail before resident Y materialization");
        assert!(duplicate.message().contains("distinct"));
        y.release().expect("release borrowed Y");

        let x = provider
            .upload(&HostTensorView {
                data: &[3.0, 1.0, 2.0],
                shape: &[1, 3],
            })
            .expect("upload unordered X");
        let result = run(vec![
            Value::GpuTensor(x.clone()),
            row(&[30.0, 10.0, 20.0]),
            row(&[1.5, 2.5]),
        ])
        .expect("resident X host validation and ordering");
        let Value::Tensor(tensor) = result else {
            panic!("resident X follows host ordering admission");
        };
        assert_eq!(tensor.materialize_f64(), vec![15.0, 25.0]);
        x.release().expect("release borrowed X");
    });
}

#[test]
fn interp1_nearest() {
    let result = run(vec![
        row(&[1.0, 2.0, 3.0]),
        row(&[10.0, 20.0, 40.0]),
        row(&[1.2, 2.8]),
        Value::String("nearest".to_string().into()),
    ])
    .expect("interp1");
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![10.0, 40.0]);
}

#[test]
fn interp1_makima_uses_modified_slopes_and_preserves_query_shape() {
    let result = run(vec![
        row(&[0.0, 1.0, 2.0, 3.0, 4.0]),
        row(&[0.0, 0.0, 0.0, 1.0, 0.0]),
        row(&[2.5, 4.0]),
        Value::String("makima".to_string().into()),
    ])
    .expect("makima interp1");
    let Value::Tensor(tensor) = result else {
        panic!("expected query-shaped tensor");
    };
    assert_eq!(tensor.shape(), &[1, 2]);
    assert!((tensor.materialize_f64()[0] - 39.0 / 88.0).abs() < 1e-12);
    assert_eq!(tensor.materialize_f64()[1], 0.0);

    let extrapolated = run(vec![
        row(&[0.0, 1.0]),
        row(&[0.0, 1.0]),
        Value::Num(-1.0),
        Value::String("makima".to_string().into()),
    ])
    .expect("two-point makima extrapolation");
    assert_eq!(extrapolated, Value::Num(-1.0));

    let filled = run(vec![
        row(&[0.0, 1.0]),
        row(&[0.0, 1.0]),
        Value::Num(-1.0),
        Value::String("makima".to_string().into()),
        Value::Num(99.0),
    ])
    .expect("explicit makima fill");
    assert_eq!(filled, Value::Num(99.0));
}

#[test]
fn interp1_cubic_keeps_nan_default_distinct_from_pchip() {
    let samples = || {
        vec![
            row(&[0.0, 1.0, 2.0]),
            row(&[0.0, 1.0, 4.0]),
            Value::Num(-1.0),
        ]
    };
    let mut cubic = samples();
    cubic.push(Value::String("cubic".to_string().into()));
    let Value::Num(default_cubic) = run(cubic).expect("cubic default") else {
        panic!("expected scalar cubic output");
    };
    assert!(default_cubic.is_nan());

    let mut pchip = samples();
    pchip.push(Value::String("pchip".to_string().into()));
    let Value::Num(default_pchip) = run(pchip).expect("pchip default") else {
        panic!("expected scalar pchip output");
    };
    assert!(default_pchip.is_finite());

    let mut explicit = samples();
    explicit.push(Value::String("cubic".to_string().into()));
    explicit.push(Value::String("extrap".to_string().into()));
    assert_eq!(
        run(explicit).expect("explicit cubic extrapolation"),
        Value::Num(default_pchip)
    );

    let mut filled = samples();
    filled.push(Value::String("cubic".to_string().into()));
    filled.push(Value::Num(17.0));
    assert_eq!(run(filled).expect("explicit cubic fill"), Value::Num(17.0));
}

#[test]
fn interp1_reads_typed_integer_x_y_and_query_exactly() {
    let args = || {
        vec![
            int_row(IntegerStorage::I16(vec![1, 2, 3])),
            int_row(IntegerStorage::U16(vec![10, 20, 40])),
            int_row(IntegerStorage::I16(vec![1, 2])),
        ]
    };
    let error = run(args()).expect_err("compatible mode rejects integer samples");
    assert_eq!(
        error.identifier(),
        INTERP1_INTEGER_SAMPLE_EXTENSION.error_identifier
    );
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = run(args()).expect("RunMat integer interpolation");
    let Value::Tensor(tensor) = result else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.materialize_f64(), vec![10.0, 20.0]);
}

#[test]
fn interp1_gpu_implicit_x_linear_keeps_output_resident() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[10.0, 20.0, 40.0],
                shape: &[1, 3],
            })
            .expect("upload y");
        let result = run(vec![Value::GpuTensor(y.clone()), row(&[1.5, 2.5])]).expect("interp1");
        let Value::GpuTensor(handle) = result else {
            panic!("expected resident gpu output");
        };
        assert_eq!(handle.shape(), vec![1, 2]);
        let gathered = test_support::gather(Value::GpuTensor(handle)).expect("gather");
        assert_eq!(gathered.materialize_f64(), vec![15.0, 30.0]);
        y.release().expect("release borrowed y");
    });
}

#[test]
fn interp1_gpu_explicit_x_resident_query_preserves_series_shape() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[10.0, 20.0, 40.0, 100.0, 200.0, 400.0],
                shape: &[3, 2],
            })
            .expect("upload y");
        let xq = provider
            .upload(&HostTensorView {
                data: &[1.5, 2.5],
                shape: &[1, 2],
            })
            .expect("upload xq");
        let result = run(vec![
            row(&[1.0, 2.0, 3.0]),
            Value::GpuTensor(y.clone()),
            Value::GpuTensor(xq.clone()),
        ])
        .expect("interp1");
        let Value::GpuTensor(handle) = result else {
            panic!("expected resident gpu output");
        };
        assert_eq!(handle.shape(), vec![1, 2, 2]);
        let gathered = test_support::gather(Value::GpuTensor(handle)).expect("gather");
        assert_eq!(gathered.materialize_f64(), vec![15.0, 30.0, 150.0, 300.0]);
        y.release().expect("release borrowed y");
        xq.release().expect("release borrowed query");
    });
}

#[test]
fn interp1_gpu_explicit_query_makes_output_explicit() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[10.0, 20.0, 40.0],
                shape: &[1, 3],
            })
            .expect("upload y");
        let xq = provider
            .upload(&HostTensorView {
                data: &[1.5],
                shape: &[1, 1],
            })
            .expect("upload xq");
        let xq = xq
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("admit provenance view");
        let result = run(vec![
            Value::GpuTensor(y.clone()),
            Value::GpuTensor(xq.clone()),
        ])
        .expect("interp1");
        let Value::GpuTensor(output) = result else {
            panic!("expected resident output");
        };
        assert_eq!(
            runmat_accelerate_api::handle_provenance(&output),
            Some(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        );
        y.release().expect("release fixture input");
        xq.release().expect("release fixture input");
        output.release().expect("release fixture input");
    });
}

#[test]
fn interp1_gpu_allows_same_resident_handle_for_y_and_query() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0],
                shape: &[1, 3],
            })
            .expect("upload y/query");
        let metadata = y.wire_descriptor();
        let result = run(vec![
            Value::GpuTensor(y.clone()),
            Value::GpuTensor(y.clone()),
        ])
        .expect("same-handle Y/Xq interpolation");
        let Value::GpuTensor(output) = result else {
            panic!("expected resident output");
        };
        assert_eq!(output.shape(), vec![1, 3]);
        assert_eq!(y.wire_descriptor(), metadata);
        let gathered = test_support::gather(Value::GpuTensor(output)).expect("gather");
        assert_eq!(gathered.materialize_f64(), vec![1.0, 2.0, 3.0]);
        y.release().expect("release fixture input");
    });
}

#[test]
fn interp1_gpu_input_validation_rejects_alias_and_bad_class_metadata() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[10.0, 20.0],
                shape: &[1, 2],
            })
            .expect("upload y");
        let precision = runmat_accelerate_api::handle_precision(&y);
        assert!(!valid_interp1_gpu_input(
            &y,
            &[1, 2],
            precision,
            provider,
            &[&y],
        ));
        let other = provider
            .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
                data: runmat_accelerate_api::HostIntegerDataView::U64(&[1, 2]),
                shape: &[1, 2],
            })
            .expect("upload other");
        assert!(!valid_interp1_gpu_input(
            &other,
            &[1, 2],
            precision,
            provider,
            &[&y],
        ));
        y.release().expect("release fixture input");
        other.release().expect("release fixture input");
    });
}

#[test]
fn interp1_gpu_scalar_fill_value_uses_provider_path() {
    test_support::with_test_provider(|provider| {
        let y = provider
            .upload(&HostTensorView {
                data: &[10.0, 20.0],
                shape: &[1, 2],
            })
            .expect("upload y");
        let result = run(vec![
            Value::GpuTensor(y.clone()),
            Value::Num(0.0),
            Value::String("linear".to_string().into()),
            Value::Num(99.0),
        ])
        .expect("interp1");
        let Value::GpuTensor(handle) = result else {
            panic!("expected resident gpu output");
        };
        let gathered = test_support::gather(Value::GpuTensor(handle)).expect("gather");
        assert_eq!(gathered.materialize_f64(), vec![99.0]);
        y.release().expect("release borrowed y");
    });
}

#[test]
fn interp1_integer_extrapolation_is_independently_gated() {
    let args = || {
        vec![
            row(&[10.0, 20.0]),
            Value::Num(0.0),
            Value::String("linear".to_string().into()),
            Value::Int(runmat_value::IntValue::I16(99)),
        ]
    };
    let error = run(args()).expect_err("compatible mode rejects integer extrapolation");
    assert_eq!(
        error.identifier(),
        INTERP1_INTEGER_EXTRAPOLATION_EXTENSION.error_identifier
    );
    let _guard = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(run(args()).expect("RunMat extrapolation"), Value::Num(99.0));
}

#[test]
fn interp1_default_out_of_range_is_nan() {
    let result = run(vec![row(&[1.0, 2.0]), row(&[10.0, 20.0]), Value::Num(0.0)]).expect("interp1");
    let Value::Num(value) = result else {
        panic!("expected scalar");
    };
    assert!(value.is_nan());
}

#[test]
fn interp1_extrapolates_when_requested() {
    let result = run(vec![
        row(&[1.0, 2.0]),
        row(&[10.0, 20.0]),
        Value::Num(0.0),
        Value::String("extrap".to_string().into()),
    ])
    .expect("interp1");
    assert_eq!(result, Value::Num(0.0));
}

#[test]
fn interp1_descriptor_signatures_cover_surface() {
    let labels: Vec<&str> = INTERP1_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    assert!(labels.contains(&"Vq = interp1(Y, Xq)"));
    assert!(labels.contains(&"Vq = interp1(X, Y, Xq)"));
    assert!(labels.contains(&"Vq = interp1(X, Y, Xq, method, extrap)"));
}

#[test]
fn interp1_descriptor_errors_have_stable_codes() {
    let codes: Vec<&str> = INTERP1_DESCRIPTOR
        .errors
        .iter()
        .map(|error| error.code)
        .collect();
    assert!(codes.contains(&"RM.INTERP1.INVALID_ARGUMENT"));
    assert!(codes.contains(&"RM.INTERP1.INVALID_INPUT"));
    assert!(codes.contains(&"RM.INTERP1.INTERNAL"));
}

#[test]
fn interp1_too_few_args_uses_stable_identifier() {
    let err = run(vec![row(&[1.0, 2.0])]).expect_err("expected interp1 argument error");
    assert_eq!(err.identifier(), INTERP1_ERROR_INVALID_ARGUMENT.identifier);
}
