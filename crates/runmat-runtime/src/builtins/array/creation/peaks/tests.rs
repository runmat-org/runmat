use super::*;
use crate::builtins::common::test_support;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

fn peaks_builtin(rest: Vec<Value>) -> crate::BuiltinResult<Value> {
    block_on(super::peaks_builtin(
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

fn gather_result(value: Value) -> Tensor {
    test_support::gather(value).expect("gather")
}

#[test]
fn peaks_default_shape() {
    let gathered = gather_result(peaks_builtin(vec![]).expect("peaks"));
    assert_eq!(gathered.shape(), &[49, 49]);
}

#[test]
fn peaks_n_shape() {
    let gathered = gather_result(peaks_builtin(vec![Value::Num(20.0)]).expect("peaks"));
    assert_eq!(gathered.shape(), &[20, 20]);
}

#[test]
fn peaks_scalar_n_must_be_greater_than_one() {
    for value in [Value::Num(0.0), Value::Num(1.0)] {
        let error = peaks_builtin(vec![value]).expect_err("invalid scalar n");
        assert!(error.message().contains("greater than 1"));
    }
}

#[test]
fn peaks_parses_all_integer_classes_without_f64_rounding() {
    let values = [
        IntegerStorage::I8(vec![3]),
        IntegerStorage::I16(vec![3]),
        IntegerStorage::I32(vec![3]),
        IntegerStorage::I64(vec![3]),
        IntegerStorage::U8(vec![3]),
        IntegerStorage::U16(vec![3]),
        IntegerStorage::U32(vec![3]),
        IntegerStorage::U64(vec![3]),
    ];
    for storage in values {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("typed scalar");
        assert!(matches!(
            block_on(parse_scalar_n(&Value::Tensor(tensor))),
            Ok(3)
        ));
    }

    let exact = 9_007_199_254_740_993_u64;
    let tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![exact]), vec![1, 1]).expect("typed scalar");
    assert!(matches!(
        block_on(parse_scalar_n(&Value::Tensor(tensor))),
        Ok(value) if value == exact as usize
    ));
}

#[test]
fn peaks_formula_known_value() {
    // The origin (x=0, y=0) is a well-known point.
    // Z = 3*(1)^2*exp(0 - 1) - 10*(0 - 0 - 0)*exp(0) - 1/3*exp(-1 - 0)
    //   = 3*exp(-1) - 0 - 1/3*exp(-1)
    //   = exp(-1) * (3 - 1/3)
    //   = exp(-1) * 8/3
    let expected = std::f64::consts::E.recip() * 8.0 / 3.0;
    let got = peaks_at(0.0, 0.0);
    assert!(
        (got - expected).abs() < 1e-12,
        "got {got}, expected {expected}"
    );
}

#[test]
fn peaks_xy_form() {
    use runmat_value::Tensor;
    let x = Tensor::new(vec![0.0, 1.0, 0.0, 1.0], vec![2, 2]).unwrap();
    let y = Tensor::new(vec![0.0, 0.0, 1.0, 1.0], vec![2, 2]).unwrap();
    let value =
        peaks_builtin(vec![Value::Tensor(x.clone()), Value::Tensor(y.clone())]).expect("peaks");
    match value {
        Value::Tensor(t) => {
            assert_eq!(t.shape(), &[2, 2]);
            for i in 0..4 {
                let expected = peaks_at(x.materialize_f64()[i], y.materialize_f64()[i]);
                assert!((t.materialize_f64()[i] - expected).abs() < 1e-12);
            }
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn peaks_xy_reads_typed_integer_coordinates_from_authoritative_storage() {
    let x = Tensor::new_integer(IntegerStorage::I16(vec![0, 1, 0, 1]), vec![2, 2]).unwrap();
    let y = Tensor::new_integer(IntegerStorage::I16(vec![0, 0, 1, 1]), vec![2, 2]).unwrap();

    let value = peaks_builtin(vec![Value::Tensor(x), Value::Tensor(y)]).expect("peaks");
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    for (index, (&x, &y)) in [0.0, 1.0, 0.0, 1.0]
        .iter()
        .zip([0.0, 0.0, 1.0, 1.0].iter())
        .enumerate()
    {
        assert!((tensor.materialize_f64()[index] - peaks_at(x, y)).abs() < 1.0e-12);
    }
}

#[test]
fn peaks_xy_multi_output_preserves_integer_coordinates_exactly() {
    let wide = 9_007_199_254_740_993_u64;
    let x = Tensor::new_integer(IntegerStorage::U64(vec![wide, wide + 1]), vec![1, 2])
        .expect("integer X");
    let y = Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![1, 2]).expect("integer Y");
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let Value::OutputList(values) =
        peaks_builtin(vec![Value::Tensor(x), Value::Tensor(y)]).expect("peaks")
    else {
        panic!("expected three outputs");
    };
    assert_eq!(values.len(), 3);
    let Value::Tensor(x) = &values[0] else {
        panic!("expected X tensor");
    };
    let Value::Tensor(y) = &values[1] else {
        panic!("expected Y tensor");
    };
    assert_eq!(
        x.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide, wide + 1]))
    );
    assert_eq!(y.integer_storage(), Some(&IntegerStorage::U64(vec![1, 2])));
    let Value::Tensor(z) = &values[2] else {
        panic!("expected Z tensor");
    };
    assert_eq!(z.shape(), &[1, 2]);
    assert!(z.integer_storage().is_none());
}

#[test]
fn peaks_xy_supports_compatible_sizes_without_relabeling_outputs() {
    let x = Value::Int(IntValue::I16(1));
    let y = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I16(vec![0, 1, 2, 3]), vec![2, 2]).expect("integer Y"),
    );
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let Value::OutputList(values) = peaks_builtin(vec![x, y]).expect("broadcast peaks") else {
        panic!("expected three outputs");
    };
    assert_eq!(values[0], Value::Int(IntValue::I16(1)));
    let Value::Tensor(y) = &values[1] else {
        panic!("expected Y tensor");
    };
    assert_eq!(
        y.integer_storage(),
        Some(&IntegerStorage::I16(vec![0, 1, 2, 3]))
    );
    let Value::Tensor(z) = &values[2] else {
        panic!("expected Z tensor");
    };
    assert_eq!(z.shape(), &[2, 2]);
}

#[test]
fn peaks_too_many_args_errors() {
    let err = peaks_builtin(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)]).unwrap_err();
    assert!(err.to_string().contains("0, 1, or 2"));
}

#[test]
fn peaks_too_many_outputs_errors() {
    // Simulate [a,b,c,d] = peaks() — out_count = 4 must be rejected.
    let _guard = crate::output_count::push_output_count(Some(4)).expect("output-count scope");
    let err = peaks_builtin(vec![]).unwrap_err();
    assert!(
        err.to_string().contains("too many output arguments"),
        "unexpected error: {err}"
    );
}

#[test]
fn peaks_non_integer_n_errors() {
    let err = peaks_builtin(vec![Value::Num(3.7)]).unwrap_err();
    assert!(err.to_string().contains("integer"));
}

#[test]
fn peaks_negative_n_errors() {
    let err = peaks_builtin(vec![Value::Num(-1.0)]).unwrap_err();
    assert!(err.to_string().contains("greater than 1"));
}

#[test]
fn peaks_n_too_large_errors() {
    // 2e19 exceeds usize::MAX on all common platforms; must error cleanly.
    let err = peaks_builtin(vec![Value::Num(2e19)]).unwrap_err();
    assert!(
        err.to_string().contains("too large"),
        "unexpected error: {err}"
    );
    let err = peaks_builtin(vec![Value::Num(usize::MAX as f64)]).unwrap_err();
    assert!(
        err.to_string().contains("too large"),
        "unexpected error: {err}"
    );
}

#[test]
fn peaks_type_defaults_to_49_square() {
    assert_eq!(
        peaks_type(&[], &ResolveContext::new(Vec::new())),
        Type::Tensor {
            shape: Some(vec![Some(49), Some(49)]),
        }
    );
}

#[test]
fn peaks_type_uses_literal_n() {
    let ctx = ResolveContext::new(vec![LiteralValue::Number(20.0)]);
    assert_eq!(
        peaks_type(&[Type::Num], &ctx),
        Type::Tensor {
            shape: Some(vec![Some(20), Some(20)]),
        }
    );
}

#[test]
fn peaks_type_unknown_scalar_n_still_infers_matrix_rank() {
    assert_eq!(
        peaks_type(&[Type::Num], &ResolveContext::new(Vec::new())),
        Type::Tensor {
            shape: Some(vec![None, None]),
        }
    );
}

#[test]
fn peaks_type_propagates_xy_matrix_shape() {
    let xy = Type::Tensor {
        shape: Some(vec![Some(3), Some(4)]),
    };
    assert_eq!(
        peaks_type(&[xy.clone(), xy], &ResolveContext::new(Vec::new())),
        Type::Tensor {
            shape: Some(vec![Some(3), Some(4)]),
        }
    );
}

#[test]
fn peaks_type_normalizes_xy_vectors_to_row_matrix() {
    let xy = Type::Tensor {
        shape: Some(vec![Some(5)]),
    };
    assert_eq!(
        peaks_type(&[xy.clone(), xy], &ResolveContext::new(Vec::new())),
        Type::Tensor {
            shape: Some(vec![Some(1), Some(5)]),
        }
    );
}

#[test]
fn peaks_type_rejects_known_nonscalar_n_input() {
    let matrix = Type::Tensor {
        shape: Some(vec![Some(2), Some(2)]),
    };
    assert_eq!(
        peaks_type(&[matrix], &ResolveContext::new(Vec::new())),
        Type::Unknown
    );
}

// -----------------------------------------------------------------------
// GPU parity tests
//
// The simple_provider used by with_test_provider has no GPU compute; it
// stores tensors in a host HashMap.  Calling provider.peaks(n) returns Err
// from that provider, so peaks_from_n falls back to the host path — meaning
// with_test_provider tests would silently compare CPU against CPU.
//
// The wgpu-gated tests below call provider.peaks / provider.peaks_xy
// *directly*, so we know for certain we are exercising the WGSL shader.
// CPU reference values come from the host peaks_at / compute_z functions.
// -----------------------------------------------------------------------

#[cfg(feature = "wgpu")]
mod wgpu_parity {
    use super::*;
    use crate::builtins::common::test_support;
    use runmat_accelerate::backend::wgpu::provider::{register_wgpu_provider, WgpuProviderOptions};
    use runmat_accelerate_api::{AccelProvider, HostTensorView, ProviderPrecision};

    fn wgpu_provider() -> &'static dyn AccelProvider {
        register_wgpu_provider(WgpuProviderOptions::default()).expect("wgpu provider");
        runmat_accelerate_api::provider().expect("provider registered")
    }

    fn tol(provider: &dyn AccelProvider) -> f64 {
        match provider.precision() {
            ProviderPrecision::F64 => 1e-10,
            ProviderPrecision::F32 => 1e-4,
        }
    }

    fn gather_handle(handle: runmat_accelerate_api::GpuTensorHandle) -> runmat_value::Tensor {
        test_support::gather(Value::GpuTensor(handle)).expect("gather")
    }

    /// peaks(n) shader matches host for n ∈ {1, 3, 7, 10, 20, 49}.
    /// Calls provider.peaks() directly so there is no silent fallback.
    #[test]
    fn peaks_wgpu_parity_n() {
        let provider = wgpu_provider();
        let tol = tol(provider);

        for &n in &[1usize, 3, 7, 10, 20, 49] {
            let (x_flat, y_flat) = make_axis(n);
            let (x_mat, y_mat) = make_grids(&x_flat, &y_flat, n, n);
            let z_ref = compute_z(&x_mat, &y_mat, n, n);

            let handle = provider
                .peaks(n)
                .unwrap_or_else(|e| panic!("provider.peaks({n}) failed: {e}"));
            let t = gather_handle(handle);

            assert_eq!(t.shape(), &[n, n], "shape mismatch for n={n}");
            for (i, (&gv, &cv)) in t.materialize_f64().iter().zip(z_ref.iter()).enumerate() {
                let err = (gv - cv).abs();
                assert!(
                    err <= tol,
                    "n={n} row={} col={}: gpu={gv:.8e} cpu={cv:.8e} err={err:.2e}",
                    i % n,
                    i / n,
                );
            }
        }
    }

    /// peaks(0) produces an empty tensor without panicking.
    #[test]
    fn peaks_wgpu_empty() {
        let provider = wgpu_provider();
        let handle = provider.peaks(0).expect("peaks(0)");
        let t = gather_handle(handle);
        assert_eq!(t.shape(), &[0, 0]);
        assert!(t.materialize_f64().is_empty());
    }

    /// peaks_xy shader matches host at coordinates spanning the interesting
    /// region: corners, origin, saddle points, and near the main peak.
    /// Calls provider.peaks_xy() directly — no silent fallback possible.
    #[test]
    fn peaks_wgpu_xy_parity() {
        let provider = wgpu_provider();
        let tol = tol(provider);

        let x_data: Vec<f64> = vec![
            -3.0, 0.0, 3.0, -3.0, 0.0, 3.0, -1.0, 0.5, 1.5, -2.5, 2.5, 0.0,
        ];
        let y_data: Vec<f64> = vec![
            -3.0, -3.0, -3.0, 3.0, 3.0, 3.0, -1.0, -0.5, 1.0, 0.0, 0.0, 0.5,
        ];
        let n = x_data.len();
        let shape = [1usize, n];

        let z_ref: Vec<f64> = x_data
            .iter()
            .zip(y_data.iter())
            .map(|(&x, &y)| peaks_at(x, y))
            .collect();

        let x_handle = provider
            .upload(&HostTensorView {
                data: &x_data,
                shape: &shape,
            })
            .expect("upload x");
        let y_handle = provider
            .upload(&HostTensorView {
                data: &y_data,
                shape: &shape,
            })
            .expect("upload y");

        let z_handle = provider
            .peaks_xy(&x_handle, &y_handle)
            .expect("provider.peaks_xy");
        let t = gather_handle(z_handle);

        assert_eq!(t.shape(), shape);
        for (i, (&gv, &cv)) in t.materialize_f64().iter().zip(z_ref.iter()).enumerate() {
            let err = (gv - cv).abs();
            assert!(
                err <= tol,
                "peaks_xy idx={i} x={} y={}: gpu={gv:.8e} cpu={cv:.8e} err={err:.2e}",
                x_data[i],
                y_data[i],
            );
        }
    }

    /// peaks_xy with empty tensors produces an empty result without panicking.
    #[test]
    fn peaks_wgpu_xy_empty() {
        let provider = wgpu_provider();
        let empty: &[f64] = &[];
        let shape = [0usize, 0];
        let x_handle = provider
            .upload(&HostTensorView {
                data: empty,
                shape: &shape,
            })
            .expect("upload x");
        let y_handle = provider
            .upload(&HostTensorView {
                data: empty,
                shape: &shape,
            })
            .expect("upload y");
        let z_handle = provider
            .peaks_xy(&x_handle, &y_handle)
            .expect("peaks_xy empty");
        let t = gather_handle(z_handle);
        assert!(t.materialize_f64().is_empty());
    }

    /// End-to-end: peaks_builtin(n) dispatches to GPU and returns a GpuTensor
    /// — confirms there is no silent host fallback.
    #[test]
    fn peaks_builtin_returns_gpu_tensor() {
        register_wgpu_provider(WgpuProviderOptions::default()).expect("wgpu provider");
        let value = peaks_builtin(vec![Value::Num(10.0)]).expect("peaks");
        assert!(
            matches!(value, Value::GpuTensor(_)),
            "expected GpuTensor from peaks(10), got {value:?}"
        );
    }

    /// End-to-end: peaks_builtin(X_gpu, Y_gpu) dispatches to GPU.
    #[test]
    fn peaks_builtin_xy_returns_gpu_tensor() {
        let provider = wgpu_provider();
        let x_data = [0.0f64, 1.0, -1.0];
        let y_data = [0.0f64, 0.5, -0.5];
        let shape = [1usize, 3];
        let x_handle = provider
            .upload(&HostTensorView {
                data: &x_data,
                shape: &shape,
            })
            .expect("upload x");
        let y_handle = provider
            .upload(&HostTensorView {
                data: &y_data,
                shape: &shape,
            })
            .expect("upload y");

        let value = peaks_builtin(vec![Value::GpuTensor(x_handle), Value::GpuTensor(y_handle)])
            .expect("peaks xy");
        assert!(
            matches!(value, Value::GpuTensor(_)),
            "expected GpuTensor from peaks(X_gpu, Y_gpu), got {value:?}"
        );
    }
}
