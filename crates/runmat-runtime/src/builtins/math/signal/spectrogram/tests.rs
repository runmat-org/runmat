use super::*;
use futures::executor::block_on;
#[cfg(feature = "wgpu")]
use runmat_accelerate_api::AccelProvider;
use runmat_builtins::builtin_catalog_entry_by_name;
use runmat_value::{IntegerStorage, Tensor};

#[test]
fn empty_numeric_frequency_tensor_selects_default_fft_grid() {
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
    let controls = [empty.clone(), empty.clone(), empty];
    let options = block_on(parse_options(
        crate::call::FunctionArgumentView::from_slice(&controls),
        8,
        false,
    ))
    .unwrap();
    assert!(matches!(options.grid, FrequencyGrid::Uniform { nfft: 256 }));
}

#[test]
fn singleton_numeric_window_tensor_selects_scalar_hamming_length() {
    let win = Value::Tensor(Tensor::new(vec![4.0], vec![1, 1]).unwrap());
    let controls = [win, Value::Num(2.0)];
    let options = block_on(parse_options(
        crate::call::FunctionArgumentView::from_slice(&controls),
        8,
        false,
    ))
    .unwrap();
    assert_eq!(options.window.len(), 4);
    assert_eq!(options.n_overlap, 2);
}

#[test]
fn output_publication_rounds_once_including_reserved_reassignment_coordinates() {
    // Public reassignment remains unsupported. Exercise the existing output
    // carrier directly so its reserved FC/TC slots cannot drift in class.
    let boundary = 1.0 + 3.0 * 2.0f64.powi(-25);
    assert_ne!(boundary, (boundary as f32) as f64);
    for precision in [
        super::super::common::output_precision::SignalPrecision::Single,
        super::super::common::output_precision::SignalPrecision::Double,
    ] {
        let _outputs = crate::output_count::push_output_count(Some(6)).expect("output-count scope");
        let output = output_eval(
            SpectrogramEvaluation {
                s: vec![Complex::new(boundary, -boundary)],
                f: vec![boundary],
                t: vec![boundary],
                ps: vec![boundary],
                fc: vec![boundary],
                tc: vec![boundary],
            },
            true,
            precision,
        )
        .unwrap();
        let Value::OutputList(values) = output else {
            panic!("six output slots")
        };
        assert_eq!(values.len(), 6);
        let single = precision == super::super::common::output_precision::SignalPrecision::Single;
        let dtype = if single {
            runmat_value::NumericDType::F32
        } else {
            runmat_value::NumericDType::F64
        };
        let expected = if single {
            (boundary as f32) as f64
        } else {
            boundary
        };
        let Value::ComplexTensor(stft) = &values[0] else {
            panic!("complex STFT")
        };
        assert_eq!(stft.numeric_dtype(), dtype);
        assert_eq!(stft.materialize_f64(), vec![(expected, -expected)]);
        for value in &values[1..] {
            let Value::Tensor(value) = value else {
                panic!("real coordinate/power")
            };
            assert_eq!(value.numeric_dtype(), dtype);
            assert_eq!(value.materialize_f64(), vec![expected]);
        }
    }
}

fn empty() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap())
}

/// MATLAB R2026a spectrogram with no output arguments plots in the current
/// figure (https://www.mathworks.com/help/signal/ref/spectrogram.html); a
/// statement call runs at nargout 0 and returns nothing.
#[cfg(feature = "plot-core")]
#[test]
fn zero_output_plots_the_estimate_and_returns_nothing() {
    use crate::builtins::plotting::state::{
        clone_figure, current_figure_handle, lock_plot_test_registry, reset_plot_state,
    };
    let _plot_guard = lock_plot_test_registry();
    reset_plot_state();
    let x = (0..64)
        .map(|idx| (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).sin())
        .collect::<Vec<_>>();
    let output = call(
        Value::Tensor(Tensor::new(x, vec![1, 64]).unwrap()),
        &[
            Value::Num(8.0),
            Value::Num(4.0),
            Value::Num(8.0),
            Value::Num(32.0),
        ],
        Some(0),
    )
    .unwrap();
    assert_eq!(output, Value::output_list(Vec::new()));
    let plotted = clone_figure(current_figure_handle()).expect("figure");
    assert_eq!(plotted.len(), 1);
    assert_eq!(
        plotted
            .axes_metadata(0)
            .and_then(|axes| axes.y_label.as_deref()),
        Some("Time (s)")
    );
    reset_plot_state();
}

fn call(x: Value, rest: &[Value], outputs: Option<usize>) -> BuiltinResult<Value> {
    let _guard = outputs
        .map(|count| crate::output_count::push_output_count(Some(count)))
        .transpose()
        .expect("output-count scope");
    block_on(evaluate(x, rest))
}

fn output_list(value: Value) -> Vec<Value> {
    let Value::OutputList(values) = value else {
        panic!("expected output list");
    };
    values
        .try_into_owned()
        .expect("unique output list")
        .try_into_unbounded_vec()
        .expect("unbounded output list")
}

#[test]
fn spectrogram_scalar_detector_reads_typed_integer_storage_exactly() {
    let scalar = Tensor::new_integer(IntegerStorage::I16(vec![16]), vec![1, 1]).expect("scalar");
    let vector =
        Tensor::new_integer(IntegerStorage::I16(vec![16, 32]), vec![1, 2]).expect("vector");

    assert!(is_scalar_numeric(&Value::Tensor(scalar)));
    assert!(!is_scalar_numeric(&Value::Tensor(vector)));
}

#[test]
fn descriptor_is_registered() {
    let builtin = builtin_catalog_entry_by_name(BUILTIN_NAME).expect("spectrogram builtin");
    let descriptor = builtin.descriptor;
    assert!(descriptor.signatures.iter().any(|sig| {
            sig.label == "[s, f, t, ps] = spectrogram(x, win, nOverlap, freqSpec, Fs, freqRange, spectrumType)"
        }));
}

#[test]
fn spectrogram_detects_time_frequency_bin() {
    let x = (0..64)
        .map(|idx| (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).sin())
        .collect::<Vec<_>>();
    let out = call(
        Value::Tensor(Tensor::new(x, vec![1, 64]).unwrap()),
        &[
            Value::Num(32.0),
            Value::Num(16.0),
            Value::Num(32.0),
            Value::Num(32.0),
        ],
        Some(4),
    )
    .unwrap();
    let values = output_list(out);
    let Value::ComplexTensor(s) = &values[0] else {
        panic!("expected stft");
    };
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f");
    };
    let Value::Tensor(t) = &values[2] else {
        panic!("expected t");
    };
    let Value::Tensor(ps) = &values[3] else {
        panic!("expected ps");
    };
    assert_eq!(s.shape(), [17, 3]);
    assert_eq!(ps.shape(), [17, 3]);
    assert_eq!(f.materialize_f64()[4], 4.0);
    assert_eq!(t.materialize_f64(), vec![0.5, 1.0, 1.5]);
    let first_column_peak = ps.materialize_f64()[..17]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();
    assert_eq!(first_column_peak, 4);
}

#[cfg(feature = "wgpu")]
#[test]
fn spectrogram_wgpu_keeps_uniform_stft_outputs_resident() {
    let Some(provider) =
        runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider().expect("wgpu provider")
    else {
        return;
    };
    let _guard = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let data = (0..64)
        .map(|idx| (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).sin())
        .collect::<Vec<_>>();
    let shape = [1usize, 64usize];
    let handle = provider
        .upload(&runmat_accelerate_api::HostTensorView {
            data: &data,
            shape: &shape,
        })
        .expect("upload");
    let out = call(
        Value::GpuTensor(handle.clone()),
        &[
            Value::Num(32.0),
            Value::Num(16.0),
            Value::Num(32.0),
            Value::Num(32.0),
        ],
        Some(4),
    )
    .expect("spectrogram gpu");
    let values = output_list(out);
    let Value::GpuTensor(s) = &values[0] else {
        panic!("expected resident stft");
    };
    assert_eq!(s.shape(), [17, 3]);
    assert_eq!(
        runmat_accelerate_api::handle_storage(s),
        runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved
    );
    for value in &values[1..=3] {
        assert!(matches!(value, Value::GpuTensor(_)));
    }
    let ps = crate::builtins::common::test_support::gather(values[3].clone()).expect("gather ps");
    assert_eq!(ps.shape(), [17, 3]);
    let peak = ps.materialize_f64()[..17]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();
    assert_eq!(peak, 4);
    handle.release().ok();
}

#[test]
fn spectrogram_defaults_match_documented_windowing_rule() {
    let x = Tensor::new(vec![1.0; 1024], vec![1, 1024]).unwrap();
    let out = call(Value::Tensor(x), &[], Some(3)).unwrap();
    let values = output_list(out);
    let Value::ComplexTensor(s) = &values[0] else {
        panic!("expected stft");
    };
    let Value::Tensor(t) = &values[2] else {
        panic!("expected t");
    };
    assert_eq!(default_window(1024).len(), 227);
    assert_eq!(s.shape()[0], 129);
    assert_eq!(s.shape()[1], t.materialize_f64().len());
}

#[test]
fn spectrogram_complex_defaults_to_twosided_and_rejects_onesided() {
    let data = (0..16).map(|idx| (idx as f64, 0.5)).collect();
    let x = runmat_value::ComplexTensor::new(data, vec![1, 16]).unwrap();
    let out = call(
        Value::ComplexTensor(x.clone()),
        &[Value::Num(8.0), Value::Num(4.0), Value::Num(8.0)],
        Some(3),
    )
    .unwrap();
    let values = output_list(out);
    let Value::ComplexTensor(s) = &values[0] else {
        panic!("expected stft");
    };
    assert_eq!(s.shape()[0], 8);

    let err = call(
        Value::ComplexTensor(x),
        &[
            Value::Num(8.0),
            Value::Num(4.0),
            Value::Num(8.0),
            Value::from("onesided"),
        ],
        Some(3),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:spectrogram:InvalidOption"));
}

#[test]
fn spectrogram_accepts_explicit_frequency_vector() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let freqs = Tensor::new(vec![0.0, std::f64::consts::PI], vec![2, 1]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[Value::Num(4.0), Value::Num(2.0), Value::Tensor(freqs)],
        Some(4),
    )
    .unwrap();
    let values = output_list(out);
    let Value::ComplexTensor(s) = &values[0] else {
        panic!("expected stft");
    };
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f");
    };
    assert_eq!(s.shape(), [2, 3]);
    assert_eq!(f.materialize_f64(), vec![0.0, std::f64::consts::PI]);
}

#[test]
fn spectrogram_power_scale_uses_coherent_gain() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[
            Value::Tensor(Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap()),
            Value::Num(0.0),
            Value::Num(4.0),
            Value::Num(4.0),
            Value::from("power"),
        ],
        Some(4),
    )
    .unwrap();
    let values = output_list(out);
    let Value::Tensor(ps) = &values[3] else {
        panic!("expected ps");
    };
    assert!((ps.materialize_f64()[0] - 1.0).abs() < 1e-12);
}

#[test]
fn spectrogram_explicit_empty_fs_uses_one_hz_units() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[Value::Num(4.0), Value::Num(2.0), empty(), empty()],
        Some(4),
    )
    .unwrap();
    let values = output_list(out);
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f");
    };
    let Value::Tensor(t) = &values[2] else {
        panic!("expected t");
    };
    assert_eq!(f.materialize_f64()[1], 1.0 / 256.0);
    assert_eq!(t.materialize_f64()[0], 2.0);
}

#[test]
fn spectrogram_omitted_fs_uses_normalized_time_units() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[Value::Num(4.0), Value::Num(2.0), Value::Num(4.0)],
        Some(4),
    )
    .unwrap();
    let values = output_list(out);
    let Value::Tensor(t) = &values[2] else {
        panic!("expected t");
    };
    assert!((t.materialize_f64()[0] - (1.0 / std::f64::consts::PI)).abs() < 1e-12);
}

#[test]
fn spectrogram_centered_even_nfft_uses_matlab_interval() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[
            Value::Num(4.0),
            Value::Num(0.0),
            Value::Num(4.0),
            Value::Num(4.0),
            Value::from("centered"),
        ],
        Some(2),
    )
    .unwrap();
    let values = output_list(out);
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f");
    };
    assert_eq!(f.materialize_f64(), vec![-1.0, 0.0, 1.0, 2.0]);
}

#[test]
fn spectrogram_reassigned_is_rejected_until_true_reassignment_exists() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let err = call(
        Value::Tensor(x),
        &[
            Value::Num(4.0),
            Value::Num(2.0),
            Value::Num(4.0),
            Value::from("reassigned"),
        ],
        Some(6),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:spectrogram:InvalidOption"));
}

#[test]
fn spectrogram_rejects_invalid_overlap() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let err = call(
        Value::Tensor(x),
        &[Value::Num(4.0), Value::Num(4.0)],
        Some(3),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:spectrogram:InvalidOverlap"));
}
