use super::*;
use futures::executor::block_on;
#[cfg(feature = "wgpu")]
use runmat_accelerate_api::AccelProvider;
use runmat_builtins::builtin_catalog_entry_by_name;
use runmat_value::IntegerStorage;

#[test]
fn empty_numeric_frequency_tensor_selects_default_fft_grid() {
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
    let controls = [empty.clone(), empty];
    let options = block_on(parse_options(
        crate::call::FunctionArgumentView::from_slice(&controls),
        8,
        false,
    ))
    .unwrap();
    assert!(matches!(options.grid, FrequencyGrid::Uniform { nfft: 256 }));
}

/// MATLAB R2026a periodogram with no output arguments plots in the current
/// figure (https://www.mathworks.com/help/signal/ref/periodogram.html); a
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
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(32.0),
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
            .and_then(|axes| axes.x_label.as_deref()),
        Some("Frequency (Hz)")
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

fn output_pair(value: Value) -> (Vec<f64>, Vec<f64>) {
    let Value::OutputList(values) = value else {
        panic!("expected output list");
    };
    let Value::Tensor(pxx) = &values[0] else {
        panic!("expected pxx tensor");
    };
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f tensor");
    };
    (pxx.materialize_f64().clone(), f.materialize_f64().clone())
}

fn output_pair_with_pxx_shape(value: Value) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
    let Value::OutputList(values) = value else {
        panic!("expected output list");
    };
    let Value::Tensor(pxx) = &values[0] else {
        panic!("expected pxx tensor");
    };
    let Value::Tensor(f) = &values[1] else {
        panic!("expected f tensor");
    };
    (
        pxx.materialize_f64().clone(),
        pxx.shape().to_vec(),
        f.materialize_f64().clone(),
    )
}

fn integer_tensor(values: Vec<i16>, shape: Vec<usize>) -> Tensor {
    Tensor::new_integer(IntegerStorage::I16(values), shape).expect("typed integer tensor")
}

#[test]
fn periodogram_scalar_detector_reads_typed_integer_storage_without_mirror() {
    let scalar = Tensor::new_integer(IntegerStorage::I16(vec![8]), vec![1, 1]).expect("scalar");
    let vector = integer_tensor(vec![8, 16], vec![1, 2]);

    assert!(is_scalar_numeric(&Value::Tensor(scalar)));
    assert!(!is_scalar_numeric(&Value::Tensor(vector)));
}

#[test]
fn descriptor_is_registered() {
    let builtin = builtin_catalog_entry_by_name(BUILTIN_NAME).expect("periodogram builtin");
    let descriptor = builtin.descriptor;
    assert!(descriptor
        .signatures
        .iter()
        .any(|sig| { sig.label == "[pxx, f] = periodogram(x, window, nfft, fs, freqrange)" }));
}

#[test]
fn periodogram_detects_sinusoid_bin() {
    let x = (0..32)
        .map(|idx| (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).sin())
        .collect::<Vec<_>>();
    let out = call(
        Value::Tensor(Tensor::new(x, vec![1, 32]).unwrap()),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(32.0),
            Value::Num(32.0),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, f) = output_pair(out);
    let (peak_idx, _) = pxx
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();
    assert_eq!(peak_idx, 4);
    assert_eq!(f[peak_idx], 4.0);
}

#[test]
fn periodogram_reads_typed_integer_vector_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let out = call(
        Value::Tensor(integer_tensor(vec![0, 1, 0, -1, 0, 1, 0, -1], vec![1, 8])),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(8.0),
            Value::Num(8.0),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, f) = output_pair(out);
    let (peak_idx, _) = pxx
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();
    assert_eq!(peak_idx, 2);
    assert_eq!(f[peak_idx], 2.0);
}

#[test]
fn periodogram_power_reports_mean_square_sinusoid_power() {
    let amp = 1.8;
    let x = (0..32)
        .map(|idx| amp * (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).cos())
        .collect::<Vec<_>>();
    let out = call(
        Value::Tensor(Tensor::new(x, vec![1, 32]).unwrap()),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(32.0),
            Value::Num(32.0),
            Value::from("power"),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, _) = output_pair(out);
    let peak = pxx.iter().copied().fold(0.0, f64::max);
    assert!((peak - amp * amp / 2.0).abs() < 1e-12);
}

#[test]
fn periodogram_accepts_matrix_columns() {
    let data = vec![
        1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0,
    ];
    let out = call(
        Value::Tensor(Tensor::new(data, vec![8, 2]).unwrap()),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(8.0),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, shape, f) = output_pair_with_pxx_shape(out);
    assert_eq!(shape, vec![5, 2]);
    assert_eq!(pxx.len(), 10);
    assert_eq!(f.len(), 5);
    assert!(pxx[0] > pxx[5]);
}

#[test]
fn periodogram_reads_typed_integer_matrix_storage_exactly() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let data = vec![
        1, 1, 1, 1, 0, 0, 0, 0, //
        0, 1, 0, -1, 0, 1, 0, -1,
    ];
    let out = call(
        Value::Tensor(integer_tensor(data, vec![8, 2])),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(8.0),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, shape, f) = output_pair_with_pxx_shape(out);
    assert_eq!(shape, vec![5, 2]);
    assert_eq!(pxx.len(), 10);
    assert_eq!(f.len(), 5);
    assert!(pxx[0] > pxx[5]);
}

#[test]
fn periodogram_accepts_explicit_frequency_vector() {
    let x = Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap();
    let frequencies = Tensor::new(vec![0.0, std::f64::consts::PI], vec![2, 1]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Tensor(frequencies),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, f) = output_pair(out);
    assert_eq!(f, vec![0.0, std::f64::consts::PI]);
    assert_eq!(pxx.len(), 2);
    assert!(pxx[0] > 0.5);
    assert!(pxx[1].abs() < 1e-12);
}

#[test]
fn periodogram_centered_odd_nfft_uses_fftshift_order() {
    let data = (0..5)
        .map(|idx| (idx as f64, if idx == 0 { 0.0 } else { 0.25 }))
        .collect::<Vec<_>>();
    let x = runmat_value::ComplexTensor::new(data, vec![1, 5]).unwrap();
    let out = call(
        Value::ComplexTensor(x),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(5.0),
            Value::from("centered"),
        ],
        Some(2),
    )
    .unwrap();
    let (_, f) = output_pair(out);
    assert_eq!(f.len(), 5);
    assert!((f[0] + 4.0 * std::f64::consts::PI / 5.0).abs() < 1e-12);
    assert_eq!(f[2], 0.0);
    assert!((f[4] - 4.0 * std::f64::consts::PI / 5.0).abs() < 1e-12);
}

#[test]
fn periodogram_centered_even_nfft_uses_matlab_interval() {
    let x = Tensor::new(vec![1.0, 0.0, 0.0, 0.0], vec![1, 4]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(4.0),
            Value::Num(4.0),
            Value::from("centered"),
        ],
        Some(2),
    )
    .unwrap();
    let (_, f) = output_pair(out);
    assert_eq!(f, vec![-1.0, 0.0, 1.0, 2.0]);
}

#[test]
fn periodogram_rejects_wrong_window_length() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let window = Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap();
    let err = call(Value::Tensor(x), &[Value::Tensor(window)], Some(2)).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:periodogram:InvalidWindow"));
}

#[test]
fn periodogram_folds_signal_when_nfft_is_shorter_than_window() {
    let x = Tensor::new(vec![1.0; 8], vec![1, 8]).unwrap();
    let out = call(
        Value::Tensor(x),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(4.0),
        ],
        Some(2),
    )
    .unwrap();
    let (pxx, f) = output_pair(out);
    assert_eq!(pxx.len(), 3);
    assert_eq!(f.len(), 3);
    assert!(pxx[0] > 1.0);
    assert!(pxx[1..].iter().all(|value| value.abs() < 1e-12));
}

#[cfg(feature = "wgpu")]
#[test]
fn periodogram_wgpu_keeps_uniform_outputs_resident() {
    let Some(provider) =
        runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider().expect("wgpu provider")
    else {
        return;
    };
    let _guard = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let data = (0..32)
        .map(|idx| (2.0 * std::f64::consts::PI * 4.0 * idx as f64 / 32.0).sin())
        .collect::<Vec<_>>();
    let shape = [1usize, 32usize];
    let handle = provider
        .upload(&runmat_accelerate_api::HostTensorView {
            data: &data,
            shape: &shape,
        })
        .expect("upload");
    let out = call(
        Value::GpuTensor(handle.clone()),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(32.0),
            Value::Num(32.0),
        ],
        Some(2),
    )
    .expect("periodogram gpu");
    let Value::OutputList(values) = out else {
        panic!("expected output list");
    };
    for value in &values {
        assert!(matches!(value, Value::GpuTensor(_)));
    }
    let pxx = crate::builtins::common::test_support::gather(values[0].clone()).expect("gather pxx");
    let f = crate::builtins::common::test_support::gather(values[1].clone()).expect("gather f");
    assert_eq!(pxx.shape(), [17, 1]);
    assert_eq!(f.materialize_f64()[4], 4.0);
    let peak = pxx
        .materialize_f64()
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();
    assert_eq!(peak, 4);
    handle.release().ok();
}

#[cfg(feature = "wgpu")]
#[test]
fn periodogram_wgpu_centered_even_nfft_matches_host_order() {
    let Some(provider) =
        runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider().expect("wgpu provider")
    else {
        return;
    };
    let _guard = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let data = vec![1.0, -2.0, 3.0, -4.0];
    let shape = [1usize, 4usize];
    let handle = provider
        .upload(&runmat_accelerate_api::HostTensorView {
            data: &data,
            shape: &shape,
        })
        .expect("upload");
    let args = [
        Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
        Value::Num(4.0),
        Value::Num(4.0),
        Value::from("centered"),
    ];
    let host = call(
        Value::Tensor(Tensor::new(data.clone(), vec![1, 4]).unwrap()),
        &args,
        Some(2),
    )
    .expect("periodogram host");
    let (host_pxx, host_f) = output_pair(host);

    let gpu =
        call(Value::GpuTensor(handle.clone()), &args, Some(2)).expect("periodogram gpu centered");
    let Value::OutputList(values) = gpu else {
        panic!("expected output list");
    };
    let gpu_pxx =
        crate::builtins::common::test_support::gather(values[0].clone()).expect("gather pxx");
    let gpu_f = crate::builtins::common::test_support::gather(values[1].clone()).expect("gather f");

    assert_eq!(gpu_f.materialize_f64(), host_f);
    assert_eq!(gpu_pxx.materialize_f64().len(), host_pxx.len());
    for (idx, (actual, expected)) in gpu_pxx
        .materialize_f64()
        .iter()
        .zip(host_pxx.iter())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < 1e-6,
            "centered bin {idx}: gpu {actual}, host {expected}"
        );
    }
    handle.release().ok();
}

#[test]
fn periodogram_explicit_empty_fs_uses_one_hz_units() {
    let x = Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap();
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
    let out = call(
        Value::Tensor(x),
        &[empty.clone(), empty.clone(), empty],
        Some(2),
    )
    .unwrap();
    let (pxx, f) = output_pair(out);
    assert!((pxx[0] - 4.0).abs() < 1e-12);
    assert_eq!(f[0], 0.0);
    assert!((f[1] - 1.0 / 256.0).abs() < 1e-12);
}

#[test]
fn periodogram_rejects_onesided_complex_input() {
    let x = runmat_value::ComplexTensor::new(vec![(1.0, 1.0); 8], vec![1, 8]).unwrap();
    let err = call(
        Value::ComplexTensor(x),
        &[
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(8.0),
            Value::from("onesided"),
        ],
        Some(2),
    )
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:periodogram:InvalidRange"));
}

#[test]
fn default_nfft_uses_next_power_of_two_with_minimum() {
    assert_eq!(default_nfft(4).unwrap(), 256);
    assert_eq!(default_nfft(300).unwrap(), 512);
}
