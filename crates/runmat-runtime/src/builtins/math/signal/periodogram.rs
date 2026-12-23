//! MATLAB-compatible periodogram power spectral density estimate.
use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor, PERIODOGRAM_ERROR_ARG_COUNT,
    PERIODOGRAM_ERROR_INTERNAL, PERIODOGRAM_ERROR_INVALID_FS, PERIODOGRAM_ERROR_INVALID_NFFT,
    PERIODOGRAM_ERROR_INVALID_RANGE, PERIODOGRAM_ERROR_INVALID_SIGNAL,
    PERIODOGRAM_ERROR_INVALID_WINDOW, PERIODOGRAM_INTEGER_CONTROL_EXTENSION,
    PERIODOGRAM_INTEGER_SIGNAL_EXTENSION,
};

use num_complex::Complex;
use runmat_accelerate_api::{
    ProviderSpectralFrameMode, ProviderSpectralRange, ProviderSpectralRequest,
};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};
use rustfft::FftPlanner;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::math::signal::common::{
    centered_frequency_offset, centered_shift, gpu_matrix_shape, parse_nonnegative_integer,
    parse_scalar_f64, value_to_complex_vector,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "periodogram";
const DEFAULT_NFFT_MIN: usize = 256;
const MAX_NFFT: usize = 1 << 22;
const EPS: f64 = 1.0e-12;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::periodogram")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "periodogram",
    op_kind: GpuOpKind::Custom("periodogram-psd"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("uniform_spectral_estimate")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Uniform-grid periodograms window, FFT, select, and power-scale on GPU for resident inputs; explicit-frequency forms fall back to host.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::periodogram")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "periodogram",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "periodogram materialises PSD and frequency vectors and is not fused.",
};

use runmat_builtins::{
    SpectrogramFlags, SpectrogramRange as FrequencyRange, SpectrogramScale as SpectrumScale,
};

#[derive(Clone, Debug)]
enum FrequencyGrid {
    Uniform { nfft: usize },
    Explicit { frequencies: Vec<f64> },
}

#[derive(Clone, Debug)]
struct SignalColumns {
    columns: Vec<Vec<Complex<f64>>>,
    rows: usize,
    cols: usize,
    is_complex: bool,
}

#[derive(Clone, Debug)]
struct PeriodogramOptions {
    window: Vec<f64>,
    grid: FrequencyGrid,
    frequency_units: FrequencyUnits,
    range: FrequencyRange,
    scale: SpectrumScale,
    reassigned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FrequencyUnits {
    NormalizedRadians,
    Hz(f64),
}

#[derive(Clone, Debug)]
struct PeriodogramEvaluation {
    pxx: Vec<f64>,
    f: Vec<f64>,
    columns: usize,
}

fn periodogram_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    periodogram_error_with_message(error.message, error)
}

fn periodogram_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    periodogram_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn periodogram_control_error(
    error: &'static BuiltinErrorDescriptor,
    source: RuntimeError,
) -> RuntimeError {
    let mut error = periodogram_error_with_detail(error, source.message());
    error.source = Some(Box::new(source));
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

fn periodogram_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "periodogram",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::signal::periodogram"
)]
async fn periodogram_builtin(
    x: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate_view(x, rest.view()).await
}

#[cfg(test)]
pub async fn evaluate(x: Value, rest: &[Value]) -> BuiltinResult<Value> {
    evaluate_view(x, crate::call::FunctionArgumentView::from_slice(rest)).await
}

async fn evaluate_view(
    x: Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let descriptor = &runmat_builtins::PERIODOGRAM_DESCRIPTOR;
    if !descriptor.accepts_input_count(1 + rest.len())
        || crate::output_count::current_output_count().is_some_and(|count| {
            descriptor
                .output_limit(Some(1 + rest.len()))
                .is_some_and(|limit| count > limit)
        })
    {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_ARG_COUNT));
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&x, BUILTIN_NAME)?;
    for value in rest {
        crate::builtins::common::validation::reject_typed_complex_integer(value, BUILTIN_NAME)?;
    }
    for (value, extension) in std::iter::once((&x, &PERIODOGRAM_INTEGER_SIGNAL_EXTENSION)).chain(
        rest.iter()
            .map(|value| (value, &PERIODOGRAM_INTEGER_CONTROL_EXTENSION)),
    ) {
        if crate::builtins::common::validation::value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)?;
        }
    }
    // MATLAB R2026a periodogram: with no output arguments it plots the
    // estimate in dB in the current figure
    // (https://www.mathworks.com/help/signal/ref/periodogram.html). A
    // statement call runs at nargout 0.
    let plot_requested = crate::output_count::no_outputs_requested();
    #[cfg(not(feature = "plot-core"))]
    if plot_requested {
        return Err(crate::plotting_hooks::unavailable_presentation());
    }
    let output_precision = super::common::output_precision::SignalPrecision::of(&x);
    let source = if let Value::GpuTensor(handle) = &x {
        Some(handle.clone())
    } else {
        None
    };
    let borrowed = std::iter::once(&x)
        .chain(rest.iter())
        .filter_map(|value| {
            if let Value::GpuTensor(handle) = value {
                Some(handle.clone())
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    for handle in &borrowed {
        super::resident_output::owner(handle, || periodogram_error(&PERIODOGRAM_ERROR_INTERNAL))?;
    }
    let _guards = borrowed
        .iter()
        .map(runmat_accelerate_api::ResidencyRestoreGuard::new)
        .collect::<Vec<_>>();
    ensure_periodogram_integer_boundary(
        &x,
        &PERIODOGRAM_INTEGER_SIGNAL_EXTENSION,
        "signal",
        &PERIODOGRAM_ERROR_INVALID_SIGNAL,
    )
    .await?;
    for (index, value) in rest.iter().enumerate() {
        let error = match index {
            0 => &PERIODOGRAM_ERROR_INVALID_WINDOW,
            1 => &PERIODOGRAM_ERROR_INVALID_NFFT,
            2 => &PERIODOGRAM_ERROR_INVALID_FS,
            _ => &PERIODOGRAM_ERROR_INVALID_RANGE,
        };
        ensure_periodogram_integer_boundary(
            value,
            &PERIODOGRAM_INTEGER_CONTROL_EXTENSION,
            "numeric control",
            error,
        )
        .await?;
    }
    // The plot reads host values; only numerical outputs stay resident.
    let parsed = if let (Value::GpuTensor(handle), false) = (&x, plot_requested) {
        let (rows, cols) = gpu_matrix_shape(BUILTIN_NAME, "x", handle).map_err(|err| {
            periodogram_error_with_detail(&PERIODOGRAM_ERROR_INVALID_SIGNAL, err.message())
        })?;
        let complex_input = runmat_accelerate_api::handle_storage(handle)
            == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved;
        let options = parse_options(rest, rows, complex_input).await?;
        let controls = rest
            .iter()
            .filter_map(|value| {
                if let Value::GpuTensor(handle) = value {
                    Some(handle)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        if let Some(value) = output_gpu(handle, rows, cols, &options, &controls).await? {
            return Ok(value);
        }
        Some(options)
    } else {
        None
    };
    let input = value_to_signal_columns(x).await?;
    if input.rows == 0 || input.cols == 0 {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_SIGNAL));
    }
    let options = match parsed {
        Some(options) => options,
        None => parse_options(rest, input.rows, input.is_complex).await?,
    };
    if options.reassigned {
        let runtime = crate::context::legacy::active();
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            BUILTIN_NAME,
            "frequency reassignment requires auxiliary Fourier transforms",
        )?;
    }
    let (eval, centers) = compute_periodogram(&input.columns, &options)?;
    #[cfg(feature = "plot-core")]
    if plot_requested {
        presentation::plot_periodogram(&eval, &options)?;
        return Ok(Value::output_list(Vec::new()));
    }
    let output = output_eval(eval, centers, output_precision)?;
    match source {
        Some(source) => super::resident_output::restore_named(
            &source,
            output,
            if options.reassigned { 4 } else { 2 },
            BUILTIN_NAME,
            &borrowed.iter().collect::<Vec<_>>(),
        ),
        None => Ok(output),
    }
}

async fn ensure_periodogram_integer_boundary(
    value: &Value,
    extension: &'static BuiltinExtensionDescriptor,
    role: &str,
    error: &'static BuiltinErrorDescriptor,
) -> BuiltinResult<()> {
    use crate::builtins::common::validation::{
        native_integer_value_is_exact_f64_async, value_has_native_integer_class,
    };
    if !value_has_native_integer_class(value) {
        return Ok(());
    }
    crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)?;
    if !native_integer_value_is_exact_f64_async(value).await? {
        return Err(periodogram_error_with_detail(
            error,
            format!("integer {role} values must be exactly representable as double"),
        ));
    }
    Ok(())
}

struct FrequencyReassignment {
    original: Vec<f64>,
    centers: Vec<f64>,
}

fn output_eval(
    eval: PeriodogramEvaluation,
    centers: Option<FrequencyReassignment>,
    precision: super::common::output_precision::SignalPrecision,
) -> BuiltinResult<Value> {
    let freq_len = eval.f.len();
    let pxx = precision
        .real(eval.pxx, vec![freq_len, eval.columns])
        .map(Value::Tensor)
        .map_err(|e| periodogram_error_with_detail(&PERIODOGRAM_ERROR_INTERNAL, e))?;
    let f = precision
        .real(eval.f, vec![freq_len, 1])
        .map(Value::Tensor)
        .map_err(|e| periodogram_error_with_detail(&PERIODOGRAM_ERROR_INTERNAL, e))?;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        if out_count == 1 {
            return Ok(Value::output_list(vec![pxx]));
        }
        let mut outputs = vec![pxx, f];
        if let Some(centers) = centers {
            for data in [centers.original, centers.centers]
                .into_iter()
                .take(out_count - 2)
            {
                outputs.push(Value::Tensor(
                    precision
                        .real(data, vec![freq_len, eval.columns])
                        .map_err(|e| {
                            periodogram_error_with_detail(&PERIODOGRAM_ERROR_INTERNAL, e)
                        })?,
                ));
            }
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count, outputs,
        ));
    }
    Ok(pxx)
}

async fn output_gpu(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    rows: usize,
    cols: usize,
    options: &PeriodogramOptions,
    controls: &[&runmat_accelerate_api::GpuTensorHandle],
) -> BuiltinResult<Option<Value>> {
    if options.reassigned {
        return Ok(None);
    }
    let FrequencyGrid::Uniform { nfft } = options.grid else {
        return Ok(None);
    };
    let window_energy = options.window.iter().map(|v| v * v).sum::<f64>();
    let coherent_gain = options.window.iter().sum::<f64>();
    if window_energy <= 0.0 || !window_energy.is_finite() {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
    }
    let denominator = match options.scale {
        SpectrumScale::Psd => frequency_scale(options.frequency_units) * window_energy,
        SpectrumScale::Power => {
            let gain_sq = coherent_gain * coherent_gain;
            if gain_sq <= EPS || !gain_sq.is_finite() {
                return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
            }
            gain_sq
        }
    };
    let input_len = rows
        .checked_mul(cols)
        .ok_or_else(|| periodogram_error(&PERIODOGRAM_ERROR_INTERNAL))?;
    let provider =
        super::resident_output::owner(handle, || periodogram_error(&PERIODOGRAM_ERROR_INTERNAL))?;
    let request = ProviderSpectralRequest {
        input: handle,
        input_len,
        input_complex: runmat_accelerate_api::handle_storage(handle)
            == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
        window: &options.window,
        nfft,
        frame_count: cols,
        frame_mode: ProviderSpectralFrameMode::FoldedColumns { input_rows: rows },
        range: gpu_range(options.range),
        denominator,
    };
    let estimate = match runmat_accelerate_api::uniform_spectral_estimate(request.clone()).await {
        Ok(estimate) => estimate,
        Err(error) if error.is_unsupported() => return Ok(None),
        Err(error) => {
            return Err(crate::runtime_error::with_provider_execution_source(
                periodogram_error_with_detail(
                    &PERIODOGRAM_ERROR_INTERNAL,
                    format!("provider spectral estimate failed: {error}"),
                ),
                error,
            ))
        }
    };
    let output_error = || {
        periodogram_error_with_detail(
            &PERIODOGRAM_ERROR_INTERNAL,
            "provider returned malformed spectral output",
        )
    };
    let estimate =
        super::resident_output::spectral(estimate, &request, provider, controls, output_error)?;
    let context = super::resident_output::OutputContext {
        input: handle,
        provider,
        caller_inputs: controls,
    };
    let f_values = frequency_vector(nfft, options.frequency_units, options.range);
    let f_shape = [estimate.rows, 1usize];
    let f = context.coordinate(
        f_values,
        f_shape.to_vec(),
        &[&estimate.s, &estimate.ps],
        BUILTIN_NAME,
        output_error,
    )?;
    let pxx = crate::builtins::common::gpu_helpers::resident_gpu_value(estimate.ps)?;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Some(Value::output_list(Vec::new())));
        }
        if out_count == 1 {
            return Ok(Some(Value::output_list(vec![pxx])));
        }
        return Ok(Some(crate::output_count::output_list_with_padding(
            out_count,
            vec![pxx, f],
        )));
    }
    Ok(Some(pxx))
}

async fn value_to_signal_columns(value: Value) -> BuiltinResult<SignalColumns> {
    let value = match value {
        Value::GpuTensor(handle) => {
            let provider = super::resident_output::owner(&handle, || {
                periodogram_error(&PERIODOGRAM_ERROR_INTERNAL)
            })?;
            crate::builtins::common::gpu_helpers::download_value_preserving_residency_async(
                provider, &handle,
            )
            .await
            .map_err(|source| {
                periodogram_control_error(&PERIODOGRAM_ERROR_INVALID_SIGNAL, source)
            })?
        }
        value => value,
    };
    match value {
        Value::Tensor(tensor) => tensor_to_signal_columns(tensor),
        Value::ComplexTensor(tensor) => complex_tensor_to_signal_columns(tensor),
        Value::LogicalArray(logical) => {
            let tensor =
                crate::builtins::common::tensor::logical_to_tensor(&logical).map_err(|err| {
                    periodogram_error_with_detail(&PERIODOGRAM_ERROR_INVALID_SIGNAL, err)
                })?;
            tensor_to_signal_columns(tensor)
        }
        Value::Num(n) => Ok(SignalColumns {
            columns: vec![vec![Complex::new(n, 0.0)]],
            rows: 1,
            cols: 1,
            is_complex: false,
        }),
        Value::Int(i) => Ok(SignalColumns {
            columns: vec![vec![Complex::new(i.to_f64(), 0.0)]],
            rows: 1,
            cols: 1,
            is_complex: false,
        }),
        Value::Bool(b) => Ok(SignalColumns {
            columns: vec![vec![Complex::new(if b { 1.0 } else { 0.0 }, 0.0)]],
            rows: 1,
            cols: 1,
            is_complex: false,
        }),
        Value::Complex(re, im) => Ok(SignalColumns {
            columns: vec![vec![Complex::new(re, im)]],
            rows: 1,
            cols: 1,
            is_complex: true,
        }),
        other => Err(periodogram_error_with_detail(
            &PERIODOGRAM_ERROR_INVALID_SIGNAL,
            format!(
                "unsupported input type {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn tensor_to_signal_columns(tensor: Tensor) -> BuiltinResult<SignalColumns> {
    if tensor.shape().len() > 2 {
        return Err(periodogram_error_with_detail(
            &PERIODOGRAM_ERROR_INVALID_SIGNAL,
            "x must be a vector or 2-D matrix",
        ));
    }
    let rows = tensor.rows();
    let cols = tensor.cols();
    if rows == 1 || cols == 1 {
        let values = tensor_utils::tensor_into_values_f64(tensor);
        return Ok(SignalColumns {
            columns: vec![values
                .into_iter()
                .map(|value| Complex::new(value, 0.0))
                .collect()],
            rows: rows.max(cols),
            cols: 1,
            is_complex: false,
        });
    }
    let mut columns = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut column = Vec::with_capacity(rows);
        for row in 0..rows {
            column.push(Complex::new(
                tensor_utils::tensor_value_f64(&tensor, row + col * rows),
                0.0,
            ));
        }
        columns.push(column);
    }
    Ok(SignalColumns {
        columns,
        rows,
        cols,
        is_complex: false,
    })
}

fn complex_tensor_to_signal_columns(
    tensor: runmat_value::ComplexTensor,
) -> BuiltinResult<SignalColumns> {
    if tensor.shape().len() > 2 {
        return Err(periodogram_error_with_detail(
            &PERIODOGRAM_ERROR_INVALID_SIGNAL,
            "x must be a vector or 2-D matrix",
        ));
    }
    let rows = tensor.rows();
    let cols = tensor.cols();
    let is_complex = true;
    if rows == 1 || cols == 1 {
        return Ok(SignalColumns {
            columns: vec![tensor
                .materialize_f64()
                .into_iter()
                .map(|(re, im)| Complex::new(re, im))
                .collect()],
            rows: rows.max(cols),
            cols: 1,
            is_complex,
        });
    }
    let mut columns = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut column = Vec::with_capacity(rows);
        for row in 0..rows {
            let (re, im) = tensor.materialize_f64()[row + col * rows];
            column.push(Complex::new(re, im));
        }
        columns.push(column);
    }
    Ok(SignalColumns {
        columns,
        rows,
        cols,
        is_complex,
    })
}

async fn parse_options(
    rest: crate::call::FunctionArgumentView<'_>,
    signal_len: usize,
    complex_input: bool,
) -> BuiltinResult<PeriodogramOptions> {
    let mut idx = 0usize;
    let window = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            vec![1.0; signal_len]
        } else if keyword(value)?.is_some() {
            vec![1.0; signal_len]
        } else {
            idx += 1;
            parse_window(value.clone(), signal_len).await?
        }
    } else {
        vec![1.0; signal_len]
    };
    let window_len = window.len();

    let grid = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            FrequencyGrid::Uniform {
                nfft: default_nfft(window_len)?,
            }
        } else if keyword(value)?.is_some() {
            FrequencyGrid::Uniform {
                nfft: default_nfft(window_len)?,
            }
        } else {
            idx += 1;
            parse_frequency_grid(value.clone()).await?
        }
    } else {
        FrequencyGrid::Uniform {
            nfft: default_nfft(window_len)?,
        }
    };

    let frequency_units = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            FrequencyUnits::Hz(1.0)
        } else if keyword(value)?.is_some() {
            FrequencyUnits::NormalizedRadians
        } else {
            idx += 1;
            let parsed = parse_scalar_f64(BUILTIN_NAME, "fs", value).map_err(|err| {
                periodogram_error_with_detail(&PERIODOGRAM_ERROR_INVALID_FS, err.message())
            })?;
            if parsed <= 0.0 {
                return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_FS));
            }
            FrequencyUnits::Hz(parsed)
        }
    } else {
        FrequencyUnits::NormalizedRadians
    };

    let default_range = if complex_input {
        FrequencyRange::Twosided
    } else {
        FrequencyRange::Onesided
    };
    let mut flags = SpectrogramFlags::default();
    while let Some(value) = rest.get(idx) {
        let Some(keyword) = keyword(value)? else {
            return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_RANGE));
        };
        idx += 1;
        flags
            .select_periodogram(
                &keyword,
                matches!(grid, FrequencyGrid::Explicit { .. }),
                complex_input,
            )
            .map_err(|reason| {
                periodogram_error_with_detail(&PERIODOGRAM_ERROR_INVALID_RANGE, reason)
            })?;
    }

    Ok(PeriodogramOptions {
        window,
        grid,
        frequency_units,
        range: flags.range.unwrap_or(default_range),
        scale: flags.scale,
        reassigned: flags.reassigned,
    })
}

async fn parse_window(value: Value, signal_len: usize) -> BuiltinResult<Vec<f64>> {
    let vector = value_to_complex_vector(BUILTIN_NAME, "window", value)
        .await
        .map_err(|source| periodogram_control_error(&PERIODOGRAM_ERROR_INVALID_WINDOW, source))?;
    if vector.data.len() != signal_len {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
    }
    let mut out = Vec::with_capacity(vector.data.len());
    for value in vector.data {
        if value.im.abs() > EPS || !value.re.is_finite() {
            return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
        }
        out.push(value.re);
    }
    Ok(out)
}

async fn parse_frequency_grid(value: Value) -> BuiltinResult<FrequencyGrid> {
    if is_scalar_numeric(&value) {
        let parsed = parse_nonnegative_integer(BUILTIN_NAME, "nfft", &value).map_err(|err| {
            periodogram_error_with_detail(&PERIODOGRAM_ERROR_INVALID_NFFT, err.message())
        })?;
        if parsed == 0 || parsed > MAX_NFFT {
            return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_NFFT));
        }
        return Ok(FrequencyGrid::Uniform { nfft: parsed });
    }

    let vector = value_to_complex_vector(BUILTIN_NAME, "nfft", value)
        .await
        .map_err(|source| periodogram_control_error(&PERIODOGRAM_ERROR_INVALID_NFFT, source))?;
    if vector.data.is_empty() || vector.data.len() > MAX_NFFT {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_NFFT));
    }
    let mut frequencies = Vec::with_capacity(vector.data.len());
    for value in vector.data {
        if value.im.abs() > EPS || !value.re.is_finite() {
            return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_NFFT));
        }
        frequencies.push(value.re);
    }
    Ok(FrequencyGrid::Explicit { frequencies })
}

fn is_scalar_numeric(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => true,
        Value::Tensor(tensor) => tensor_utils::is_scalar_tensor(tensor),
        Value::ComplexTensor(tensor) => tensor_utils::is_scalar_complex_tensor(tensor),
        Value::LogicalArray(logical) => logical.data.len() == 1,
        _ => false,
    }
}

fn default_nfft(window_len: usize) -> BuiltinResult<usize> {
    let next_pow2 = window_len
        .checked_next_power_of_two()
        .ok_or_else(|| periodogram_error(&PERIODOGRAM_ERROR_INVALID_NFFT))?;
    let nfft = DEFAULT_NFFT_MIN.max(next_pow2);
    if nfft > MAX_NFFT {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_NFFT));
    }
    Ok(nfft)
}

fn compute_periodogram(
    columns: &[Vec<Complex<f64>>],
    options: &PeriodogramOptions,
) -> BuiltinResult<(PeriodogramEvaluation, Option<FrequencyReassignment>)> {
    let window_energy = options.window.iter().map(|v| v * v).sum::<f64>();
    let coherent_gain = options.window.iter().sum::<f64>();
    if window_energy <= 0.0 || !window_energy.is_finite() {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
    }
    let denominator = match options.scale {
        SpectrumScale::Psd => frequency_scale(options.frequency_units) * window_energy,
        SpectrumScale::Power => {
            let gain_sq = coherent_gain * coherent_gain;
            if gain_sq <= EPS || !gain_sq.is_finite() {
                return Err(periodogram_error(&PERIODOGRAM_ERROR_INVALID_WINDOW));
            }
            gain_sq
        }
    };

    let mut planner = FftPlanner::<f64>::new();
    let fft_plan = match &options.grid {
        FrequencyGrid::Uniform { nfft } => Some(planner.plan_fft_forward(*nfft)),
        FrequencyGrid::Explicit { .. } => None,
    };
    let mut bins = Vec::new();
    let mut slope = Vec::new();
    let derivative = options
        .reassigned
        .then(|| super::spectrogram::reassignment_windows(&options.window).1);
    let mut extra = derivative.as_ref().map(|_| FrequencyReassignment {
        original: Vec::new(),
        centers: Vec::new(),
    });
    let mut pxx = Vec::new();
    let mut f = Vec::new();
    for column in columns {
        let transform =
            |window: &[f64], buffer: &mut Vec<Complex<f64>>| match (&options.grid, &fft_plan) {
                (FrequencyGrid::Uniform { nfft }, Some(fft)) => {
                    buffer.resize(*nfft, Complex::default());
                    uniform_transform(column, window, fft, buffer);
                }
                (FrequencyGrid::Explicit { frequencies }, None) => {
                    explicit_transform(
                        column,
                        window,
                        frequencies,
                        options.frequency_units,
                        buffer,
                    );
                }
                _ => unreachable!("FFT plan follows the frequency grid"),
            };
        transform(&options.window, &mut bins);
        let power = bins
            .iter()
            .map(|bin| bin.norm_sqr() / denominator)
            .collect();
        let mut selected = match &options.grid {
            FrequencyGrid::Uniform { nfft } => {
                select_range(power, *nfft, options.frequency_units, options.range)
            }
            FrequencyGrid::Explicit { frequencies } => PeriodogramEvaluation {
                pxx: power,
                f: frequencies.clone(),
                columns: 1,
            },
        };
        if let (Some(window), Some(extra)) = (&derivative, &mut extra) {
            transform(window, &mut slope);
            let shift = match options.grid {
                FrequencyGrid::Uniform { nfft } if options.range == FrequencyRange::Centered => {
                    centered_shift(nfft)
                }
                _ => 0,
            };
            let scale = frequency_scale(options.frequency_units) / std::f64::consts::TAU;
            let grid = &selected.f;
            let low = grid.iter().copied().fold(f64::INFINITY, f64::min);
            let high = grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sorted = grid.windows(2).all(|pair| pair[0] <= pair[1]);
            let mut moved = vec![0.0; grid.len()];
            for (i, &power) in selected.pxx.iter().enumerate() {
                let k = (i + shift) % bins.len();
                extra.original.push(power);
                if bins[k] == Complex::default() {
                    extra.centers.push(f64::NAN);
                    continue;
                }
                // The derivative and original transforms use the same bin,
                // even when the output frequencies have been rotated.
                let center = grid[i] - (slope[k] / bins[k]).im * scale;
                let center = if (low..=high).contains(&center) {
                    center
                } else {
                    grid[i]
                };
                extra.centers.push(center);
                moved[super::spectrogram::nearest(grid, center, sorted)] += power;
            }
            selected.pxx = moved;
        }
        if f.is_empty() {
            f = selected.f;
        }
        pxx.extend(selected.pxx);
    }
    Ok((
        PeriodogramEvaluation {
            pxx,
            f,
            columns: columns.len(),
        },
        extra,
    ))
}

fn uniform_transform(
    column: &[Complex<f64>],
    window: &[f64],
    fft: &std::sync::Arc<dyn rustfft::Fft<f64>>,
    buffer: &mut [Complex<f64>],
) {
    buffer.fill(Complex::new(0.0, 0.0));
    for idx in 0..window.len() {
        let sample = column
            .get(idx)
            .copied()
            .unwrap_or_else(|| Complex::new(0.0, 0.0));
        let slot = idx % buffer.len();
        buffer[slot] += sample * window[idx];
    }
    fft.process(buffer);
}

fn explicit_transform(
    column: &[Complex<f64>],
    window: &[f64],
    frequencies: &[f64],
    frequency_units: FrequencyUnits,
    bins: &mut Vec<Complex<f64>>,
) {
    bins.clear();
    for &frequency in frequencies {
        let omega = angular_frequency(frequency, frequency_units);
        let mut sum = Complex::new(0.0, 0.0);
        for idx in 0..window.len() {
            let sample = column
                .get(idx)
                .copied()
                .unwrap_or_else(|| Complex::new(0.0, 0.0));
            let phase = -omega * idx as f64;
            let twiddle = Complex::new(phase.cos(), phase.sin());
            sum += sample * window[idx] * twiddle;
        }
        bins.push(sum);
    }
}

fn select_range(
    mut power: Vec<f64>,
    nfft: usize,
    frequency_units: FrequencyUnits,
    range: FrequencyRange,
) -> PeriodogramEvaluation {
    let freq_scale = frequency_scale(frequency_units);
    match range {
        FrequencyRange::Twosided => {
            let f = (0..nfft)
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect();
            PeriodogramEvaluation {
                pxx: power,
                f,
                columns: 1,
            }
        }
        FrequencyRange::Centered => {
            let shift = centered_shift(nfft);
            power.rotate_left(shift);
            let offset = centered_frequency_offset(nfft);
            let f = (0..nfft)
                .map(|idx| freq_scale * (idx as isize - offset) as f64 / nfft as f64)
                .collect();
            PeriodogramEvaluation {
                pxx: power,
                f,
                columns: 1,
            }
        }
        FrequencyRange::Onesided => {
            let len = nfft / 2 + 1;
            let even = nfft.is_multiple_of(2);
            let mut pxx = power[..len].to_vec();
            for (idx, value) in pxx.iter_mut().enumerate() {
                let is_dc = idx == 0;
                let is_nyquist = even && idx == len - 1;
                if !is_dc && !is_nyquist {
                    *value *= 2.0;
                }
            }
            let f = (0..len)
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect();
            PeriodogramEvaluation { pxx, f, columns: 1 }
        }
    }
}

fn frequency_scale(units: FrequencyUnits) -> f64 {
    match units {
        FrequencyUnits::NormalizedRadians => 2.0 * std::f64::consts::PI,
        FrequencyUnits::Hz(fs) => fs,
    }
}

fn angular_frequency(frequency: f64, units: FrequencyUnits) -> f64 {
    match units {
        FrequencyUnits::NormalizedRadians => frequency,
        FrequencyUnits::Hz(fs) => 2.0 * std::f64::consts::PI * frequency / fs,
    }
}

fn gpu_range(range: FrequencyRange) -> ProviderSpectralRange {
    match range {
        FrequencyRange::Onesided => ProviderSpectralRange::Onesided,
        FrequencyRange::Twosided => ProviderSpectralRange::Twosided,
        FrequencyRange::Centered => ProviderSpectralRange::Centered,
    }
}

fn frequency_vector(nfft: usize, units: FrequencyUnits, range: FrequencyRange) -> Vec<f64> {
    let freq_scale = frequency_scale(units);
    match range {
        FrequencyRange::Twosided => (0..nfft)
            .map(|idx| freq_scale * idx as f64 / nfft as f64)
            .collect(),
        FrequencyRange::Centered => {
            let offset = centered_frequency_offset(nfft);
            (0..nfft)
                .map(|idx| freq_scale * (idx as isize - offset) as f64 / nfft as f64)
                .collect()
        }
        FrequencyRange::Onesided => {
            let len = nfft / 2 + 1;
            (0..len)
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect()
        }
    }
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Tensor(t) => t.len() == 0,
        Value::ComplexTensor(t) => t.materialize_f64().is_empty(),
        _ => false,
    }
}

fn keyword(value: &Value) -> BuiltinResult<Option<String>> {
    Ok(match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Some(text.trim().to_ascii_lowercase())
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Some(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .trim()
                    .to_ascii_lowercase(),
            )
        }
        Value::CharArray(chars) if chars.rows <= 1 => Some(
            runmat_value::decode_utf16_code_units(chars.data())
                .map_err(|source| {
                    let mut error = periodogram_error(&PERIODOGRAM_ERROR_INVALID_RANGE);
                    error.source = Some(Box::new(source));
                    error
                })?
                .trim()
                .to_ascii_lowercase(),
        ),
        _ => None,
    })
}

#[cfg(feature = "plot-core")]
mod presentation;

#[cfg(test)]
mod tests {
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
            .any(|sig| { sig.outputs.len() == 2 && sig.outputs[1].name == "f" }));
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
                Value::from("onesided"),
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
            Value::Tensor(Tensor::new(data.clone(), vec![8, 2]).unwrap()),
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
        let signal = Value::Tensor(Tensor::new(data, vec![8, 2]).unwrap());
        let args = [
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(8.0),
            Value::from("reassigned"),
        ];
        let Value::OutputList(values) = call(signal.clone(), &args, Some(4)).unwrap() else {
            panic!()
        };
        let Value::Tensor(original) = &values[2] else {
            panic!()
        };
        let Value::Tensor(centers) = &values[3] else {
            panic!()
        };
        assert_eq!(original.materialize_f64(), pxx);
        assert_eq!(centers.shape(), shape.as_slice());
        assert_eq!(centers.materialize_f64()[7], f[2]);
        let (moved, grid) = output_pair(Value::OutputList(values));
        assert_eq!(grid, f);
        assert_eq!(moved, pxx); // Rectangular window has zero derivative.
        assert!(call(signal, &args, Some(5)).is_err());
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
        let Some(provider) = runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider()
            .expect("wgpu provider")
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
        let pxx =
            crate::builtins::common::test_support::gather(values[0].clone()).expect("gather pxx");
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
        let Some(provider) = runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider()
            .expect("wgpu provider")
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

        let gpu = call(Value::GpuTensor(handle.clone()), &args, Some(2))
            .expect("periodogram gpu centered");
        let Value::OutputList(values) = gpu else {
            panic!("expected output list");
        };
        let gpu_pxx =
            crate::builtins::common::test_support::gather(values[0].clone()).expect("gather pxx");
        let gpu_f =
            crate::builtins::common::test_support::gather(values[1].clone()).expect("gather f");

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
}
