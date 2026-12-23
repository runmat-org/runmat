//! MATLAB-compatible spectrogram using a short-time Fourier transform.
use runmat_builtins::{
    BuiltinErrorDescriptor, SPECTROGRAM_ERROR_ARG_COUNT, SPECTROGRAM_ERROR_INTERNAL,
    SPECTROGRAM_ERROR_INVALID_FREQ, SPECTROGRAM_ERROR_INVALID_FS, SPECTROGRAM_ERROR_INVALID_OPTION,
    SPECTROGRAM_ERROR_INVALID_OVERLAP, SPECTROGRAM_ERROR_INVALID_SIGNAL,
    SPECTROGRAM_ERROR_INVALID_WINDOW, SPECTROGRAM_INTEGER_CONTROL_EXTENSION,
    SPECTROGRAM_INTEGER_SIGNAL_EXTENSION,
};

use num_complex::Complex;
use runmat_accelerate_api::{
    ProviderSpectralFrameMode, ProviderSpectralRange, ProviderSpectralRequest,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;
use rustfft::FftPlanner;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::builtins::math::signal::common::{
    centered_frequency_offset, centered_shift, gpu_vector_len, parse_nonnegative_integer,
    parse_scalar_f64, selected_frequency_len, value_to_complex_vector,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "spectrogram";
const DEFAULT_NFFT_MIN: usize = 256;
const MAX_NFFT: usize = 1 << 22;
const EPS: f64 = 1.0e-12;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::signal::spectrogram")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "spectrogram",
    op_kind: GpuOpKind::Custom("stft-spectrogram"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("uniform_spectral_estimate")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Uniform-grid STFT spectrograms frame/window, FFT, select, and power-scale on GPU for resident inputs; unsupported forms fall back to host.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::signal::spectrogram")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "spectrogram",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "spectrogram materialises STFT and spectral estimate matrices and is not fused.",
};

use runmat_builtins::{
    SpectrogramFlags, SpectrogramRange as FrequencyRange, SpectrogramScale as SpectrumScale,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum FrequencyUnits {
    NormalizedRadians,
    Hz(f64),
}

#[derive(Clone, Debug)]
enum FrequencyGrid {
    Uniform { nfft: usize },
    Explicit { frequencies: Vec<f64> },
}

#[derive(Clone, Debug)]
struct SpectrogramOptions {
    window: Vec<f64>,
    n_overlap: usize,
    grid: FrequencyGrid,
    units: FrequencyUnits,
    range: FrequencyRange,
    scale: SpectrumScale,
    reassigned: bool,
    y_axis: bool,
}

#[derive(Clone, Debug)]
struct SpectrogramEvaluation {
    s: Vec<Complex<f64>>,
    f: Vec<f64>,
    t: Vec<f64>,
    ps: Vec<f64>,
    fc: Vec<f64>,
    tc: Vec<f64>,
}

fn spectrogram_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    spectrogram_error_with_message(error.message, error)
}

fn spectrogram_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    spectrogram_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

fn spectrogram_control_error(
    error: &'static BuiltinErrorDescriptor,
    source: RuntimeError,
) -> RuntimeError {
    let mut error = spectrogram_error_with_detail(error, source.message());
    error.source = Some(Box::new(source));
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

fn spectrogram_error_with_message(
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
    name = "spectrogram",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::signal::spectrogram"
)]
async fn spectrogram_builtin(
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
    if !runmat_builtins::SPECTROGRAM_DESCRIPTOR.accepts_input_count(1 + rest.len())
        || crate::output_count::current_output_count().is_some_and(|count| {
            count
                > runmat_builtins::SPECTROGRAM_DESCRIPTOR
                    .output_limit(Some(rest.len() + 1))
                    .unwrap_or(usize::MAX)
        })
    {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_ARG_COUNT));
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&x, BUILTIN_NAME)?;
    for value in rest {
        crate::builtins::common::validation::reject_typed_complex_integer(value, BUILTIN_NAME)?;
    }
    for (value, extension) in std::iter::once((&x, &SPECTROGRAM_INTEGER_SIGNAL_EXTENSION)).chain(
        rest.iter()
            .map(|value| (value, &SPECTROGRAM_INTEGER_CONTROL_EXTENSION)),
    ) {
        if crate::builtins::common::validation::value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)?;
        }
    }
    // MATLAB R2026a spectrogram: with no output arguments it plots the
    // power spectral density in the current figure
    // (https://www.mathworks.com/help/signal/ref/spectrogram.html). A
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
        super::resident_output::owner(handle, || spectrogram_error(&SPECTROGRAM_ERROR_INTERNAL))?;
    }
    let _guards = borrowed
        .iter()
        .map(runmat_accelerate_api::ResidencyRestoreGuard::new)
        .collect::<Vec<_>>();
    crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
        &x,
        &SPECTROGRAM_INTEGER_SIGNAL_EXTENSION,
        BUILTIN_NAME,
        "signal",
    )
    .await?;
    for value in rest {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            value,
            &SPECTROGRAM_INTEGER_CONTROL_EXTENSION,
            BUILTIN_NAME,
            "numeric-control",
        )
        .await?;
    }
    // The plot reads host values; only numerical outputs stay resident.
    let parsed = if let (Value::GpuTensor(handle), false) = (&x, plot_requested) {
        let signal_len = gpu_vector_len(BUILTIN_NAME, "x", handle).map_err(|err| {
            spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_SIGNAL, err.message())
        })?;
        if signal_len == 0 {
            return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_SIGNAL));
        }
        let complex_input = runmat_accelerate_api::handle_storage(handle)
            == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved;
        let options = parse_options(rest, signal_len, complex_input).await?;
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
        if let Some(value) = output_gpu(handle, &options, signal_len, &controls).await? {
            return Ok(value);
        }
        Some(options)
    } else {
        None
    };
    let signal = value_to_complex_vector(BUILTIN_NAME, "x", x)
        .await
        .map_err(|source| spectrogram_control_error(&SPECTROGRAM_ERROR_INVALID_SIGNAL, source))?;
    if signal.data.is_empty() {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_SIGNAL));
    }
    let options = match parsed {
        Some(options) => options,
        None => parse_options(rest, signal.data.len(), signal.is_complex).await?,
    };
    if options.reassigned {
        let runtime = crate::context::legacy::active();
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            BUILTIN_NAME,
            "reassignment requires auxiliary host Fourier transforms",
        )?;
    }
    let eval = compute_spectrogram(&signal.data, &options)?;
    #[cfg(feature = "plot-core")]
    if plot_requested {
        presentation::plot_spectrogram(&eval, &options)?;
        return Ok(Value::output_list(Vec::new()));
    }
    let output = output_eval(eval, options.reassigned, output_precision)?;
    match source {
        Some(source) => super::resident_output::restore_named(
            &source,
            output,
            4,
            BUILTIN_NAME,
            &borrowed.iter().collect::<Vec<_>>(),
        ),
        None => Ok(output),
    }
}

fn output_eval(
    eval: SpectrogramEvaluation,
    reassigned: bool,
    precision: super::common::output_precision::SignalPrecision,
) -> BuiltinResult<Value> {
    let rows = eval.f.len();
    let cols = eval.t.len();
    let s = precision
        .complex(eval.s, vec![rows, cols])
        .map(Value::ComplexTensor)
        .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;
    let f = precision
        .real(eval.f, vec![rows, 1])
        .map(Value::Tensor)
        .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;
    let t = precision
        .real(eval.t, vec![1, cols])
        .map(Value::Tensor)
        .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;
    let ps = precision
        .real(eval.ps, vec![rows, cols])
        .map(Value::Tensor)
        .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;

    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        let mut values = vec![s, f, t, ps];
        if reassigned {
            let fc = precision
                .real(eval.fc, vec![rows, cols])
                .map(Value::Tensor)
                .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;
            let tc = precision
                .real(eval.tc, vec![rows, cols])
                .map(Value::Tensor)
                .map_err(|e| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, e))?;
            values.push(fc);
            values.push(tc);
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count, values,
        ));
    }
    Ok(s)
}

async fn output_gpu(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    options: &SpectrogramOptions,
    signal_len: usize,
    controls: &[&runmat_accelerate_api::GpuTensorHandle],
) -> BuiltinResult<Option<Value>> {
    let FrequencyGrid::Uniform { nfft } = options.grid else {
        return Ok(None);
    };
    if options.reassigned {
        return Ok(None);
    }
    let window_len = options.window.len();
    let step = window_len - options.n_overlap;
    let starts = segment_starts(signal_len, window_len, step);
    let window_energy = options.window.iter().map(|v| v * v).sum::<f64>();
    let coherent_gain = options.window.iter().sum::<f64>();
    if window_energy <= 0.0 || !window_energy.is_finite() {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
    }
    let denominator = match options.scale {
        SpectrumScale::Psd => frequency_scale(options.units) * window_energy,
        SpectrumScale::Power => {
            let gain_sq = coherent_gain * coherent_gain;
            if gain_sq <= EPS || !gain_sq.is_finite() {
                return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
            }
            gain_sq
        }
    };
    let range = gpu_range(options.range);
    let provider =
        super::resident_output::owner(handle, || spectrogram_error(&SPECTROGRAM_ERROR_INTERNAL))?;
    let request = ProviderSpectralRequest {
        input: handle,
        input_len: signal_len,
        input_complex: runmat_accelerate_api::handle_storage(handle)
            == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
        window: &options.window,
        nfft,
        frame_count: starts.len(),
        frame_mode: ProviderSpectralFrameMode::Sliding { hop: step },
        range,
        denominator,
    };
    let estimate = match runmat_accelerate_api::uniform_spectral_estimate(request.clone()).await {
        Ok(estimate) => estimate,
        Err(error) if error.is_unsupported() => return Ok(None),
        Err(error) => {
            return Err(crate::runtime_error::with_provider_execution_source(
                spectrogram_error_with_detail(
                    &SPECTROGRAM_ERROR_INTERNAL,
                    format!("provider spectral estimate failed: {error}"),
                ),
                error,
            ))
        }
    };
    let output_error = || {
        spectrogram_error_with_detail(
            &SPECTROGRAM_ERROR_INTERNAL,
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
    let f_values = frequency_vector(nfft, options.units, options.range);
    let t_values = starts
        .iter()
        .map(|&start| segment_time(start, window_len, options.units))
        .collect::<Vec<_>>();
    let f_shape = [estimate.rows, 1usize];
    let t_shape = [1usize, estimate.cols];
    let f = context.coordinate(
        f_values,
        f_shape.to_vec(),
        &[&estimate.s, &estimate.ps],
        BUILTIN_NAME,
        output_error,
    )?;
    let mut siblings = vec![&estimate.s, &estimate.ps];
    if let Value::GpuTensor(handle) = &f {
        siblings.push(handle);
    }
    let t = context.coordinate(
        t_values,
        t_shape.to_vec(),
        &siblings,
        BUILTIN_NAME,
        output_error,
    )?;
    let s = crate::builtins::common::gpu_helpers::resident_gpu_value(estimate.s)?;
    let ps = crate::builtins::common::gpu_helpers::resident_gpu_value(estimate.ps)?;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Some(Value::output_list(Vec::new())));
        }
        return Ok(Some(crate::output_count::output_list_with_padding(
            out_count,
            vec![s, f, t, ps],
        )));
    }
    Ok(Some(s))
}

async fn parse_options(
    rest: crate::call::FunctionArgumentView<'_>,
    signal_len: usize,
    complex_input: bool,
) -> BuiltinResult<SpectrogramOptions> {
    let mut idx = 0usize;
    let window = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            default_window(signal_len)
        } else if keyword(value)?.is_some() {
            default_window(signal_len)
        } else {
            idx += 1;
            parse_window(value.clone()).await?
        }
    } else {
        default_window(signal_len)
    };
    let window_len = window.len();

    let n_overlap = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            window_len / 2
        } else if keyword(value)?.is_some() {
            window_len / 2
        } else {
            idx += 1;
            let parsed =
                parse_nonnegative_integer(BUILTIN_NAME, "nOverlap", value).map_err(|err| {
                    spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_OVERLAP, err.message())
                })?;
            if parsed >= window_len {
                return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_OVERLAP));
            }
            parsed
        }
    } else {
        window_len / 2
    };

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

    let units = if let Some(value) = rest.get(idx) {
        if is_empty(value) {
            idx += 1;
            FrequencyUnits::Hz(1.0)
        } else if keyword(value)?.is_some() {
            FrequencyUnits::NormalizedRadians
        } else {
            idx += 1;
            let parsed = parse_scalar_f64(BUILTIN_NAME, "Fs", value).map_err(|err| {
                spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_FS, err.message())
            })?;
            if parsed <= 0.0 {
                return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FS));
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
        let flag =
            keyword(value)?.ok_or_else(|| spectrogram_error(&SPECTROGRAM_ERROR_INVALID_OPTION))?;
        flags
            .select(
                &flag,
                matches!(grid, FrequencyGrid::Explicit { .. }),
                complex_input,
            )
            .map_err(|detail| {
                spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_OPTION, detail)
            })?;
        idx += 1;
    }
    Ok(SpectrogramOptions {
        window,
        n_overlap,
        grid,
        units,
        range: flags.range.unwrap_or(default_range),
        scale: flags.scale,
        reassigned: flags.reassigned,
        y_axis: flags.y_axis,
    })
}

async fn parse_window(value: Value) -> BuiltinResult<Vec<f64>> {
    if is_scalar_numeric(&value) {
        let len = parse_nonnegative_integer(BUILTIN_NAME, "win", &value).map_err(|err| {
            spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_WINDOW, err.message())
        })?;
        if len == 0 {
            return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
        }
        return Ok(hamming_window(len));
    }
    let vector = value_to_complex_vector(BUILTIN_NAME, "win", value)
        .await
        .map_err(|source| spectrogram_control_error(&SPECTROGRAM_ERROR_INVALID_WINDOW, source))?;
    if vector.data.is_empty() {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
    }
    let mut out = Vec::with_capacity(vector.data.len());
    for value in vector.data {
        if value.im.abs() > EPS || !value.re.is_finite() {
            return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
        }
        out.push(value.re);
    }
    Ok(out)
}

async fn parse_frequency_grid(value: Value) -> BuiltinResult<FrequencyGrid> {
    if is_scalar_numeric(&value) {
        let parsed =
            parse_nonnegative_integer(BUILTIN_NAME, "freqSpec", &value).map_err(|err| {
                spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INVALID_FREQ, err.message())
            })?;
        if parsed == 0 || parsed > MAX_NFFT {
            return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FREQ));
        }
        return Ok(FrequencyGrid::Uniform { nfft: parsed });
    }
    let vector = value_to_complex_vector(BUILTIN_NAME, "freqSpec", value)
        .await
        .map_err(|source| spectrogram_control_error(&SPECTROGRAM_ERROR_INVALID_FREQ, source))?;
    if vector.data.len() < 2 || vector.data.len() > MAX_NFFT {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FREQ));
    }
    let mut frequencies = Vec::with_capacity(vector.data.len());
    for value in vector.data {
        if value.im.abs() > EPS || !value.re.is_finite() {
            return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FREQ));
        }
        frequencies.push(value.re);
    }
    Ok(FrequencyGrid::Explicit { frequencies })
}

fn is_scalar_numeric(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => true,
        Value::Tensor(value) => tensor::is_scalar_tensor(value),
        Value::ComplexTensor(value) => tensor::is_scalar_complex_tensor(value),
        Value::LogicalArray(logical) => logical.data.len() == 1,
        _ => false,
    }
}

fn compute_spectrogram(
    signal: &[Complex<f64>],
    options: &SpectrogramOptions,
) -> BuiltinResult<SpectrogramEvaluation> {
    let window_len = options.window.len();
    let step = window_len - options.n_overlap;
    let starts = segment_starts(signal.len(), window_len, step);
    let window_energy = options.window.iter().map(|v| v * v).sum::<f64>();
    let coherent_gain = options.window.iter().sum::<f64>();
    if window_energy <= 0.0 || !window_energy.is_finite() {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
    }
    let denominator = match options.scale {
        SpectrumScale::Psd => frequency_scale(options.units) * window_energy,
        SpectrumScale::Power => {
            let gain_sq = coherent_gain * coherent_gain;
            if gain_sq <= EPS || !gain_sq.is_finite() {
                return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_WINDOW));
            }
            gain_sq
        }
    };

    let mut planner = FftPlanner::<f64>::new();
    let mut fft_plan = match &options.grid {
        FrequencyGrid::Uniform { nfft } => Some((
            planner.plan_fft_forward(*nfft),
            vec![Complex::new(0.0, 0.0); *nfft],
        )),
        FrequencyGrid::Explicit { .. } => None,
    };

    let mut s = Vec::new();
    let mut ps = Vec::new();
    let mut f = Vec::new();
    let mut t = Vec::with_capacity(starts.len());
    let mut fc = Vec::new();
    let mut tc = Vec::new();
    let rate = frequency_scale(options.units);
    let auxiliary = options
        .reassigned
        .then(|| reassignment_windows(&options.window));

    for &start in &starts {
        let mut transform = |window: &[f64]| match (&options.grid, &mut fft_plan) {
            (FrequencyGrid::Uniform { nfft }, Some((fft, buffer))) => {
                let full = segment_fft(signal, window, start, *nfft, fft, buffer);
                select_range(full, *nfft, options.units, options.range)
            }
            (FrequencyGrid::Explicit { frequencies }, None) => {
                explicit_frequency_stft(signal, window, start, frequencies, options.units)
            }
            _ => unreachable!("FFT plan follows the frequency grid"),
        };
        let selected = transform(&options.window);
        if f.is_empty() {
            f = selected.f;
        }
        ps.extend(selected_power(
            &selected.s,
            denominator,
            selected.double_one_sided,
            selected.has_nyquist,
        ));
        if let Some((weighted, derivative)) = &auxiliary {
            let moment = transform(weighted);
            let slope = transform(derivative);
            for (i, &bin) in selected.s.iter().enumerate() {
                if bin == Complex::default() {
                    fc.push(f64::NAN);
                    tc.push(f64::NAN);
                } else {
                    // The phase gradients are ratios of STFTs on the same grid.
                    fc.push(f[i] - (slope.s[i] / bin).im * rate / std::f64::consts::TAU);
                    tc.push((start as f64 + (moment.s[i] / bin).re) / rate);
                }
            }
        }
        s.extend(selected.s);
        t.push(segment_time(start, window_len, options.units));
    }
    if options.reassigned {
        let mut moved = vec![0.0; ps.len()];
        let low = f.iter().copied().fold(f64::INFINITY, f64::min);
        let high = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sorted = f.windows(2).all(|pair| pair[0] <= pair[1]);
        for (i, &power) in ps.iter().enumerate() {
            if s[i] == Complex::default() {
                continue;
            }
            if !(low..=high).contains(&fc[i]) {
                fc[i] = f[i % f.len()];
            }
            if !(t[0]..=t[t.len() - 1]).contains(&tc[i]) {
                tc[i] = t[i / f.len()];
            }
            let row = nearest(&f, fc[i], sorted);
            let col = nearest(&t, tc[i], true);
            moved[row + col * f.len()] += power;
        }
        ps = moved;
    }
    Ok(SpectrogramEvaluation {
        s,
        f,
        t,
        ps,
        fc,
        tc,
    })
}

#[derive(Clone, Debug)]
struct SelectedStft {
    s: Vec<Complex<f64>>,
    f: Vec<f64>,
    double_one_sided: bool,
    has_nyquist: bool,
}

fn segment_fft(
    signal: &[Complex<f64>],
    window: &[f64],
    start: usize,
    nfft: usize,
    fft: &std::sync::Arc<dyn rustfft::Fft<f64>>,
    buffer: &mut [Complex<f64>],
) -> Vec<Complex<f64>> {
    buffer.fill(Complex::new(0.0, 0.0));
    let copy_len = window.len().min(nfft);
    for idx in 0..copy_len {
        let sample = signal
            .get(start + idx)
            .copied()
            .unwrap_or_else(|| Complex::new(0.0, 0.0));
        buffer[idx] = sample * window[idx];
    }
    fft.process(buffer);
    buffer.to_vec()
}

fn explicit_frequency_stft(
    signal: &[Complex<f64>],
    window: &[f64],
    start: usize,
    frequencies: &[f64],
    units: FrequencyUnits,
) -> SelectedStft {
    let mut s = Vec::with_capacity(frequencies.len());
    for &frequency in frequencies {
        let omega = angular_frequency(frequency, units);
        let mut sum = Complex::new(0.0, 0.0);
        for idx in 0..window.len() {
            let sample = signal
                .get(start + idx)
                .copied()
                .unwrap_or_else(|| Complex::new(0.0, 0.0));
            let phase = -omega * idx as f64;
            let twiddle = Complex::new(phase.cos(), phase.sin());
            sum += sample * window[idx] * twiddle;
        }
        s.push(sum);
    }
    SelectedStft {
        s,
        f: frequencies.to_vec(),
        double_one_sided: false,
        has_nyquist: false,
    }
}

fn select_range(
    mut full: Vec<Complex<f64>>,
    nfft: usize,
    units: FrequencyUnits,
    range: FrequencyRange,
) -> SelectedStft {
    let freq_scale = frequency_scale(units);
    match range {
        FrequencyRange::Twosided => {
            let f = (0..nfft)
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect();
            SelectedStft {
                s: full,
                f,
                double_one_sided: false,
                has_nyquist: false,
            }
        }
        FrequencyRange::Centered => {
            let shift = centered_shift(nfft);
            full.rotate_left(shift);
            let offset = centered_frequency_offset(nfft);
            let f = (0..nfft)
                .map(|idx| freq_scale * (idx as isize - offset) as f64 / nfft as f64)
                .collect();
            SelectedStft {
                s: full,
                f,
                double_one_sided: false,
                has_nyquist: false,
            }
        }
        FrequencyRange::Onesided => {
            let len = nfft / 2 + 1;
            let f = (0..len)
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect();
            SelectedStft {
                s: full[..len].to_vec(),
                f,
                double_one_sided: true,
                has_nyquist: nfft.is_multiple_of(2),
            }
        }
    }
}

fn selected_power(
    s: &[Complex<f64>],
    denominator: f64,
    double_one_sided: bool,
    has_nyquist: bool,
) -> Vec<f64> {
    let mut out = s
        .iter()
        .map(|value| value.norm_sqr() / denominator)
        .collect::<Vec<_>>();
    if double_one_sided {
        for (idx, value) in out.iter_mut().enumerate() {
            let is_dc = idx == 0;
            let is_nyquist = has_nyquist && idx == s.len() - 1;
            if !is_dc && !is_nyquist {
                *value *= 2.0;
            }
        }
    }
    out
}

fn segment_starts(signal_len: usize, window_len: usize, step: usize) -> Vec<usize> {
    if signal_len <= window_len {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut start = 0usize;
    while start + window_len <= signal_len {
        starts.push(start);
        start += step;
    }
    if starts.is_empty() {
        starts.push(0);
    }
    starts
}

fn segment_time(start: usize, window_len: usize, units: FrequencyUnits) -> f64 {
    match units {
        FrequencyUnits::NormalizedRadians => {
            (start as f64 + window_len as f64 / 2.0) / (2.0 * std::f64::consts::PI)
        }
        FrequencyUnits::Hz(fs) => (start as f64 + window_len as f64 / 2.0) / fs,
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
            (0..selected_frequency_len(nfft, ProviderSpectralRange::Onesided))
                .map(|idx| freq_scale * idx as f64 / nfft as f64)
                .collect()
        }
    }
}

pub(super) fn nearest(grid: &[f64], target: f64, sorted: bool) -> usize {
    if !sorted {
        return (0..grid.len())
            .min_by(|&a, &b| {
                (grid[a] - target)
                    .abs()
                    .total_cmp(&(grid[b] - target).abs())
            })
            .expect("nonempty frequency axis");
    }
    let upper = grid.partition_point(|&x| x < target);
    if upper == 0 {
        0
    } else if upper == grid.len() || target - grid[upper - 1] <= grid[upper] - target {
        upper - 1
    } else {
        upper
    }
}

/// Differentiate the periodic interpolant of the window in samples.
/// The Nyquist term has zero real derivative at integer samples.
pub(super) fn reassignment_windows(window: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = window.len();
    let weighted = window
        .iter()
        .enumerate()
        .map(|(i, &w)| i as f64 * w)
        .collect();
    let mut spectrum: Vec<_> = window.iter().copied().map(Complex::from).collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut spectrum);
    for (k, bin) in spectrum.iter_mut().enumerate() {
        let signed = if k * 2 == n {
            0.0
        } else if k * 2 < n {
            k as f64
        } else {
            k as f64 - n as f64
        };
        *bin *= Complex::new(0.0, std::f64::consts::TAU * signed / n as f64);
    }
    planner.plan_fft_inverse(n).process(&mut spectrum);
    (
        weighted,
        spectrum.into_iter().map(|x| x.re / n as f64).collect(),
    )
}

fn default_window(signal_len: usize) -> Vec<f64> {
    let len = if signal_len <= 1 {
        1
    } else {
        ((2 * signal_len) / 9).max(1)
    };
    hamming_window(len)
}

fn default_nfft(window_len: usize) -> BuiltinResult<usize> {
    let next_pow2 = window_len
        .checked_next_power_of_two()
        .ok_or_else(|| spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FREQ))?;
    let nfft = DEFAULT_NFFT_MIN.max(next_pow2);
    if nfft > MAX_NFFT {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INVALID_FREQ));
    }
    Ok(nfft)
}

fn hamming_window(len: usize) -> Vec<f64> {
    if len == 1 {
        return vec![1.0];
    }
    (0..len)
        .map(|idx| {
            let phase = 2.0 * std::f64::consts::PI * idx as f64 / (len - 1) as f64;
            0.54 - 0.46 * phase.cos()
        })
        .collect()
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
                    let mut error = spectrogram_error(&SPECTROGRAM_ERROR_INVALID_OPTION);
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
    fn output_publication_rounds_once_including_reassignment_coordinates() {
        let boundary = 1.0 + 3.0 * 2.0f64.powi(-25);
        assert_ne!(boundary, (boundary as f32) as f64);
        for precision in [
            super::super::common::output_precision::SignalPrecision::Single,
            super::super::common::output_precision::SignalPrecision::Double,
        ] {
            let _outputs =
                crate::output_count::push_output_count(Some(6)).expect("output-count scope");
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
            let single =
                precision == super::super::common::output_precision::SignalPrecision::Single;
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
        let scalar =
            Tensor::new_integer(IntegerStorage::I16(vec![16]), vec![1, 1]).expect("scalar");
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
        let Some(provider) = runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider()
            .expect("wgpu provider")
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
        let ps =
            crate::builtins::common::test_support::gather(values[3].clone()).expect("gather ps");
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
    fn reassignment_localizes_an_impulse_and_conserves_power() {
        let x =
            Value::Tensor(Tensor::new(vec![0., 0., 0., 1., 0., 0., 0., 0.], vec![1, 8]).unwrap());
        let controls = [
            Value::Num(4.),
            Value::Num(2.),
            Value::Num(4.),
            Value::Num(8.),
            Value::from("reassigned"),
        ];
        let plain = output_list(call(x.clone(), &controls[..4], Some(4)).unwrap());
        let moved = output_list(call(x, &controls, Some(6)).unwrap());
        let real = |v: &Value| match v {
            Value::Tensor(t) => t.materialize_f64().to_vec(),
            _ => panic!("real tensor expected"),
        };
        let original = real(&plain[3]);
        let power = real(&moved[3]);
        assert!(original[3] > 0.0);
        assert!((original.iter().sum::<f64>() - power.iter().sum::<f64>()).abs() < 1e-12);
        let centers = real(&moved[5]);
        assert!(centers[..6].iter().all(|&t| (t - 3. / 8.).abs() < 1e-12));
        assert!(centers[6..].iter().all(|t| t.is_nan()));
        let window: Vec<_> = (0..8)
            .map(|k| 0.5 - 0.5 * (k as f64 * std::f64::consts::TAU / 8.).cos())
            .collect();
        let tone: Vec<_> = (0..8)
            .map(|k| Complex::from_polar(1., k as f64 * std::f64::consts::TAU / 4.))
            .collect();
        let eval = compute_spectrogram(
            &tone,
            &SpectrogramOptions {
                window,
                n_overlap: 0,
                grid: FrequencyGrid::Uniform { nfft: 8 },
                units: FrequencyUnits::Hz(8.),
                range: FrequencyRange::Twosided,
                scale: SpectrumScale::Power,
                reassigned: true,
                y_axis: false,
            },
        )
        .unwrap();
        assert!(eval.fc[1..4].iter().all(|&f| (f - 2.).abs() < 1e-12));
        assert!((eval.ps[2] - 1.5).abs() < 1e-12);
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
}
