use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{QUIVER_ERROR_INTERNAL, QUIVER_ERROR_INVALID_ARGUMENT};
use runmat_macros::runtime_builtin;
use runmat_plot::gpu::axis::{AxisData, OwnedAxisData};
use runmat_plot::plots::NumericPlotData;
use runmat_plot::plots::QuiverPlot;
use runmat_value::{Tensor, Value};
use std::cell::RefCell;
use std::rc::Rc;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use super::op_common::line_inputs::NumericInput;
use super::plotting_error;
use super::state::{render_active_plot, PlotRenderOptions};
use super::style::{parse_line_style_args, value_as_f64, LineStyleParseOptions};
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "quiver";

type QuiverArgs = (
    super::op_common::AxesTarget,
    QuiverCoordinateInput,
    QuiverCoordinateInput,
    Value,
    Value,
    crate::call::BuiltinArguments,
);
type QuiverComponents = (
    NumericPlotData,
    NumericPlotData,
    NumericPlotData,
    NumericPlotData,
);

fn quiver_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_quiver_invalid_argument(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = quiver_error_with_detail(&QUIVER_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_quiver_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = quiver_error_with_detail(&QUIVER_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::quiver")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "quiver",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::InheritInputs,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "quiver is a plotting sink; GPU inputs may remain on device when a shared WGPU context is installed.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::quiver")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "quiver",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "quiver performs rendering and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "quiver",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::quiver"
)]
pub async fn quiver_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "quiver: expected at most one output",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "quiver")?;
    let _arguments = args.fork();
    work.finish(quiver_impl(args, &work).await)
}

async fn quiver_impl(
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    let (target_axes, x, y, u, v, rest) =
        parse_quiver_args(args).map_err(map_quiver_invalid_argument)?;
    let parsed = parse_quiver_style_args(rest.view()).map_err(map_quiver_invalid_argument)?;
    let mut x_in = Some(x);
    let mut y_in = Some(y);
    let mut u_in =
        Some(NumericInput::from_value(u, BUILTIN_NAME).map_err(map_quiver_invalid_argument)?);
    let mut v_in =
        Some(NumericInput::from_value(v, BUILTIN_NAME).map_err(map_quiver_invalid_argument)?);
    let plot = async move {
        if let (Some(u_gpu), Some(v_gpu)) = (
            u_in.as_ref().and_then(NumericInput::gpu_handle),
            v_in.as_ref().and_then(NumericInput::gpu_handle),
        ) {
            if let Some(plot) = build_quiver_gpu_plot(
                x_in.as_ref().expect("x available"),
                y_in.as_ref().expect("y available"),
                u_gpu,
                v_gpu,
                &parsed,
                parsed.label.as_deref().unwrap_or("Data"),
            )
            .await?
            {
                return Ok(plot);
            }
        }
        let x_tensor = x_in
            .take()
            .expect("x consumed")
            .into_tensor_async(BUILTIN_NAME)
            .await
            .map_err(map_quiver_invalid_argument)?;
        let y_tensor = y_in
            .take()
            .expect("y consumed")
            .into_tensor_async(BUILTIN_NAME)
            .await
            .map_err(map_quiver_invalid_argument)?;
        let u_tensor = u_in
            .take()
            .expect("u consumed")
            .into_tensor_async(BUILTIN_NAME)
            .await
            .map_err(map_quiver_invalid_argument)?;
        let v_tensor = v_in
            .take()
            .expect("v consumed")
            .into_tensor_async(BUILTIN_NAME)
            .await
            .map_err(map_quiver_invalid_argument)?;
        let (x_vals, y_vals, u_vals, v_vals) =
            materialize_quiver_components(x_tensor, y_tensor, u_tensor, v_tensor, BUILTIN_NAME)
                .map_err(map_quiver_invalid_argument)?;
        let label = parsed.label.clone().unwrap_or_else(|| "Data".into());
        let mut plot = QuiverPlot::from_numeric_data(x_vals, y_vals, u_vals, v_vals)
            .map_err(|e| plotting_error(BUILTIN_NAME, format!("quiver: {e}")))?
            .with_style(
                parsed.color,
                parsed.line_width,
                parsed.scale,
                parsed.head_size,
            )
            .with_label(label);
        if let Some(visible) = parsed.visible {
            plot.set_visible(visible);
        }
        Ok::<_, crate::RuntimeError>(plot)
    }
    .await?;
    let opts = PlotRenderOptions::default();
    let plot_index_out = Rc::new(RefCell::new(None));
    let plot_index_slot = Rc::clone(&plot_index_out);
    work.check()?;
    super::op_common::apply_axes_target(target_axes, BUILTIN_NAME)?;
    let figure_handle = crate::builtins::plotting::current_figure_handle();
    let mut prepared = Some(plot);
    work.check()?;
    let render_result = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        let axes = target_axes.map_or(axes, |(_, index)| index);
        let plot_index = figure
            .add_quiver_plot_on_axes(prepared.take().expect("quiver plot consumed once"), axes);
        *plot_index_slot.borrow_mut() = Some((axes, plot_index));
        Ok(())
    });
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle =
        crate::builtins::plotting::state::register_quiver_handle(figure_handle, axes, plot_index);
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(map_quiver_internal(err));
    }
    Ok(handle)
}

async fn build_quiver_gpu_plot(
    x: &QuiverCoordinateInput,
    y: &QuiverCoordinateInput,
    u: &runmat_accelerate_api::GpuTensorHandle,
    v: &runmat_accelerate_api::GpuTensorHandle,
    parsed: &ParsedQuiverStyle,
    label: &str,
) -> crate::BuiltinResult<Option<QuiverPlot>> {
    let count = super::gpu_helpers::GpuBufferExports::element_count(u, BUILTIN_NAME)?;
    if count == 0 {
        return Err(plotting_error(
            BUILTIN_NAME,
            "quiver: GPU U/V inputs must be non-empty",
        ));
    }
    if super::gpu_helpers::GpuBufferExports::element_count(v, BUILTIN_NAME)? != count {
        return Err(plotting_error(
            BUILTIN_NAME,
            "quiver: U and V GPU inputs must match",
        ));
    }
    let rows = u.shape().first().copied().unwrap_or(count).max(1);
    let cols = u.shape().get(1).copied().unwrap_or(1).max(1);
    let count_u32 = u32::try_from(count).map_err(|_| {
        plotting_error(BUILTIN_NAME, "quiver: vector count exceeds supported range")
    })?;
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| plotting_error(BUILTIN_NAME, "quiver: row count exceeds supported range"))?;
    let cols_u32 = u32::try_from(cols).map_err(|_| {
        plotting_error(BUILTIN_NAME, "quiver: column count exceeds supported range")
    })?;
    count.checked_mul(6).ok_or_else(|| {
        plotting_error(BUILTIN_NAME, "quiver: vertex count exceeds supported range")
    })?;
    let coordinate_count = |coordinate: &QuiverCoordinateInput| match coordinate {
        QuiverCoordinateInput::Explicit(NumericInput::Gpu(input)) => {
            super::gpu_helpers::GpuBufferExports::element_count(input, BUILTIN_NAME)
        }
        QuiverCoordinateInput::Explicit(NumericInput::Host(input)) => {
            Ok(tensor_utils::tensor_element_len(input))
        }
        QuiverCoordinateInput::ImplicitX { cols, .. } => Ok(*cols),
        QuiverCoordinateInput::ImplicitY { rows, .. } => Ok(*rows),
    };
    let x_len = coordinate_count(x)?;
    let y_len = coordinate_count(y)?;
    if !((x_len == count && y_len == count) || (x_len == cols && y_len == rows)) {
        return Err(plotting_error(
            BUILTIN_NAME,
            "quiver: GPU X/Y inputs must match U/V as full coordinates or meshgrid vectors",
        ));
    }
    if x_len == cols && y_len == rows && rows.checked_mul(cols) != Some(count) {
        return Err(plotting_error(
            BUILTIN_NAME,
            "quiver: meshgrid GPU metadata does not match U/V element count",
        ));
    }
    let precision = runmat_accelerate_api::handle_precision(u);
    if runmat_accelerate_api::handle_precision(v) != precision
        || [x, y].iter().any(|coordinate| match coordinate {
            QuiverCoordinateInput::Explicit(NumericInput::Gpu(input)) => {
                runmat_accelerate_api::handle_precision(input) != precision
            }
            _ => false,
        })
    {
        return Ok(None);
    }
    let mut inputs = vec![u, v];
    for coordinate in [x, y] {
        if let QuiverCoordinateInput::Explicit(NumericInput::Gpu(handle)) = coordinate {
            inputs.push(handle);
        }
    }
    let Some((context, mut gpu_exports)) =
        super::gpu_helpers::GpuBufferExports::prepare(&inputs, BUILTIN_NAME)?
    else {
        return Ok(None);
    };
    let result = async {
        let (Some(u_ref), Some(v_ref)) = (
            gpu_exports.export(u, BUILTIN_NAME)?,
            gpu_exports.export(v, BUILTIN_NAME)?,
        ) else {
            return Err(super::plotting_error(
                BUILTIN_NAME,
                "quiver: admitted physical buffers became unavailable",
            ));
        };
        for coordinate in [x, y] {
            if let QuiverCoordinateInput::Explicit(NumericInput::Gpu(handle)) = coordinate {
                if !gpu_exports
                    .export(handle, BUILTIN_NAME)?
                    .is_some_and(|exported| exported.precision == u_ref.precision)
                {
                    return Err(super::plotting_error(
                        BUILTIN_NAME,
                        "quiver: admitted physical buffers became unavailable",
                    ));
                }
            }
        }
        if u_ref.precision != v_ref.precision {
            return Err(super::plotting_error(
                BUILTIN_NAME,
                "quiver: admitted physical buffers became unavailable",
            ));
        }
        if u_ref.len != v_ref.len {
            return Err(plotting_error(
                BUILTIN_NAME,
                "quiver: U and V GPU inputs must match",
            ));
        }
        let scalar = runmat_plot::gpu::ScalarType::from_is_f64(
            u_ref.precision == runmat_accelerate_api::ProviderPrecision::F64,
        );
        let x_axis = quiver_axis_source(x, u_ref.precision, "X", &mut gpu_exports)?;
        let y_axis = quiver_axis_source(y, u_ref.precision, "Y", &mut gpu_exports)?;
        let rows = u_ref.shape.first().copied().unwrap_or(u_ref.len).max(1);
        let cols = u_ref.shape.get(1).copied().unwrap_or(1).max(1);
        let count = u_ref.len;
        if count == 0 {
            return Err(plotting_error(
                BUILTIN_NAME,
                "quiver: GPU U/V inputs must be non-empty",
            ));
        }
        let x_len = x_axis.len();
        let y_len = y_axis.len();
        let xy_mode = if x_len == count && y_len == count {
            0u32
        } else if x_len == cols && y_len == rows {
            1u32
        } else {
            return Err(plotting_error(
                BUILTIN_NAME,
                "quiver: GPU X/Y inputs must match U/V as full coordinates or meshgrid vectors",
            ));
        };
        if xy_mode == 1 && rows.checked_mul(cols) != Some(count) {
            return Err(plotting_error(
                BUILTIN_NAME,
                "quiver: meshgrid GPU metadata does not match U/V element count",
            ));
        }
        let mut protected = gpu_exports.protected_handles();
        protected.extend([u, v]);
        for axis in [&x_axis, &y_axis] {
            if let QuiverAxisSource::Gpu { handle, .. } = axis {
                protected.push(handle);
            }
        }
        let (min_x, max_x) = x_axis.bounds(BUILTIN_NAME, &protected).await?;
        let mut completed_bounds = matches!(&x_axis, QuiverAxisSource::Gpu { .. });
        let (min_y, max_y) = y_axis
            .bounds(BUILTIN_NAME, &protected)
            .await
            .map_err(|error| {
                super::gpu_helpers::preparation_failure(error, BUILTIN_NAME, completed_bounds)
            })?;
        completed_bounds |= matches!(&y_axis, QuiverAxisSource::Gpu { .. });
        let (min_u, max_u) =
            super::gpu_helpers::axis_bounds_protecting(u, &protected, BUILTIN_NAME)
                .await
                .map_err(|error| {
                    super::gpu_helpers::preparation_failure(error, BUILTIN_NAME, completed_bounds)
                })?;
        let (min_v, max_v) =
            super::gpu_helpers::axis_bounds_protecting(v, &protected, BUILTIN_NAME)
                .await
                .map_err(|error| {
                    super::gpu_helpers::preparation_after_effect(error, BUILTIN_NAME)
                })?;
        drop(protected);
        gpu_exports.record_completed_effect();
        let bounds = runmat_plot::core::BoundingBox::new(
            glam::Vec3::new(
                min_x + min_u.min(0.0) * parsed.scale,
                min_y + min_v.min(0.0) * parsed.scale,
                0.0,
            ),
            glam::Vec3::new(
                max_x + max_u.max(0.0) * parsed.scale,
                max_y + max_v.max(0.0) * parsed.scale,
                0.0,
            ),
        );
        let inputs = runmat_plot::gpu::quiver::QuiverGpuInputs {
            x_data: x_axis.axis_data(),
            y_data: y_axis.axis_data(),
            u_buffer: u_ref.clone().into(),
            v_buffer: v_ref.clone().into(),
            count: count_u32,
            rows: rows_u32,
            cols: cols_u32,
            xy_mode,
            scalar,
        };
        let gpu_source = runmat_plot::plots::QuiverGpuSource {
            x_data: OwnedAxisData::from_axis(&inputs.x_data),
            y_data: OwnedAxisData::from_axis(&inputs.y_data),
            u_buffer: inputs.u_buffer.clone(),
            v_buffer: inputs.v_buffer.clone(),
            count,
            rows,
            cols,
            xy_mode,
            scalar,
        };
        let gpu_vertices = context
            .access
            .with_shared(|emission| {
                runmat_plot::gpu::quiver::pack_vertices(
                    emission,
                    &inputs,
                    &runmat_plot::gpu::quiver::QuiverGpuParams {
                        color: parsed.color,
                        scale: parsed.scale,
                        head_size: parsed.head_size,
                    },
                )
            })
            .map_err(|source| {
                super::plotting_error_with_source(
                    BUILTIN_NAME,
                    format!("{}: GPU emission unavailable: {source}", BUILTIN_NAME),
                    source,
                )
            })?
            .map_err(|e| {
                plotting_error(
                    BUILTIN_NAME,
                    format!("quiver: failed to build GPU vertices: {e}"),
                )
            })?;
        let mut plot = QuiverPlot::from_gpu_buffer(
            parsed.color,
            parsed.line_width,
            parsed.scale,
            parsed.head_size,
            gpu_vertices,
            count * 6,
            bounds,
        )
        .with_gpu_source(gpu_source)
        .with_label(label);
        plot.x = Vec::new();
        plot.y = Vec::new();
        plot.u = Vec::new();
        plot.v = Vec::new();
        if let Some(visible) = parsed.visible {
            plot.set_visible(visible);
        }
        Ok(Some(plot))
    }
    .await;
    gpu_exports.complete(result, BUILTIN_NAME)
}

enum QuiverAxisSource {
    HostF32(Vec<f32>),
    HostF64(Vec<f64>),
    Gpu {
        handle: runmat_accelerate_api::GpuTensorHandle,
        data: OwnedAxisData,
        len: usize,
    },
}

enum QuiverCoordinateInput {
    Explicit(NumericInput),
    ImplicitX { rows: usize, cols: usize },
    ImplicitY { rows: usize, cols: usize },
}

impl QuiverCoordinateInput {
    async fn into_tensor_async(self, builtin: &'static str) -> crate::BuiltinResult<Tensor> {
        match self {
            Self::Explicit(input) => input.into_tensor_async(builtin).await,
            Self::ImplicitX { rows, cols } => implicit_quiver_grid_tensor(rows, cols, true),
            Self::ImplicitY { rows, cols } => implicit_quiver_grid_tensor(rows, cols, false),
        }
    }
}

impl QuiverAxisSource {
    fn len(&self) -> usize {
        match self {
            Self::HostF32(values) => values.len(),
            Self::HostF64(values) => values.len(),
            Self::Gpu { len, .. } => *len,
        }
    }

    fn axis_data(&self) -> AxisData<'_> {
        match self {
            Self::HostF32(values) => AxisData::F32(values),
            Self::HostF64(values) => AxisData::F64(values),
            Self::Gpu {
                data: OwnedAxisData::Buffer(buffer),
                ..
            } => AxisData::Buffer(buffer.clone()),
            Self::Gpu { .. } => unreachable!("GPU quiver axes are stored as GPU buffers"),
        }
    }

    async fn bounds(
        &self,
        name: &'static str,
        protected: &[&runmat_accelerate_api::GpuTensorHandle],
    ) -> crate::BuiltinResult<(f32, f32)> {
        match self {
            Self::HostF32(values) => Ok(host_bounds(values.iter().map(|value| f64::from(*value)))),
            Self::HostF64(values) => Ok(host_bounds(values.iter().copied())),
            Self::Gpu { handle, .. } => {
                super::gpu_helpers::axis_bounds_protecting(handle, protected, name).await
            }
        }
    }
}

fn quiver_axis_source(
    input: &QuiverCoordinateInput,
    precision: runmat_accelerate_api::ProviderPrecision,
    label: &'static str,
    gpu_exports: &mut super::gpu_helpers::GpuBufferExports,
) -> crate::BuiltinResult<QuiverAxisSource> {
    match input {
        QuiverCoordinateInput::Explicit(NumericInput::Host(tensor)) => match precision {
            runmat_accelerate_api::ProviderPrecision::F32 => Ok(QuiverAxisSource::HostF32(
                tensor_utils::tensor_values_f64(tensor)
                    .into_iter()
                    .map(|value| value as f32)
                    .collect(),
            )),
            runmat_accelerate_api::ProviderPrecision::F64 => Ok(QuiverAxisSource::HostF64(
                tensor_utils::tensor_values_f64(tensor),
            )),
        },
        QuiverCoordinateInput::Explicit(NumericInput::Gpu(handle)) => {
            let exported = gpu_exports.export(handle, BUILTIN_NAME)?.ok_or_else(|| {
                plotting_error(
                    BUILTIN_NAME,
                    format!("quiver: unable to export GPU {label} data"),
                )
            })?;
            if exported.precision != precision {
                return Err(plotting_error(
                    BUILTIN_NAME,
                    "quiver: GPU X, Y, U, and V inputs must have matching precision",
                ));
            }
            Ok(QuiverAxisSource::Gpu {
                handle: handle.clone(),
                data: OwnedAxisData::Buffer(exported.clone().into()),
                len: exported.len,
            })
        }
        QuiverCoordinateInput::ImplicitX { cols, .. } => Ok(implicit_quiver_axis(*cols, precision)),
        QuiverCoordinateInput::ImplicitY { rows, .. } => Ok(implicit_quiver_axis(*rows, precision)),
    }
}

fn implicit_quiver_axis(
    len: usize,
    precision: runmat_accelerate_api::ProviderPrecision,
) -> QuiverAxisSource {
    match precision {
        runmat_accelerate_api::ProviderPrecision::F32 => {
            QuiverAxisSource::HostF32((1..=len).map(|value| value as f32).collect())
        }
        runmat_accelerate_api::ProviderPrecision::F64 => {
            QuiverAxisSource::HostF64((1..=len).map(|value| value as f64).collect())
        }
    }
}

fn implicit_quiver_grid_tensor(
    rows: usize,
    cols: usize,
    x_axis: bool,
) -> crate::BuiltinResult<Tensor> {
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| plotting_error(BUILTIN_NAME, "quiver: implicit grid is too large"))?;
    let mut data = Vec::with_capacity(len);
    for col in 0..cols {
        for row in 0..rows {
            data.push(if x_axis {
                (col + 1) as f64
            } else {
                (row + 1) as f64
            });
        }
    }
    Tensor::new(data, vec![len]).map_err(|e| plotting_error(BUILTIN_NAME, format!("quiver: {e}")))
}

fn host_bounds(values: impl Iterator<Item = f64>) -> (f32, f32) {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values {
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
        }
    }
    if min.is_finite() && max.is_finite() {
        (min as f32, max as f32)
    } else {
        (0.0, 0.0)
    }
}

struct ParsedQuiverStyle {
    visible: Option<bool>,
    color: glam::Vec4,
    line_width: f32,
    label: Option<String>,
    scale: f32,
    head_size: f32,
}

fn parse_quiver_style_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<ParsedQuiverStyle> {
    let mut filtered = Vec::new();
    let mut scale = 1.0f32;
    let mut head_size = 0.1f32;
    let mut idx = 0usize;
    while idx < args.len() {
        if let Some(key) = super::style::value_as_string(&args[idx]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "quiver",
                source.to_string(),
                source,
            )
        })? {
            let key = key.trim().to_ascii_lowercase();
            if idx + 1 < args.len() {
                match key.as_str() {
                    "autoscalefactor" | "scale" => {
                        scale = value_as_f64(&args[idx + 1]).ok_or_else(|| {
                            plotting_error(BUILTIN_NAME, "quiver: AutoScaleFactor must be numeric")
                        })? as f32;
                        idx += 2;
                        continue;
                    }
                    "maxheadsize" | "headsize" => {
                        head_size = value_as_f64(&args[idx + 1]).ok_or_else(|| {
                            plotting_error(BUILTIN_NAME, "quiver: MaxHeadSize must be numeric")
                        })? as f32;
                        idx += 2;
                        continue;
                    }
                    _ => {}
                }
            }
        }
        filtered.push(args[idx].clone());
        idx += 1;
    }
    let parsed = parse_line_style_args(&filtered, &LineStyleParseOptions::generic(BUILTIN_NAME))?;
    Ok(ParsedQuiverStyle {
        visible: parsed.appearance.visible,
        color: parsed.appearance.color,
        line_width: parsed.appearance.line_width,
        label: parsed.label,
        scale,
        head_size,
    })
}

fn parse_quiver_args(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<QuiverArgs> {
    let (target_axes, args) = if args
        .first()
        .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        (None, args)
    } else {
        super::op_common::split_leading_axes_arguments(args, BUILTIN_NAME)?
    };
    if args.len() < 2 {
        return Err(plotting_error(
            BUILTIN_NAME,
            "quiver: insufficient coordinate/vector inputs",
        ));
    }
    let explicit = args.len() >= 4 && args.iter().take(4).all(quiver_numeric_like);
    let (x, y, u, v) = if explicit {
        (
            QuiverCoordinateInput::Explicit(NumericInput::from_value(
                args[0].clone(),
                BUILTIN_NAME,
            )?),
            QuiverCoordinateInput::Explicit(NumericInput::from_value(
                args[1].clone(),
                BUILTIN_NAME,
            )?),
            args[2].clone(),
            args[3].clone(),
        )
    } else {
        let (rows, cols) = default_quiver_grid_shape(&args[0], &args[1], BUILTIN_NAME)?;
        (
            QuiverCoordinateInput::ImplicitX { rows, cols },
            QuiverCoordinateInput::ImplicitY { rows, cols },
            args[0].clone(),
            args[1].clone(),
        )
    };
    Ok((
        target_axes,
        x,
        y,
        u,
        v,
        args.into_range(if explicit { 4 } else { 2 }..)?,
    ))
}

fn default_quiver_grid_shape(
    u: &Value,
    v: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<(usize, usize)> {
    let (u_rows, u_cols, u_len) = tensor_shape_from_value(u, builtin)?;
    let (v_rows, v_cols, v_len) = tensor_shape_from_value(v, builtin)?;
    if u_rows != v_rows || u_cols != v_cols || u_len != v_len {
        return Err(plotting_error(
            builtin,
            "quiver: U and V inputs must have identical size",
        ));
    }
    let rows = u_rows.max(1);
    let cols = u_cols.max(1);
    Ok((rows, cols))
}

fn quiver_matrix_dimensions(tensor: &Tensor) -> (usize, usize) {
    match tensor.shape() {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

fn tensor_shape_from_value(
    value: &Value,
    builtin: &'static str,
) -> crate::BuiltinResult<(usize, usize, usize)> {
    match value {
        Value::GpuTensor(handle) => {
            let rows = handle.shape().first().copied().unwrap_or(1).max(1);
            let cols = handle.shape().get(1).copied().unwrap_or(1).max(1);
            let len = handle.shape().iter().product::<usize>().max(1);
            Ok((rows, cols, len))
        }
        _ => {
            let tensor = Tensor::try_from(value)
                .map_err(|e| plotting_error(builtin, format!("quiver: {e}")))?;
            let (rows, cols) = quiver_matrix_dimensions(&tensor);
            Ok((
                rows.max(1),
                cols.max(1),
                tensor_utils::tensor_element_len(&tensor),
            ))
        }
    }
}

fn materialize_quiver_components(
    x: Tensor,
    y: Tensor,
    u: Tensor,
    v: Tensor,
    builtin: &'static str,
) -> crate::BuiltinResult<QuiverComponents> {
    let (u_rows, u_cols) = quiver_matrix_dimensions(&u);
    let (v_rows, v_cols) = quiver_matrix_dimensions(&v);
    let x_len = tensor_utils::tensor_element_len(&x);
    let y_len = tensor_utils::tensor_element_len(&y);
    let u_len = tensor_utils::tensor_element_len(&u);
    let v_len = tensor_utils::tensor_element_len(&v);

    if u_rows != v_rows || u_cols != v_cols || u_len != v_len {
        return Err(plotting_error(
            builtin,
            "quiver: U and V inputs must have identical size",
        ));
    }

    let u_is_matrix = u_rows > 1 && u_cols > 1;
    let v_is_matrix = v_rows > 1 && v_cols > 1;
    if u_is_matrix != v_is_matrix {
        return Err(plotting_error(
            builtin,
            "quiver: U and V inputs must both be vectors or both be matrices",
        ));
    }

    if !u_is_matrix {
        if x_len != u_len || y_len != u_len {
            return Err(plotting_error(
                builtin,
                "quiver: X, Y, U, and V vectors must have the same length",
            ));
        }
        return Ok((
            super::common::numeric_plot_data(x)?,
            super::common::numeric_plot_data(y)?,
            super::common::numeric_plot_data(u)?,
            super::common::numeric_plot_data(v)?,
        ));
    }

    let rows = u_rows;
    let cols = u_cols;
    if x_len == rows * cols && y_len == rows * cols {
        return Ok((
            super::common::numeric_plot_data(x)?,
            super::common::numeric_plot_data(y)?,
            super::common::numeric_plot_data(u)?,
            super::common::numeric_plot_data(v)?,
        ));
    }
    if x_len == cols && y_len == rows {
        let mut x_indices = Vec::with_capacity(rows * cols);
        let mut y_indices = Vec::with_capacity(rows * cols);
        for col in 0..cols {
            for row in 0..rows {
                x_indices.push(col);
                y_indices.push(row);
            }
        }
        let x = expand_quiver_axis_tensor(x, &x_indices, rows, cols, builtin)?;
        let y = expand_quiver_axis_tensor(y, &y_indices, rows, cols, builtin)?;
        return Ok((
            super::common::numeric_plot_data(x)?,
            super::common::numeric_plot_data(y)?,
            super::common::numeric_plot_data(u)?,
            super::common::numeric_plot_data(v)?,
        ));
    }
    Err(plotting_error(
        builtin,
        "quiver: X and Y must match U/V as vectors or meshgrid-style matrices",
    ))
}

pub(super) fn expand_quiver_axis_tensor(
    tensor: Tensor,
    indices: &[usize],
    rows: usize,
    cols: usize,
    builtin: &'static str,
) -> crate::BuiltinResult<Tensor> {
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")))?
        .gather(indices)
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")))?;
    Tensor::from_numeric_storage(storage, vec![rows, cols])
        .map_err(|err| plotting_error(builtin, format!("{builtin}: {err}")))
}

fn quiver_numeric_like(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Tensor(_) | Value::GpuTensor(_)
    )
}

#[cfg(test)]
#[path = "quiver_tests.rs"]
mod tests;
