//! MATLAB-compatible `fsurf` builtin.
use runmat_builtins::{BuiltinErrorDescriptor, BuiltinExtensionDescriptor};
pub use runmat_builtins::{
    FSURF_ERROR_EVALUATION, FSURF_ERROR_INTERNAL, FSURF_ERROR_INVALID_ARGUMENT,
    FSURF_INTEGER_AXES_EXTENSION as INTEGER_AXES_EXTENSION,
    FSURF_INTEGER_CALLBACK_OUTPUT_EXTENSION as INTEGER_CALLBACK_OUTPUT_EXTENSION,
    FSURF_INTEGER_DOMAIN_EXTENSION as INTEGER_DOMAIN_EXTENSION,
    FSURF_INTEGER_MESH_DENSITY_EXTENSION as INTEGER_MESH_DENSITY_EXTENSION,
    FSURF_INTEGER_STYLE_PROPERTY_EXTENSION as INTEGER_STYLE_PROPERTY_EXTENSION,
    FSURF_LOGICAL_NUMERIC_INPUT_EXTENSION as LOGICAL_NUMERIC_INPUT_EXTENSION,
    FSURF_RESIDENT_CALLBACK_OUTPUT_EXTENSION as RESIDENT_CALLBACK_OUTPUT_EXTENSION,
    FSURF_SINGLE_NUMERIC_INPUT_EXTENSION as SINGLE_NUMERIC_INPUT_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, ShadingMode, SurfacePlot};
use runmat_value::{IntValue, NumericDType, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::op_common::{apply_axes_target, split_leading_axes_arguments, AxesTarget};
use super::plotting_error;
use super::state::PlotRenderOptions;
use super::state::{
    current_figure_handle, register_function_surface_handle, render_active_plot,
    FunctionSurfaceFunctionRef, FunctionSurfaceFunctionState,
};
use super::style::{parse_surface_style_args, value_as_string, SurfaceStyleDefaults};

const BUILTIN_NAME: &str = "fsurf";
const DEFAULT_DOMAIN: Domain = Domain {
    x_min: -5.0,
    x_max: 5.0,
    y_min: -5.0,
    y_max: 5.0,
};
const DEFAULT_MESH_DENSITY: usize = 35;
const MAX_MESH_DENSITY: usize = 400;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::fsurf")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "fsurf",
    op_kind: GpuOpKind::PlotRender,
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "fsurf samples arbitrary MATLAB function handles on the host, then renders through the existing surface plot pipeline.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::fsurf")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "fsurf",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "fsurf performs callback sampling and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "fsurf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::fsurf"
)]
pub async fn fsurf_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "fsurf: expected at most one output",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "fsurf")?;
    let _arguments = args.fork();
    work.finish(fsurf_impl(runtime.as_ref(), args, &work).await)
}

async fn fsurf_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    preflight_fsurf_extensions(args.view())?;
    let parsed = parse_fsurf_args(args).map_err(map_fsurf_invalid)?;
    let surface = sample_surface(&parsed, runtime, work).await?;
    render_fsurf(surface, &parsed, runtime, work).map_err(map_fsurf_internal)
}

fn preflight_fsurf_extensions(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    gate_typed_integer_axes_alias(args)?;
    let mut values = args
        .iter()
        .skip_while(|value| !is_function_handle(value))
        .skip_while(|value| is_function_handle(value));
    if let Some(value) = values
        .next()
        .filter(|value| !matches!(value, Value::String(_) | Value::CharArray(_)))
    {
        if is_typed_integer_value(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGER_DOMAIN_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &LOGICAL_NUMERIC_INPUT_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
        if matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &SINGLE_NUMERIC_INPUT_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }
    for index in 0..args.len().saturating_sub(1) {
        let pair = args.range(index..index + 2)?;
        let Some(key) = value_as_string(&pair[0]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "fsurf",
                source.to_string(),
                source,
            )
        })?
        else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("MeshDensity") {
            if is_typed_integer_value(&pair[1]) {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &INTEGER_MESH_DENSITY_EXTENSION,
                    BUILTIN_NAME,
                )?;
            } else if matches!(&pair[1], Value::Bool(_) | Value::LogicalArray(_)) {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &LOGICAL_NUMERIC_INPUT_EXTENSION,
                    BUILTIN_NAME,
                )?;
            } else if matches!(&pair[1], Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
            {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &SINGLE_NUMERIC_INPUT_EXTENSION,
                    BUILTIN_NAME,
                )?;
            }
        } else {
            preflight_surface_style_extension(key.trim(), &pair[1])?;
        }
    }
    Ok(())
}

fn preflight_surface_style_extension(key: &str, value: &Value) -> BuiltinResult<()> {
    let key = key.to_ascii_lowercase();
    if is_typed_integer_value(value) {
        match key.as_str() {
            "facealpha" | "alpha" | "facecolor" | "colormap" => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &INTEGER_STYLE_PROPERTY_EXTENSION,
                    BUILTIN_NAME,
                )?;
                ensure_integer_value_exact_f64(value, "surface style property")?;
            }
            "flattenz" | "lighting" | "visible" => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &INTEGER_STYLE_PROPERTY_EXTENSION,
                    BUILTIN_NAME,
                )?;
            }
            _ => {}
        }
    } else if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        if matches!(key.as_str(), "flattenz" | "lighting" | "visible") {
            crate::compatibility::ensure_builtin_extension_enabled(
                &LOGICAL_NUMERIC_INPUT_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    } else if matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
        && matches!(
            key.as_str(),
            "facealpha" | "alpha" | "facecolor" | "colormap"
        )
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &SINGLE_NUMERIC_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn gate_typed_integer_axes_alias(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    let Some(first) = args.first() else {
        return Ok(());
    };
    if !is_typed_integer_value(first) {
        return Ok(());
    }
    // Only an exact axes alias may precede the function handle(s).
    // An integer domain is legal only after those function handles.
    let actual = exact_integer_scalar(first).and_then(|value| value.try_to_u64());
    if actual
        .and_then(super::state::axes_receiver_for_alias)
        .is_none()
    {
        return Err(fsurf_invalid(
            "typed-integer axes alias must be an issued axes handle",
        ));
    }
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_AXES_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

fn ensure_integer_value_exact_f64(value: &Value, role: &str) -> BuiltinResult<()> {
    match value {
        Value::Int(value) => checked_integer_f64(value, role).map(|_| ()),
        Value::Tensor(tensor) if tensor.integer_storage().is_some() => tensor
            .integer_storage()
            .expect("checked integer storage")
            .exact_values()
            .into_iter()
            .try_for_each(|value| checked_integer_f64(&value, role).map(|_| ())),
        _ => Ok(()),
    }
}

#[derive(Clone)]
enum SurfaceFunction {
    Explicit(Value),
    Parametric {
        x: Box<Value>,
        y: Box<Value>,
        z: Box<Value>,
    },
}

#[derive(Clone, Copy)]
struct Domain {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

struct ParsedFsurf {
    target_axes: AxesTarget,
    function: SurfaceFunction,
    domain: Domain,
    mesh_density: usize,
    style_args: Vec<Value>,
}

fn fsurf_error_with_detail(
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

fn fsurf_invalid(detail: impl AsRef<str>) -> RuntimeError {
    fsurf_error_with_detail(&FSURF_ERROR_INVALID_ARGUMENT, detail)
}

fn map_fsurf_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fsurf_error_with_detail(&FSURF_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fsurf_eval(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fsurf_error_with_detail(&FSURF_ERROR_EVALUATION, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fsurf_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fsurf_error_with_detail(&FSURF_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn parse_fsurf_args(args: crate::call::BuiltinArguments) -> BuiltinResult<ParsedFsurf> {
    if args.is_empty() {
        return Err(fsurf_invalid("expected a function handle"));
    }

    let (target_axes, mut values) = split_leading_axes_arguments(args, BUILTIN_NAME)?;
    if values.is_empty() {
        return Err(fsurf_invalid(
            "expected a function handle after axes handle",
        ));
    }

    let mut function_values = [None, None, None];
    for slot in &mut function_values {
        if !values.first().is_some_and(is_function_handle) {
            break;
        }
        *slot = values.pop_front();
    }

    let function = match function_values {
        [Some(function), None, None] => SurfaceFunction::Explicit(function),
        [Some(x), Some(y), Some(z)] => SurfaceFunction::Parametric {
            x: Box::new(x),
            y: Box::new(y),
            z: Box::new(z),
        },
        [None, None, None] => return Err(fsurf_invalid("expected a function handle")),
        _ => {
            return Err(fsurf_invalid(
                "expected either one function handle or three parametric function handles",
            ))
        }
    };

    let mut domain = DEFAULT_DOMAIN;
    if values.first().is_some_and(is_numeric_domain_value) {
        domain = parse_domain(&values.pop_front().expect("checked argument prefix"))?;
    }
    let (mesh_density, style_args) = split_mesh_density(values)?;

    Ok(ParsedFsurf {
        target_axes,
        function,
        domain,
        mesh_density,
        style_args,
    })
}

fn is_function_handle(value: &Value) -> bool {
    matches!(
        value,
        Value::ScopedFunctionHandle(_)
            | Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::Closure(_)
    )
}

fn is_numeric_domain_value(value: &Value) -> bool {
    matches!(
        value,
        Value::Tensor(_) | Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::LogicalArray(_)
    )
}

fn parse_domain(value: &Value) -> BuiltinResult<Domain> {
    let values = numeric_vector(value)?;
    match values.as_slice() {
        [lo, hi] => domain_from_values(*lo, *hi, *lo, *hi),
        [x_min, x_max, y_min, y_max] => domain_from_values(*x_min, *x_max, *y_min, *y_max),
        _ => Err(fsurf_invalid(
            "domain must be a two-element or four-element numeric vector",
        )),
    }
}

fn domain_from_values(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> BuiltinResult<Domain> {
    if ![x_min, x_max, y_min, y_max]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(fsurf_invalid("domain limits must be finite"));
    }
    if x_min >= x_max || y_min >= y_max {
        return Err(fsurf_invalid(
            "domain lower bounds must be less than upper bounds",
        ));
    }
    Ok(Domain {
        x_min,
        x_max,
        y_min,
        y_max,
    })
}

fn numeric_vector(value: &Value) -> BuiltinResult<Vec<f64>> {
    match value {
        Value::Num(n) => Ok(vec![*n]),
        Value::Int(i) => Ok(vec![checked_integer_f64(i, "domain bound")?]),
        Value::Bool(b) => Ok(vec![if *b { 1.0 } else { 0.0 }]),
        Value::LogicalArray(array) => Ok(array
            .data
            .iter()
            .map(|value| if *value == 0 { 0.0 } else { 1.0 })
            .collect()),
        Value::Tensor(tensor) => {
            if let Some(storage) = tensor.integer_storage() {
                storage
                    .exact_values()
                    .into_iter()
                    .map(|value| checked_integer_f64(&value, "domain bound"))
                    .collect()
            } else {
                Ok(tensor_utils::tensor_values_f64(tensor))
            }
        }
        other => Err(fsurf_invalid(format!(
            "expected numeric domain vector, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn checked_integer_f64(value: &IntValue, role: &str) -> BuiltinResult<f64> {
    if crate::builtins::common::validation::integer_is_exact_f64(value) {
        Ok(value.to_f64())
    } else {
        Err(fsurf_invalid(format!(
            "integer {role} must be exactly representable as double"
        )))
    }
}

fn split_mesh_density(args: crate::call::BuiltinArguments) -> BuiltinResult<(usize, Vec<Value>)> {
    let mut mesh_density = DEFAULT_MESH_DENSITY;
    let mut style_args = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let Some(key) = value_as_string(&args[idx]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "fsurf",
                source.to_string(),
                source,
            )
        })?
        else {
            return Err(fsurf_invalid("name-value option names must be strings"));
        };
        if idx + 1 >= args.len() {
            return Err(fsurf_invalid("name-value arguments must come in pairs"));
        }
        if key.trim().eq_ignore_ascii_case("MeshDensity") {
            mesh_density = parse_mesh_density(&args[idx + 1])?;
        } else {
            style_args.push(args[idx].clone());
            style_args.push(args[idx + 1].clone());
        }
        idx += 2;
    }
    Ok((mesh_density, style_args))
}

fn parse_mesh_density(value: &Value) -> BuiltinResult<usize> {
    if let Some(count) = exact_integer_scalar(value) {
        return parse_mesh_density_integer(&count);
    }
    let values = numeric_vector(value)?;
    if values.len() != 1 {
        return Err(fsurf_invalid("MeshDensity must be a scalar"));
    }
    let raw = values[0];
    if !raw.is_finite() {
        return Err(fsurf_invalid("MeshDensity must be finite"));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > 1.0e-9
        || rounded < 2.0
        || rounded > usize::MAX as f64
        || (usize::BITS == 64 && rounded == usize::MAX as f64)
    {
        return Err(fsurf_invalid(
            "MeshDensity must be an integer greater than or equal to 2",
        ));
    }
    let density = rounded as usize;
    if density > MAX_MESH_DENSITY {
        return Err(fsurf_invalid(format!(
            "MeshDensity must be at most {MAX_MESH_DENSITY}"
        )));
    }
    Ok(density)
}

fn exact_integer_scalar(value: &Value) -> Option<IntValue> {
    match value {
        Value::Int(value) => Some(value.clone()),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => tensor
            .integer_storage()
            .and_then(|storage| storage.value_at(0)),
        _ => None,
    }
}

fn parse_mesh_density_integer(value: &IntValue) -> BuiltinResult<usize> {
    let Some(density) = value.try_to_usize() else {
        return Err(fsurf_invalid(
            "MeshDensity must be an integer greater than or equal to 2",
        ));
    };
    if density < 2 {
        return Err(fsurf_invalid(
            "MeshDensity must be an integer greater than or equal to 2",
        ));
    }
    if density > MAX_MESH_DENSITY {
        return Err(fsurf_invalid(format!(
            "MeshDensity must be at most {MAX_MESH_DENSITY}"
        )));
    }
    Ok(density)
}

async fn sample_surface(
    parsed: &ParsedFsurf,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<SurfacePlot> {
    let x_axis = linspace(
        parsed.domain.x_min,
        parsed.domain.x_max,
        parsed.mesh_density,
    );
    let y_axis = linspace(
        parsed.domain.y_min,
        parsed.domain.y_max,
        parsed.mesh_density,
    );
    let mut z_grid = vec![vec![0.0; y_axis.len()]; x_axis.len()];
    let mut x_grid = Vec::new();
    let mut y_grid = Vec::new();

    match &parsed.function {
        SurfaceFunction::Explicit(function) => {
            for (i, &x) in x_axis.iter().enumerate() {
                for (j, &y) in y_axis.iter().enumerate() {
                    z_grid[i][j] = call_surface_function(runtime, work, function, x, y).await?;
                }
            }
        }
        SurfaceFunction::Parametric { x, y, z } => {
            x_grid = vec![vec![0.0; y_axis.len()]; x_axis.len()];
            y_grid = vec![vec![0.0; y_axis.len()]; x_axis.len()];
            for (i, &u) in x_axis.iter().enumerate() {
                for (j, &v) in y_axis.iter().enumerate() {
                    x_grid[i][j] = call_surface_function(runtime, work, x, u, v).await?;
                    y_grid[i][j] = call_surface_function(runtime, work, y, u, v).await?;
                    z_grid[i][j] = call_surface_function(runtime, work, z, u, v).await?;
                }
            }
        }
    }

    let defaults = SurfaceStyleDefaults::new(
        ColorMap::Parula,
        ShadingMode::Smooth,
        false,
        1.0,
        false,
        true,
    );
    let style = parse_surface_style_args(
        BUILTIN_NAME,
        crate::call::FunctionArgumentView::from_slice(&parsed.style_args),
        defaults,
    )
    .map_err(map_fsurf_invalid)?;
    let mut surface = match &parsed.function {
        SurfaceFunction::Explicit(_) => SurfacePlot::new(x_axis, y_axis, z_grid)
            .map_err(|err| plotting_error(BUILTIN_NAME, format!("fsurf: {err}")))?,
        SurfaceFunction::Parametric { .. } => {
            SurfacePlot::from_coordinate_grids(x_grid, y_grid, z_grid)
                .map_err(|err| plotting_error(BUILTIN_NAME, format!("fsurf: {err}")))?
        }
    };
    style.apply_to_plot(&mut surface);
    Ok(surface)
}

async fn call_surface_function(
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
    function: &Value,
    a: f64,
    b: f64,
) -> BuiltinResult<f64> {
    work.check()?;
    let callback = crate::canonicalize_callback_handle_for_semantic_resolution(function.clone())?;
    let arguments = [Value::Num(a), Value::Num(b)];
    let value = match runtime {
        Some(runtime) => {
            crate::call_feval_async_with_outputs_in_context(runtime, callback, &arguments, 1).await
        }
        None => crate::call_feval_async_with_outputs(callback, &arguments, 1).await,
    }
    .map_err(map_fsurf_eval)?;
    work.check()?;
    if matches!(value.value(), Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &INTEGER_CALLBACK_OUTPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if matches!(value.value(), Value::GpuTensor(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &RESIDENT_CALLBACK_OUTPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    value
        .with_owned_async(|value| async move {
            let value = crate::dispatcher::gather_if_needed_async(&value)
                .await
                .map_err(map_fsurf_eval)?;
            work.check()?;
            surface_value_to_scalar(value).map_err(map_fsurf_eval)
        })
        .await
}

fn surface_value_to_scalar(value: Value) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(value),
        Value::Int(value) => checked_integer_callback_f64(&value),
        Value::Bool(value) => {
            gate_callback_extension(&LOGICAL_NUMERIC_INPUT_EXTENSION)?;
            Ok(if value { 1.0 } else { 0.0 })
        }
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(&tensor) => {
            if let Some(value) = tensor
                .integer_storage()
                .and_then(|storage| storage.value_at(0))
            {
                checked_integer_callback_f64(&value)
            } else {
                if tensor.numeric_dtype() == NumericDType::F32 {
                    gate_callback_extension(&SINGLE_NUMERIC_INPUT_EXTENSION)?;
                }
                Ok(tensor_utils::tensor_value_f64(&tensor, 0))
            }
        }
        Value::LogicalArray(array) if array.data.len() == 1 => {
            gate_callback_extension(&LOGICAL_NUMERIC_INPUT_EXTENSION)?;
            Ok(if array.data[0] != 0 { 1.0 } else { 0.0 })
        }
        other => Err(fsurf_error_with_detail(
            &FSURF_ERROR_EVALUATION,
            format!(
                "function output must be a scalar real numeric value, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn gate_callback_extension(extension: &BuiltinExtensionDescriptor) -> BuiltinResult<()> {
    crate::compatibility::ensure_builtin_extension_enabled(extension, BUILTIN_NAME)
}

fn checked_integer_callback_f64(value: &IntValue) -> BuiltinResult<f64> {
    crate::compatibility::ensure_builtin_extension_enabled(
        &INTEGER_CALLBACK_OUTPUT_EXTENSION,
        BUILTIN_NAME,
    )?;
    if crate::builtins::common::validation::integer_is_exact_f64(value) {
        Ok(value.to_f64())
    } else {
        Err(fsurf_error_with_detail(
            &FSURF_ERROR_EVALUATION,
            "integer callback result must be exactly representable as double",
        ))
    }
}

fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![start];
    }
    let step = (stop - start) / (count as f64 - 1.0);
    (0..count).map(|idx| start + step * idx as f64).collect()
}

fn render_fsurf(
    surface: SurfacePlot,
    parsed: &ParsedFsurf,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<f64> {
    work.check()?;
    apply_axes_target(parsed.target_axes, BUILTIN_NAME)?;
    let function_state = function_surface_state(runtime, &parsed.function)?;
    let mut surface = Some(surface);
    let plot_index_out = std::rc::Rc::new(std::cell::RefCell::new(None));
    let plot_index_slot = std::rc::Rc::clone(&plot_index_out);
    let figure_handle = current_figure_handle();
    let target_axes_index = parsed.target_axes.map(|(_, axes)| axes);
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let axes = target_axes_index.unwrap_or(axes);
            let plot_index =
                figure.add_surface_plot_on_axes(surface.take().expect("fsurf consumed once"), axes);
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = register_function_surface_handle(
        figure_handle,
        axes,
        plot_index,
        parsed.mesh_density,
        (parsed.domain.x_min, parsed.domain.x_max),
        (parsed.domain.y_min, parsed.domain.y_max),
        function_state,
    );
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(err);
    }
    Ok(handle)
}

fn function_surface_state(
    runtime: Option<&crate::context::RuntimeContext>,
    function: &SurfaceFunction,
) -> BuiltinResult<FunctionSurfaceFunctionState> {
    match function {
        SurfaceFunction::Explicit(function) => Ok(FunctionSurfaceFunctionState::Explicit(
            function_surface_ref(runtime, function, BUILTIN_NAME)?,
        )),
        SurfaceFunction::Parametric { x, y, z } => {
            let x = function_surface_ref(runtime, x, BUILTIN_NAME)?;
            let y = function_surface_ref(runtime, y, BUILTIN_NAME)?;
            let z = function_surface_ref(runtime, z, BUILTIN_NAME)?;
            Ok(FunctionSurfaceFunctionState::Parametric { x, y, z })
        }
    }
}

pub(crate) fn function_surface_ref(
    runtime: Option<&crate::context::RuntimeContext>,
    function: &Value,
    builtin: &'static str,
) -> BuiltinResult<FunctionSurfaceFunctionRef> {
    Ok(match function {
        Value::FunctionHandle(name) => {
            FunctionSurfaceFunctionRef::FunctionHandle(name.name().to_owned())
        }
        Value::ExternalFunctionHandle(name) => {
            FunctionSurfaceFunctionRef::ExternalFunctionHandle(name.name().to_owned())
        }
        Value::MethodFunctionHandle(name) => {
            FunctionSurfaceFunctionRef::MethodFunctionHandle(name.name().to_owned())
        }
        Value::BoundFunctionHandle(_) | Value::Closure(_) => {
            FunctionSurfaceFunctionRef::OwnedCallable(super::state::callbacks::retain_in_context(
                runtime,
                function.clone(),
                builtin,
            )?)
        }
        _ => FunctionSurfaceFunctionRef::FunctionHandle("<invalid>".into()),
    })
}

#[cfg(test)]
#[path = "fsurf_tests.rs"]
mod tests;
