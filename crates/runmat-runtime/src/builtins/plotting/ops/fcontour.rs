//! MATLAB-compatible `fcontour` builtin.
use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    FCONTOUR_ERROR_EVALUATION, FCONTOUR_ERROR_INTERNAL, FCONTOUR_ERROR_INVALID_ARGUMENT,
    FCONTOUR_INTEGER_LINE_COLOR_EXTENSION, FCONTOUR_POSITIONAL_LEVEL_EXTENSION,
    FCONTOUR_RESIDENT_NUMERIC_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_plot::plots::{ColorMap, ContourFillPlot, ContourPlot};
use runmat_value::{IntValue, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::common::SurfaceDataInput;
use super::contour::{
    apply_contour_options_with_integer_line_color_extension, build_contour_fill_plot,
    build_contour_plot, parse_level_spec, ContourArgs, ContourLevelSpec, ContourLineColor,
};
use super::fsurf::function_surface_ref;
use super::op_common::{apply_axes_target, split_leading_axes_arguments, AxesTarget};
use super::plotting_error;
use super::state::{
    current_figure_handle, register_function_contour_handle, render_active_plot, PlotRenderOptions,
};
use super::style::value_as_string;

const BUILTIN_NAME: &str = "fcontour";
const DEFAULT_DOMAIN: Domain = Domain {
    x_min: -5.0,
    x_max: 5.0,
    y_min: -5.0,
    y_max: 5.0,
};
const DEFAULT_MESH_DENSITY: usize = 71;
const MAX_MESH_DENSITY: usize = 400;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::plotting::fcontour")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "fcontour",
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
    notes: "fcontour samples arbitrary MATLAB function handles on the host, then renders through the existing contour plot pipeline.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::plotting::fcontour")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "fcontour",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "fcontour performs callback sampling and terminates fusion graphs.",
};

#[runtime_builtin(
    name = "fcontour",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::fcontour"
)]
pub async fn fcontour_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "fcontour: expected at most one output",
        ));
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "fcontour")?;
    let _arguments = args.fork();
    work.finish(fcontour_impl(runtime.as_ref(), args, &work).await)
}

async fn fcontour_impl(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(fcontour_invalid("too many output arguments"));
    }
    preflight_fcontour_extensions(args.view())?;
    let args = crate::dispatcher::gather_builtin_arguments_async(args, runtime)
        .await
        .map_err(map_fcontour_invalid)?;
    work.check()?;
    let parsed = parse_fcontour_args(args).map_err(map_fcontour_invalid)?;
    let sampled = sample_contour(&parsed, runtime, work).await?;
    render_fcontour(sampled, &parsed, runtime, work).map_err(map_fcontour_internal)
}

#[derive(Clone, Copy)]
struct Domain {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

struct ParsedFcontour {
    target_axes: AxesTarget,
    function: Value,
    domain: Domain,
    mesh_density: usize,
    level_spec: ContourLevelSpec,
    contour_options: Vec<Value>,
    display_name: Option<String>,
    fill: bool,
}

fn preflight_fcontour_extensions(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    if args
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &FCONTOUR_RESIDENT_NUMERIC_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    for index in 0..args.len().saturating_sub(1) {
        let pair = args.range(index..index + 2)?;
        let Some(key) = value_as_string(&pair[0]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "fcontour",
                source.to_string(),
                source,
            )
        })?
        else {
            continue;
        };
        if matches!(
            key.trim().to_ascii_lowercase().as_str(),
            "linecolor" | "color"
        ) && is_typed_integer_value(&pair[1])
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &FCONTOUR_INTEGER_LINE_COLOR_EXTENSION,
                BUILTIN_NAME,
            )?;
        }
    }
    Ok(())
}

fn is_typed_integer_value(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::GpuTensor(handle) => runmat_accelerate_api::handle_integer_type(handle).is_some(),
        _ => false,
    }
}

fn fcontour_error_with_detail(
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

fn fcontour_invalid(detail: impl AsRef<str>) -> RuntimeError {
    fcontour_error_with_detail(&FCONTOUR_ERROR_INVALID_ARGUMENT, detail)
}

fn map_fcontour_invalid(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fcontour_error_with_detail(&FCONTOUR_ERROR_INVALID_ARGUMENT, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fcontour_eval(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fcontour_error_with_detail(&FCONTOUR_ERROR_EVALUATION, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn map_fcontour_internal(err: RuntimeError) -> RuntimeError {
    if err.identifier().is_some() {
        return err;
    }
    let mapped = fcontour_error_with_detail(&FCONTOUR_ERROR_INTERNAL, err.message.clone());
    let mut builder = crate::build_runtime_error(mapped.message)
        .with_builtin(BUILTIN_NAME)
        .with_source(err);
    if let Some(identifier) = mapped.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn parse_fcontour_args(args: crate::call::BuiltinArguments) -> BuiltinResult<ParsedFcontour> {
    if args.is_empty() {
        return Err(fcontour_invalid("expected a function handle"));
    }

    let (target_axes, mut values) = split_leading_axes_arguments(args, BUILTIN_NAME)?;
    if values.is_empty() {
        return Err(fcontour_invalid(
            "expected a function handle after axes handle",
        ));
    }
    if !is_function_handle(&values[0]) {
        return Err(fcontour_invalid("expected a function handle"));
    }
    let function = values.pop_front().expect("checked argument prefix");

    let mut domain = DEFAULT_DOMAIN;
    if values.first().is_some_and(is_domain_value) {
        domain = parse_domain(&values.pop_front().expect("checked argument prefix"))?;
    }

    let mut level_spec = ContourLevelSpec::Auto;
    if values.first().is_some_and(is_level_value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &FCONTOUR_POSITIONAL_LEVEL_EXTENSION,
            BUILTIN_NAME,
        )?;
        level_spec = parse_level_spec(
            values.pop_front().expect("checked argument prefix"),
            BUILTIN_NAME,
        )
        .map_err(map_fcontour_invalid)?;
    }

    let options = split_fcontour_options(values)?;
    if let Some(option_levels) = options.level_spec {
        level_spec = option_levels;
    }
    Ok(ParsedFcontour {
        target_axes,
        function,
        domain,
        mesh_density: options.mesh_density,
        level_spec,
        contour_options: options.contour_options,
        display_name: options.display_name,
        fill: options.fill,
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

fn is_domain_value(value: &Value) -> bool {
    let Ok(values) = numeric_vector(value) else {
        return false;
    };
    matches!(values.len(), 2 | 4)
}

fn is_level_value(value: &Value) -> bool {
    matches!(
        value,
        Value::Tensor(_) | Value::Num(_) | Value::Int(_) | Value::Bool(_)
    )
}

fn parse_domain(value: &Value) -> BuiltinResult<Domain> {
    if let Value::Tensor(tensor) = value {
        ensure_numeric_vector_shape(tensor, "domain")?;
        validate_exact_integer_domain_order(tensor)?;
    }
    let values = numeric_vector(value)?;
    match values.as_slice() {
        [lo, hi] => domain_from_values(*lo, *hi, *lo, *hi),
        [x_min, x_max, y_min, y_max] => domain_from_values(*x_min, *x_max, *y_min, *y_max),
        _ => Err(fcontour_invalid(
            "domain must be a two-element or four-element numeric vector",
        )),
    }
}

fn validate_exact_integer_domain_order(tensor: &Tensor) -> BuiltinResult<()> {
    let Some(storage) = tensor.integer_storage() else {
        return Ok(());
    };
    let ordered = match storage.len() {
        2 => integer_less(
            &storage.value_at(0).expect("validated integer storage"),
            &storage.value_at(1).expect("validated integer storage"),
        ),
        4 => {
            integer_less(
                &storage.value_at(0).expect("validated integer storage"),
                &storage.value_at(1).expect("validated integer storage"),
            ) && integer_less(
                &storage.value_at(2).expect("validated integer storage"),
                &storage.value_at(3).expect("validated integer storage"),
            )
        }
        _ => return Ok(()),
    };
    if ordered {
        Ok(())
    } else {
        Err(fcontour_invalid(
            "domain lower bounds must be less than upper bounds",
        ))
    }
}

fn integer_less(left: &IntValue, right: &IntValue) -> bool {
    match (left, right) {
        (IntValue::I8(left), IntValue::I8(right)) => left < right,
        (IntValue::I16(left), IntValue::I16(right)) => left < right,
        (IntValue::I32(left), IntValue::I32(right)) => left < right,
        (IntValue::I64(left), IntValue::I64(right)) => left < right,
        (IntValue::U8(left), IntValue::U8(right)) => left < right,
        (IntValue::U16(left), IntValue::U16(right)) => left < right,
        (IntValue::U32(left), IntValue::U32(right)) => left < right,
        (IntValue::U64(left), IntValue::U64(right)) => left < right,
        _ => false,
    }
}

fn domain_from_values(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> BuiltinResult<Domain> {
    if ![x_min, x_max, y_min, y_max]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(fcontour_invalid("domain limits must be finite"));
    }
    if x_min >= x_max || y_min >= y_max {
        return Err(fcontour_invalid(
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
        Value::Int(i) => Ok(vec![i.to_f64()]),
        Value::Bool(b) => Ok(vec![if *b { 1.0 } else { 0.0 }]),
        Value::Tensor(tensor) => Ok(tensor_utils::tensor_values_f64(tensor)),
        other => Err(fcontour_invalid(format!(
            "expected numeric vector, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

struct FcontourOptions {
    mesh_density: usize,
    display_name: Option<String>,
    contour_options: Vec<Value>,
    level_spec: Option<ContourLevelSpec>,
    fill: bool,
}

fn split_fcontour_options(args: crate::call::BuiltinArguments) -> BuiltinResult<FcontourOptions> {
    let mut mesh_density = DEFAULT_MESH_DENSITY;
    let mut display_name = None;
    let mut contour_options = Vec::new();
    let mut level_spec = None;
    let mut fill = false;
    let mut idx = 0usize;
    if let Some(token) = args
        .first()
        .map(value_as_string)
        .transpose()
        .map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "fcontour",
                source.to_string(),
                source,
            )
        })?
        .flatten()
    {
        let trimmed = token.trim();
        if !is_fcontour_special_option(trimmed) && !is_contour_pair_option(trimmed) {
            contour_options.push(args[0].clone());
            idx = 1;
        }
    }
    while idx < args.len() {
        let Some(key) = value_as_string(&args[idx]).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "fcontour",
                source.to_string(),
                source,
            )
        })?
        else {
            return Err(fcontour_invalid("name-value option names must be strings"));
        };
        if idx + 1 >= args.len() {
            return Err(fcontour_invalid("name-value arguments must come in pairs"));
        }
        let normalized = key.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "meshdensity" => {
                mesh_density = parse_mesh_density(&args[idx + 1])?;
            }
            "displayname" => {
                display_name = Some(
                    value_as_string(&args[idx + 1])
                        .map_err(|source| {
                            crate::builtins::plotting::plotting_error_with_source(
                                "fcontour",
                                source.to_string(),
                                source,
                            )
                        })?
                        .ok_or_else(|| fcontour_invalid("DisplayName must be text"))?
                        .to_string(),
                );
            }
            "levellist" => {
                level_spec = Some(parse_fcontour_level_list(&args[idx + 1])?);
            }
            "levelstep" => {
                level_spec = Some(parse_fcontour_level_step(&args[idx + 1])?);
            }
            "fill" => {
                fill = parse_fcontour_fill(&args[idx + 1])?;
            }
            "levels" | "color" => {
                return Err(fcontour_invalid(format!(
                    "unsupported property `{}`",
                    key.trim()
                )));
            }
            _ => {
                contour_options.push(args[idx].clone());
                contour_options.push(args[idx + 1].clone());
            }
        }
        idx += 2;
    }
    Ok(FcontourOptions {
        mesh_density,
        display_name,
        contour_options,
        level_spec,
        fill,
    })
}

fn is_fcontour_special_option(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "meshdensity" | "displayname" | "fill"
    )
}

fn is_contour_pair_option(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "levellist"
            | "levels"
            | "levelstep"
            | "linecolor"
            | "color"
            | "linewidth"
            | "levellistmode"
    )
}

fn ensure_numeric_vector_shape(tensor: &Tensor, role: &str) -> BuiltinResult<()> {
    let shape = tensor.shape();
    if shape.len() != 2 || (shape[0] != 1 && shape[1] != 1) {
        return Err(fcontour_invalid(format!(
            "{role} must be a row or column vector"
        )));
    }
    Ok(())
}

fn parse_fcontour_level_list(value: &Value) -> BuiltinResult<ContourLevelSpec> {
    let values = match value {
        Value::Num(value) => vec![*value],
        Value::Int(value) => vec![value.to_f64()],
        Value::Tensor(tensor) => {
            ensure_numeric_vector_shape(tensor, "LevelList")?;
            tensor_utils::tensor_values_f64(tensor)
        }
        other => {
            return Err(fcontour_invalid(format!(
                "LevelList must be a real numeric vector, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            )))
        }
    };
    if values.is_empty() {
        return Err(fcontour_invalid("LevelList must be nonempty"));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(fcontour_invalid("LevelList values must be finite"));
    }
    Ok(ContourLevelSpec::Values(values))
}

fn parse_fcontour_level_step(value: &Value) -> BuiltinResult<ContourLevelSpec> {
    let value = numeric_scalar(value, "LevelStep")?;
    if !value.is_finite() || value < 0.0 {
        return Err(fcontour_invalid(
            "LevelStep must be a nonnegative finite scalar",
        ));
    }
    if value == 0.0 {
        return Ok(ContourLevelSpec::Auto);
    }
    let step = value as f32;
    if !step.is_finite() {
        return Err(fcontour_invalid(
            "LevelStep is too large for contour geometry",
        ));
    }
    Ok(ContourLevelSpec::Step(step))
}

fn parse_fcontour_fill(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::Int(value) if value.is_zero() => Ok(false),
        Value::Int(value) if integer_is_one(value) => Ok(true),
        Value::Num(value) if *value == 0.0 => Ok(false),
        Value::Num(value) if *value == 1.0 => Ok(true),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            if let Some(value) = tensor.integer_storage().and_then(|s| s.value_at(0)) {
                return parse_fcontour_fill(&Value::Int(value));
            }
            parse_fcontour_fill(&Value::Num(tensor_utils::tensor_value_f64(tensor, 0)))
        }
        _ => Err(fcontour_invalid(
            "Fill must be the scalar value zero or one",
        )),
    }
}

fn integer_is_one(value: &IntValue) -> bool {
    matches!(
        value,
        IntValue::I8(1)
            | IntValue::I16(1)
            | IntValue::I32(1)
            | IntValue::I64(1)
            | IntValue::U8(1)
            | IntValue::U16(1)
            | IntValue::U32(1)
            | IntValue::U64(1)
    )
}

fn numeric_scalar(value: &Value, role: &str) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(*value),
        Value::Int(value) => Ok(value.to_f64()),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            Ok(tensor_utils::tensor_value_f64(tensor, 0))
        }
        _ => Err(fcontour_invalid(format!("{role} must be a numeric scalar"))),
    }
}

fn parse_mesh_density(value: &Value) -> BuiltinResult<usize> {
    if let Some(count) = exact_integer_scalar(value) {
        return parse_mesh_density_integer(&count);
    }
    let values = numeric_vector(value)?;
    if values.len() != 1 {
        return Err(fcontour_invalid("MeshDensity must be a scalar"));
    }
    let raw = values[0];
    if !raw.is_finite() {
        return Err(fcontour_invalid("MeshDensity must be finite"));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > 1.0e-9
        || rounded < 3.0
        || rounded > usize::MAX as f64
        || (usize::BITS == 64 && rounded == usize::MAX as f64)
    {
        return Err(fcontour_invalid(
            "MeshDensity must be an integer greater than or equal to 3",
        ));
    }
    let density = rounded as usize;
    if density > MAX_MESH_DENSITY {
        return Err(fcontour_invalid(format!(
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
        return Err(fcontour_invalid(
            "MeshDensity must be an integer greater than or equal to 3",
        ));
    };
    if density < 3 {
        return Err(fcontour_invalid(
            "MeshDensity must be an integer greater than or equal to 3",
        ));
    }
    if density > MAX_MESH_DENSITY {
        return Err(fcontour_invalid(format!(
            "MeshDensity must be at most {MAX_MESH_DENSITY}"
        )));
    }
    Ok(density)
}

struct SampledFcontour {
    contour: ContourPlot,
    fill: Option<ContourFillPlot>,
}

async fn sample_contour(
    parsed: &ParsedFcontour,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<SampledFcontour> {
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
    let mut grid = vec![vec![0.0; x_axis.len()]; y_axis.len()];
    for (row, &y) in y_axis.iter().enumerate() {
        for (col, &x) in x_axis.iter().enumerate() {
            work.check()?;
            grid[row][col] = call_contour_function(runtime, work, &parsed.function, x, y).await?;
        }
    }

    let dummy = Tensor::new(vec![0.0], vec![1, 1])
        .map_err(|err| plotting_error(BUILTIN_NAME, format!("fcontour: {err}")))?;
    let mut contour_args = ContourArgs {
        name: BUILTIN_NAME,
        x_axis: x_axis.clone(),
        y_axis: y_axis.clone(),
        z_input: SurfaceDataInput::Host(dummy),
        level_spec: parsed.level_spec.clone(),
        line_color: ContourLineColor::Auto,
        line_width: 1.0,
    };
    apply_contour_options_with_integer_line_color_extension(
        &mut contour_args,
        crate::call::FunctionArgumentView::from_slice(&parsed.contour_options),
        &FCONTOUR_INTEGER_LINE_COLOR_EXTENSION,
    )
    .map_err(map_fcontour_invalid)?;

    let fill = if parsed.fill {
        Some(
            build_contour_fill_plot(
                BUILTIN_NAME,
                &x_axis,
                &y_axis,
                &grid,
                ColorMap::Parula,
                0.0,
                &contour_args.level_spec,
            )
            .map_err(map_fcontour_internal)?,
        )
    } else {
        None
    };

    if matches!(contour_args.line_color, ContourLineColor::None) {
        let contour = build_contour_plot(
            BUILTIN_NAME,
            &x_axis,
            &y_axis,
            &grid,
            ColorMap::Parula,
            0.0,
            &ContourLevelSpec::Values(vec![0.0]),
            &ContourLineColor::None,
        )
        .map_err(map_fcontour_internal)?;
        return Ok(SampledFcontour { contour, fill });
    }

    let mut plot = build_contour_plot(
        BUILTIN_NAME,
        &x_axis,
        &y_axis,
        &grid,
        ColorMap::Parula,
        0.0,
        &contour_args.level_spec,
        &contour_args.line_color,
    )
    .map_err(map_fcontour_internal)?
    .with_line_width(contour_args.line_width)
    .with_label("Function Contours");
    if let Some(display_name) = &parsed.display_name {
        plot.label = Some(display_name.clone());
    }
    Ok(SampledFcontour {
        contour: plot,
        fill,
    })
}

async fn call_contour_function(
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
    function: &Value,
    x: f64,
    y: f64,
) -> BuiltinResult<f64> {
    work.check()?;
    let callback = crate::canonicalize_callback_handle_for_semantic_resolution(function.clone())?;
    let arguments = [Value::Num(x), Value::Num(y)];
    let value = match runtime {
        Some(runtime) => {
            crate::call_feval_async_with_outputs_in_context(runtime, callback, &arguments, 1).await
        }
        None => crate::call_feval_async_with_outputs(callback, &arguments, 1).await,
    }
    .map_err(map_fcontour_eval)?;
    work.check()?;
    let value = crate::dispatcher::gather_if_needed_async(&value)
        .await
        .map_err(map_fcontour_eval)?;
    work.check()?;
    contour_value_to_scalar(value).map_err(map_fcontour_eval)
}

fn contour_value_to_scalar(value: Value) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(value),
        Value::Int(value) => Ok(value.to_f64()),
        Value::Bool(value) => Ok(if value { 1.0 } else { 0.0 }),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(&tensor) => {
            Ok(tensor_utils::tensor_value_f64(&tensor, 0))
        }
        Value::LogicalArray(array) if array.data.len() == 1 => {
            Ok(if array.data[0] != 0 { 1.0 } else { 0.0 })
        }
        other => Err(fcontour_error_with_detail(
            &FCONTOUR_ERROR_EVALUATION,
            format!(
                "function output must be a scalar real numeric value, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![start];
    }
    let step = (stop - start) / (count as f64 - 1.0);
    (0..count).map(|idx| start + step * idx as f64).collect()
}

fn render_fcontour(
    sampled: SampledFcontour,
    parsed: &ParsedFcontour,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<f64> {
    work.check()?;
    apply_axes_target(parsed.target_axes, BUILTIN_NAME)?;
    let function_ref = function_surface_ref(runtime, &parsed.function, BUILTIN_NAME)?;
    let mut contour = Some(sampled.contour);
    let mut fill = sampled.fill;
    let plot_index_out = std::rc::Rc::new(std::cell::RefCell::new(None));
    let plot_index_slot = std::rc::Rc::clone(&plot_index_out);
    let figure_handle = current_figure_handle();
    let target_axes_index = parsed.target_axes.map(|(_, axes)| axes);
    let render_result = render_active_plot(
        BUILTIN_NAME,
        PlotRenderOptions {
            // MATLAB leaves the data aspect free; `axis equal` sets it.
            axis_equal: Some(false),
            ..Default::default()
        },
        move |figure, axes| {
            let axes = target_axes_index.unwrap_or(axes);
            if let Some(fill) = fill.take() {
                figure.add_contour_fill_plot_on_axes(fill, axes);
            }
            let plot_index = figure
                .add_contour_plot_on_axes(contour.take().expect("fcontour consumed once"), axes);
            *plot_index_slot.borrow_mut() = Some((axes, plot_index));
            Ok(())
        },
    );
    let Some((axes, plot_index)) = *plot_index_out.borrow() else {
        return render_result.map(|_| f64::NAN);
    };
    let handle = register_function_contour_handle(
        figure_handle,
        axes,
        plot_index,
        parsed.mesh_density,
        (parsed.domain.x_min, parsed.domain.x_max),
        (parsed.domain.y_min, parsed.domain.y_max),
        function_ref,
        parsed.fill,
    );
    if let Err(err) = render_result {
        if crate::builtins::plotting::state::presentation_unavailable(&err) {
            return Ok(handle);
        }
        return Err(err);
    }
    Ok(handle)
}

#[cfg(test)]
#[path = "fcontour_tests.rs"]
mod tests;
