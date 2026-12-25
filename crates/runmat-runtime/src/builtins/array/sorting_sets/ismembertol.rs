//! MATLAB-compatible `ismembertol` builtin for real numeric arrays.

use crate::call::{BuiltinArguments, FunctionArgumentView};
use runmat_builtins::BuiltinErrorDescriptor;
#[cfg(test)]
use runmat_builtins::{LiteralValue, ResolveContext, Type};
pub use runmat_builtins::{
    ISMEMBERTOL_DESCRIPTOR, ISMEMBERTOL_ERROR_INTERNAL as ERROR_INTERNAL,
    ISMEMBERTOL_ERROR_INVALID_ARGUMENT as ERROR_INVALID_ARGUMENT,
    ISMEMBERTOL_ERROR_INVALID_INPUT as ERROR_INVALID_INPUT,
    ISMEMBERTOL_ERROR_ROWS_COLUMN_MISMATCH as ERROR_ROWS_COLUMN_MISMATCH,
    ISMEMBERTOL_EXTENSIONS as EXTENSIONS,
    ISMEMBERTOL_GPU_OPTIONS_EXTENSION as GPU_OPTIONS_EXTENSION,
    ISMEMBERTOL_GPU_WIDE_INTEGER_EXTENSION as GPU_WIDE_INTEGER_EXTENSION,
    ISMEMBERTOL_HOST_INTEGER_DATA_EXTENSION as HOST_INTEGER_DATA_EXTENSION,
    ISMEMBERTOL_HOST_LOGICAL_DATA_EXTENSION as HOST_LOGICAL_DATA_EXTENSION,
    ISMEMBERTOL_INTEGER_CAPABILITIES as INTEGER_CAPABILITIES,
    ISMEMBERTOL_LOGICAL_TOLERANCE_CONTROL_EXTENSION as LOGICAL_TOLERANCE_CONTROL_EXTENSION,
    ISMEMBERTOL_TYPED_TOLERANCE_CONTROL_EXTENSION as TYPED_TOLERANCE_CONTROL_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, LogicalArray, NumericDType, Tensor, Value};

#[cfg(test)]
use super::type_resolvers::logical_output_type;
use crate::builtins::common::{
    gpu_helpers,
    spec::{
        BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
        ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
    },
    tensor,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "ismembertol";
const DEFAULT_TOL_DOUBLE: f64 = 1.0e-12;
const DEFAULT_TOL_SINGLE: f64 = 1.0e-6;

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::array::sorting_sets::ismembertol"
)]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("ismembertol"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Tolerance membership uses authoritative typed gather fallback and restores documented logical and double outputs to the resident input owner; RunMat-only all-indices cell output remains host materialised.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::array::sorting_sets::ismembertol"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "`ismembertol` materialises logical and index outputs and terminates fusion chains.",
};

#[cfg(test)]
fn ismembertol_output_type(args: &[Type], ctx: &ResolveContext) -> Type {
    if literal_by_rows_enabled(ctx) {
        return match args.first().and_then(type_row_count) {
            Some(rows) => Type::Logical {
                shape: Some(vec![rows, Some(1)]),
            },
            None => Type::logical(),
        };
    }
    logical_output_type(args, ctx)
}

#[cfg(test)]
fn literal_by_rows_enabled(ctx: &ResolveContext) -> bool {
    let mut idx = 2usize;
    if !matches!(ctx.literal_args.get(idx), Some(LiteralValue::String(_))) {
        idx += 1;
    }
    while idx + 1 < ctx.literal_args.len() {
        if matches!(
            ctx.literal_args.get(idx),
            Some(LiteralValue::String(name)) if name.eq_ignore_ascii_case("ByRows")
        ) {
            return literal_truthy(ctx.literal_args.get(idx + 1));
        }
        idx += 2;
    }
    false
}

#[cfg(test)]
fn literal_truthy(value: Option<&LiteralValue>) -> bool {
    match value {
        Some(LiteralValue::Bool(flag)) => *flag,
        Some(LiteralValue::Number(num)) => *num == 1.0,
        _ => false,
    }
}

#[cfg(test)]
fn type_row_count(ty: &Type) -> Option<Option<usize>> {
    match ty {
        Type::Tensor { shape: Some(shape) } | Type::Logical { shape: Some(shape) } => {
            if shape.is_empty() {
                Some(Some(1))
            } else {
                Some(shape[0])
            }
        }
        Type::Tensor { shape: None } | Type::Logical { shape: None } => Some(None),
        Type::Num | Type::Int | Type::Bool => Some(Some(1)),
        _ => None,
    }
}

#[runtime_builtin(
    name = "ismembertol",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::sorting_sets::ismembertol"
)]
async fn ismembertol_builtin(a: Value, b: Value, rest: BuiltinArguments) -> BuiltinResult<Value> {
    let requested_outputs = crate::output_count::current_output_count();
    if matches!(requested_outputs, Some(count) if count > 2) {
        return Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: too many output arguments; maximum is 2",
        ));
    }
    let opts = parse_options_view(rest.view())?;
    ensure_compatibility(&a, &b, &opts)?;
    let host_cell_output = opts.output_all_indices && requested_outputs == Some(2);
    let output_provider = (!host_cell_output)
        .then(|| super::set_output_provider(&a, &b))
        .flatten();
    let loc_request = match requested_outputs {
        Some(0) | Some(1) | None => LocRequest::None,
        Some(2) if opts.output_all_indices => LocRequest::All,
        Some(2) => LocRequest::First,
        Some(_) => unreachable!("excess output count rejected"),
    };
    let eval = evaluate_with_options(a, b, opts, loc_request).await?;
    let mut outputs = match loc_request {
        LocRequest::None => vec![eval.into_mask_value()],
        LocRequest::First | LocRequest::All => {
            let (mask, loc) = eval.into_pair();
            vec![mask, loc]
        }
    };
    if requested_outputs == Some(0) {
        outputs.clear();
    } else {
        outputs =
            super::restore_set_outputs(output_provider, NAME, outputs, internal_error_from_string)?;
    }
    if requested_outputs.is_some() {
        Ok(Value::output_list(outputs))
    } else {
        Ok(outputs.pop().expect("ismembertol mask output"))
    }
}

pub async fn evaluate(a: Value, b: Value, rest: &[Value]) -> BuiltinResult<IsMemberTolEvaluation> {
    evaluate_view(a, b, FunctionArgumentView::from_slice(rest)).await
}

pub(super) async fn evaluate_view(
    a: Value,
    b: Value,
    rest: FunctionArgumentView<'_>,
) -> BuiltinResult<IsMemberTolEvaluation> {
    let opts = parse_options_view(rest)?;
    ensure_compatibility(&a, &b, &opts)?;
    let loc_request = if opts.output_all_indices {
        LocRequest::All
    } else {
        LocRequest::First
    };
    evaluate_with_options(a, b, opts, loc_request).await
}

async fn evaluate_with_options(
    a: Value,
    b: Value,
    opts: IsMemberTolOptions,
    loc_request: LocRequest,
) -> BuiltinResult<IsMemberTolEvaluation> {
    let a = gather_if_gpu(a).await?;
    let b = gather_if_gpu(b).await?;
    let tensor_a =
        tensor::value_into_tensor_for(NAME, a).map_err(|_| error(&ERROR_INVALID_INPUT))?;
    let tensor_b =
        tensor::value_into_tensor_for(NAME, b).map_err(|_| error(&ERROR_INVALID_INPUT))?;
    evaluate_tensors(tensor_a, tensor_b, opts, loc_request)
}

async fn gather_if_gpu(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::GpuTensor(handle) => gpu_helpers::gather_value_async(&Value::GpuTensor(handle))
            .await
            .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}"))),
        other => Ok(other),
    }
}

fn evaluate_tensors(
    a: Tensor,
    b: Tensor,
    mut opts: IsMemberTolOptions,
    loc_request: LocRequest,
) -> BuiltinResult<IsMemberTolEvaluation> {
    if opts.tol.is_none() {
        opts.tol = Some(default_tolerance(a.numeric_dtype(), b.numeric_dtype()));
    }
    if opts.by_rows {
        evaluate_rows(a, b, opts, loc_request)
    } else {
        evaluate_elements(a, b, opts, loc_request)
    }
}

#[derive(Debug, Clone)]
struct IsMemberTolOptions {
    tol: Option<f64>,
    by_rows: bool,
    data_scale: Option<Vec<f64>>,
    output_all_indices: bool,
    typed_tolerance: bool,
    typed_data_scale: bool,
    logical_tolerance: bool,
    logical_data_scale: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum LocRequest {
    None,
    First,
    All,
}

#[cfg(test)]
fn parse_options(rest: &[Value]) -> BuiltinResult<IsMemberTolOptions> {
    parse_options_view(FunctionArgumentView::from_slice(rest))
}

fn parse_options_view(rest: FunctionArgumentView<'_>) -> BuiltinResult<IsMemberTolOptions> {
    let mut opts = IsMemberTolOptions {
        tol: None,
        by_rows: false,
        data_scale: None,
        output_all_indices: false,
        typed_tolerance: false,
        typed_data_scale: false,
        logical_tolerance: false,
        logical_data_scale: false,
    };

    let mut idx = 0usize;
    if let Some(first) = rest.first() {
        if option_name(first).is_none() {
            opts.typed_tolerance = is_typed_integer_value(first);
            opts.logical_tolerance = is_logical_value(first);
            opts.tol = Some(parse_positive_scalar(first, "tolerance")?);
            idx = 1;
        }
    }

    let remaining = rest.range(idx..)?;
    if !remaining.len().is_multiple_of(2) {
        return Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: name-value arguments must appear in pairs",
        ));
    }

    for pair in remaining.chunks_exact(2) {
        let name = option_name(&pair[0])
            .ok_or_else(|| {
                error_with(&ERROR_INVALID_ARGUMENT, "ismembertol: expected option name")
            })?
            .trim()
            .to_ascii_lowercase();
        match name.as_str() {
            "byrows" => opts.by_rows = parse_bool_option(&pair[1])?,
            "outputallindices" => opts.output_all_indices = parse_bool_option(&pair[1])?,
            "datascale" => {
                opts.typed_data_scale = is_typed_integer_value(&pair[1]);
                opts.logical_data_scale = is_logical_value(&pair[1]);
                opts.data_scale = Some(parse_data_scale(&pair[1])?);
            }
            other => {
                return Err(error_with(
                    &ERROR_INVALID_ARGUMENT,
                    format!("ismembertol: unknown option '{other}'"),
                ))
            }
        }
    }

    Ok(opts)
}

fn ensure_compatibility(a: &Value, b: &Value, opts: &IsMemberTolOptions) -> BuiltinResult<()> {
    for value in [a, b] {
        match value {
            Value::GpuTensor(handle) if super::is_unsupported_set_gpu_integer(handle) => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &GPU_WIDE_INTEGER_EXTENSION,
                    NAME,
                )?;
            }
            Value::GpuTensor(_) => {}
            _ if is_typed_integer_value(value) => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &HOST_INTEGER_DATA_EXTENSION,
                    NAME,
                )?;
            }
            _ if is_logical_value(value) => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &HOST_LOGICAL_DATA_EXTENSION,
                    NAME,
                )?;
            }
            _ => {}
        }
    }
    if opts.typed_tolerance || opts.typed_data_scale {
        crate::compatibility::ensure_builtin_extension_enabled(
            &TYPED_TOLERANCE_CONTROL_EXTENSION,
            NAME,
        )?;
    }
    if opts.logical_tolerance || opts.logical_data_scale {
        crate::compatibility::ensure_builtin_extension_enabled(
            &LOGICAL_TOLERANCE_CONTROL_EXTENSION,
            NAME,
        )?;
    }
    if super::set_output_provider(a, b).is_some() && (opts.by_rows || opts.output_all_indices) {
        crate::compatibility::ensure_builtin_extension_enabled(&GPU_OPTIONS_EXTENSION, NAME)?;
    }
    Ok(())
}

fn is_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(
            value,
            Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_integer_type(handle).is_some()
        )
}

fn is_logical_value(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(
            value,
            Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle)
        )
}

fn option_name(value: &Value) -> Option<String> {
    match value {
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            tensor::value_to_string(value)
        }
        _ => None,
    }
}

fn evaluate_elements(
    a: Tensor,
    b: Tensor,
    opts: IsMemberTolOptions,
    loc_request: LocRequest,
) -> BuiltinResult<IsMemberTolEvaluation> {
    let a_shape = a.shape().to_vec();
    let a_values = materialize_tolerance_values(a)?;
    let b_values = materialize_tolerance_values(b)?;
    let tol = opts.tol.expect("defaulted tolerance");
    let scale = opts
        .data_scale
        .as_ref()
        .map(|values| {
            if values.len() == 1 {
                Ok(values[0])
            } else {
                Err(error_with(
                    &ERROR_INVALID_ARGUMENT,
                    "ismembertol: DataScale must be scalar unless ByRows is true",
                ))
            }
        })
        .transpose()?
        .unwrap_or_else(|| default_element_scale(&a_values, &b_values));
    let threshold = tol * scale.abs();

    let mut mask_data = Vec::with_capacity(a_values.len());
    let mut loc_data = match loc_request {
        LocRequest::First => Vec::with_capacity(a_values.len()),
        LocRequest::None | LocRequest::All => Vec::new(),
    };
    let mut all_cells = match loc_request {
        LocRequest::All => Vec::with_capacity(a_values.len()),
        LocRequest::None | LocRequest::First => Vec::new(),
    };

    for &value in a_values.iter() {
        match loc_request {
            LocRequest::None => {
                mask_data.push(
                    if first_element_match(value, &b_values, threshold).is_some() {
                        1
                    } else {
                        0
                    },
                );
            }
            LocRequest::First => {
                let first = first_element_match(value, &b_values, threshold);
                mask_data.push(if first.is_some() { 1 } else { 0 });
                loc_data.push(first.unwrap_or(0) as f64);
            }
            LocRequest::All => {
                let matches = all_element_matches(value, &b_values, threshold);
                mask_data.push(if matches.is_empty() { 0 } else { 1 });
                all_cells.push(indices_cell(matches)?);
            }
        }
    }

    let mask = LogicalArray::new(mask_data, a_shape.clone())
        .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))?;
    let loc = match loc_request {
        LocRequest::None => None,
        LocRequest::First => Some(LocOutput::First(
            Tensor::new(loc_data, a_shape.clone())
                .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))?,
        )),
        LocRequest::All => Some(LocOutput::All(cell_array_from_linear_matches(
            all_cells, a_shape,
        )?)),
    };
    Ok(IsMemberTolEvaluation { mask, loc })
}

fn evaluate_rows(
    a: Tensor,
    b: Tensor,
    opts: IsMemberTolOptions,
    loc_request: LocRequest,
) -> BuiltinResult<IsMemberTolEvaluation> {
    let (rows_a, cols_a) = rows_cols(&a)?;
    let (rows_b, cols_b) = rows_cols(&b)?;
    if cols_a != cols_b {
        return Err(error(&ERROR_ROWS_COLUMN_MISMATCH));
    }
    let a_values = materialize_tolerance_values(a)?;
    let b_values = materialize_tolerance_values(b)?;
    let tol = opts.tol.expect("defaulted tolerance");
    let scales = row_scales(
        &a_values,
        rows_a,
        &b_values,
        rows_b,
        opts.data_scale.as_deref(),
        cols_a,
    )?;
    let thresholds: Vec<f64> = scales.iter().map(|scale| tol * scale.abs()).collect();

    let mut mask_data = vec![0u8; rows_a];
    let mut loc_data = match loc_request {
        LocRequest::First => vec![0.0f64; rows_a],
        LocRequest::None | LocRequest::All => Vec::new(),
    };
    let mut all_cells = match loc_request {
        LocRequest::All => Vec::with_capacity(rows_a),
        LocRequest::None | LocRequest::First => Vec::new(),
    };

    for row_a in 0..rows_a {
        match loc_request {
            LocRequest::None => {
                mask_data[row_a] = if first_row_match(
                    &a_values,
                    row_a,
                    rows_a,
                    &b_values,
                    rows_b,
                    cols_a,
                    &thresholds,
                )
                .is_some()
                {
                    1
                } else {
                    0
                };
            }
            LocRequest::First => {
                let first = first_row_match(
                    &a_values,
                    row_a,
                    rows_a,
                    &b_values,
                    rows_b,
                    cols_a,
                    &thresholds,
                );
                mask_data[row_a] = if first.is_some() { 1 } else { 0 };
                loc_data[row_a] = first.unwrap_or(0) as f64;
            }
            LocRequest::All => {
                let matches = all_row_matches(
                    &a_values,
                    row_a,
                    rows_a,
                    &b_values,
                    rows_b,
                    cols_a,
                    &thresholds,
                );
                mask_data[row_a] = if matches.is_empty() { 0 } else { 1 };
                all_cells.push(indices_cell(matches)?);
            }
        }
    }

    let shape = vec![rows_a, 1];
    let mask = LogicalArray::new(mask_data, shape.clone())
        .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))?;
    let loc = match loc_request {
        LocRequest::None => None,
        LocRequest::First => Some(LocOutput::First(
            Tensor::new(loc_data, shape)
                .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))?,
        )),
        LocRequest::All => Some(LocOutput::All(cell_array_from_linear_matches(
            all_cells, shape,
        )?)),
    };
    Ok(IsMemberTolEvaluation { mask, loc })
}

fn materialize_tolerance_values(tensor: Tensor) -> BuiltinResult<Vec<f64>> {
    // Tolerance and DataScale arithmetic have one intentional f64 computation domain. Native single and exact integer storage remain authoritative until this boundary.
    tensor
        .into_numeric_storage()
        .map(|storage| storage.materialize_f64())
        .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))
}

fn first_element_match(value: f64, candidates: &[f64], threshold: f64) -> Option<usize> {
    candidates.iter().enumerate().find_map(|(idx, &candidate)| {
        within_tolerance(value, candidate, threshold).then_some(idx + 1)
    })
}

fn all_element_matches(value: f64, candidates: &[f64], threshold: f64) -> Vec<usize> {
    candidates
        .iter()
        .enumerate()
        .filter_map(|(idx, &candidate)| {
            within_tolerance(value, candidate, threshold).then_some(idx + 1)
        })
        .collect()
}

fn first_row_match(
    a: &[f64],
    row_a: usize,
    rows_a: usize,
    b: &[f64],
    rows_b: usize,
    cols: usize,
    thresholds: &[f64],
) -> Option<usize> {
    (0..rows_b).find_map(|row_b| {
        rows_match(a, row_a, rows_a, b, row_b, rows_b, cols, thresholds).then_some(row_b + 1)
    })
}

fn all_row_matches(
    a: &[f64],
    row_a: usize,
    rows_a: usize,
    b: &[f64],
    rows_b: usize,
    cols: usize,
    thresholds: &[f64],
) -> Vec<usize> {
    (0..rows_b)
        .filter_map(|row_b| {
            rows_match(a, row_a, rows_a, b, row_b, rows_b, cols, thresholds).then_some(row_b + 1)
        })
        .collect()
}

fn rows_match(
    a: &[f64],
    row_a: usize,
    rows_a: usize,
    b: &[f64],
    row_b: usize,
    rows_b: usize,
    cols: usize,
    thresholds: &[f64],
) -> bool {
    for col in 0..cols {
        let threshold = thresholds[col];
        if threshold.is_infinite() {
            continue;
        }
        let lhs = a[row_a + col * rows_a];
        let rhs = b[row_b + col * rows_b];
        if !within_tolerance(lhs, rhs, threshold) {
            return false;
        }
    }
    true
}

fn within_tolerance(lhs: f64, rhs: f64, threshold: f64) -> bool {
    if lhs.is_nan() || rhs.is_nan() {
        return false;
    }
    if lhs == rhs {
        return true;
    }
    (lhs - rhs).abs() <= threshold
}

fn default_tolerance(a: NumericDType, b: NumericDType) -> f64 {
    if matches!(a, NumericDType::F32) || matches!(b, NumericDType::F32) {
        DEFAULT_TOL_SINGLE
    } else {
        DEFAULT_TOL_DOUBLE
    }
}

fn default_element_scale(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .chain(b.iter())
        .filter_map(|value| (!value.is_nan()).then_some(value.abs()))
        .fold(0.0, f64::max)
}

fn row_scales(
    a: &[f64],
    rows_a: usize,
    b: &[f64],
    rows_b: usize,
    supplied: Option<&[f64]>,
    cols: usize,
) -> BuiltinResult<Vec<f64>> {
    if let Some(values) = supplied {
        if values.len() == 1 {
            return Ok(vec![values[0]; cols]);
        }
        if values.len() == cols {
            return Ok(values.to_vec());
        }
        return Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: DataScale vector length must match the number of columns",
        ));
    }

    let mut scales = vec![0.0f64; cols];
    for (col, scale) in scales.iter_mut().enumerate() {
        for row in 0..rows_a {
            let value = a[row + col * rows_a];
            if !value.is_nan() {
                *scale = (*scale).max(value.abs());
            }
        }
        for row in 0..rows_b {
            let value = b[row + col * rows_b];
            if !value.is_nan() {
                *scale = (*scale).max(value.abs());
            }
        }
    }
    Ok(scales)
}

fn rows_cols(tensor: &Tensor) -> BuiltinResult<(usize, usize)> {
    match tensor.shape() {
        [] => Ok((1, 1)),
        [extent] => Ok((*extent, 1)),
        [rows, cols] => Ok((*rows, *cols)),
        _ => Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: ByRows requires 2-D arrays",
        )),
    }
}

fn indices_cell(indices: Vec<usize>) -> BuiltinResult<Value> {
    if indices.is_empty() {
        return Ok(Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).map_err(
            |e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")),
        )?));
    }
    let data = indices
        .into_iter()
        .map(|idx| idx as f64)
        .collect::<Vec<_>>();
    let len = data.len();
    Tensor::new(data, vec![len, 1])
        .map(Value::Tensor)
        .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))
}

fn cell_array_from_linear_matches(
    cells_column_major: Vec<Value>,
    shape: Vec<usize>,
) -> BuiltinResult<CellArray> {
    let cells = if shape.len() == 2 && shape[0] > 1 && shape[1] > 1 {
        let rows = shape[0];
        let cols = shape[1];
        let mut row_major = Vec::with_capacity(cells_column_major.len());
        for row in 0..rows {
            for col in 0..cols {
                row_major.push(cells_column_major[row + col * rows].clone());
            }
        }
        row_major
    } else {
        cells_column_major
    };
    CellArray::new_with_shape(cells, shape)
        .map_err(|e| error_with(&ERROR_INTERNAL, format!("{NAME}: {e}")))
}

fn parse_positive_scalar(value: &Value, label: &str) -> BuiltinResult<f64> {
    let scalar = numeric_scalar(value).ok_or_else(|| {
        error_with(
            &ERROR_INVALID_ARGUMENT,
            format!("ismembertol: {label} must be a positive real scalar"),
        )
    })?;
    if !scalar.is_finite() || scalar <= 0.0 {
        return Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            format!("ismembertol: {label} must be a positive real scalar"),
        ));
    }
    Ok(scalar)
}

fn parse_bool_option(value: &Value) -> BuiltinResult<bool> {
    match numeric_scalar(value) {
        Some(0.0) => Ok(false),
        Some(1.0) => Ok(true),
        _ => Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: boolean options must be true/false or 0/1",
        )),
    }
}

fn parse_data_scale(value: &Value) -> BuiltinResult<Vec<f64>> {
    match value {
        Value::Num(n) => validate_data_scale(vec![*n]),
        Value::Int(i) => validate_data_scale(vec![i.to_f64()]),
        Value::Bool(flag) => validate_data_scale(vec![if *flag { 1.0 } else { 0.0 }]),
        Value::Tensor(tensor) => validate_data_scale(tensor::tensor_values_f64(tensor)),
        Value::LogicalArray(logical) => validate_data_scale(
            logical
                .data
                .iter()
                .map(|&v| if v != 0 { 1.0 } else { 0.0 })
                .collect(),
        ),
        _ => Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: DataScale must be a numeric scalar or vector",
        )),
    }
}

fn validate_data_scale(values: Vec<f64>) -> BuiltinResult<Vec<f64>> {
    if values.is_empty() || values.iter().any(|value| value.is_nan() || *value < 0.0) {
        return Err(error_with(
            &ERROR_INVALID_ARGUMENT,
            "ismembertol: DataScale values must be non-negative or Inf",
        ));
    }
    Ok(values)
}

fn numeric_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(n) => Some(*n),
        Value::Int(i) => Some(i.to_f64()),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Tensor(t) if tensor::is_scalar_tensor(t) => {
            tensor::tensor_values_f64(t).first().copied()
        }
        Value::LogicalArray(logical) if logical.data.len() == 1 => {
            Some(if logical.data[0] != 0 { 1.0 } else { 0.0 })
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct IsMemberTolEvaluation {
    mask: LogicalArray,
    loc: Option<LocOutput>,
}

#[derive(Debug, Clone)]
enum LocOutput {
    First(Tensor),
    All(CellArray),
}

impl IsMemberTolEvaluation {
    pub fn into_mask_value(self) -> Value {
        logical_array_into_value(self.mask)
    }

    pub fn mask_value(&self) -> Value {
        logical_array_into_value(self.mask.clone())
    }

    pub fn into_pair(self) -> (Value, Value) {
        let mask = logical_array_into_value(self.mask);
        let loc = match self.loc.expect("LocB was not requested") {
            LocOutput::First(tensor) => tensor::tensor_into_value(tensor),
            LocOutput::All(cell) => Value::Cell(cell),
        };
        (mask, loc)
    }
}

fn logical_array_into_value(logical: LogicalArray) -> Value {
    if logical.data.len() == 1 {
        Value::Bool(logical.data[0] != 0)
    } else {
        Value::LogicalArray(logical)
    }
}

fn error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    error_with(error, error.message)
}

fn error_with(error: &'static BuiltinErrorDescriptor, message: impl Into<String>) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn internal_error_from_string(message: String) -> RuntimeError {
    error_with(&ERROR_INTERNAL, message)
}

#[cfg(test)]
mod tests;
