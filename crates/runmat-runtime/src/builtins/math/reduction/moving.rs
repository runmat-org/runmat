//! MATLAB-compatible moving-window numeric reductions.

use std::cmp::Ordering;

use runmat_accelerate_api::{
    GpuTensorHandle, GpuTensorStorage, ProviderMovingWindowEndpoints, ProviderMovingWindowOp,
    ProviderMovingWindowRequest, ProviderNanMode, ProviderStdNormalization,
};
use runmat_builtins::{
    BuiltinErrorDescriptor, BuiltinExtensionDescriptor,
    MOVING_WINDOW_ERROR_INTERNAL as ERROR_INTERNAL,
    MOVING_WINDOW_ERROR_INVALID_ARGUMENT as ERROR_INVALID_ARGUMENT,
    MOVING_WINDOW_ERROR_INVALID_INPUT as ERROR_INVALID_INPUT,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    ComplexTensor, IntValue, IntegerStorage, NumericScalar, NumericStorage, Tensor, Value,
};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::tensor;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

mod admission;
mod arguments;
mod complex;
mod dispatch;
mod keywords;
mod provider;
mod provider_shape;

pub mod movsum {
    use super::*;
    pub use runmat_builtins::{
        MOVSUM_DESCRIPTOR as DESCRIPTOR, MOVSUM_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVSUM_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movsum",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movsum"
    )]
    pub(crate) async fn movsum_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movsum",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movsum", MovingOp::Sum, args).await
    }
}

pub mod movmean {
    use super::*;
    pub use runmat_builtins::{
        MOVMEAN_DESCRIPTOR as DESCRIPTOR, MOVMEAN_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVMEAN_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movmean",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movmean"
    )]
    pub(crate) async fn movmean_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movmean",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movmean", MovingOp::Mean, args).await
    }
}

pub mod movprod {
    use super::*;
    pub use runmat_builtins::{
        MOVPROD_DESCRIPTOR as DESCRIPTOR, MOVPROD_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVPROD_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movprod",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movprod"
    )]
    pub(crate) async fn movprod_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movprod",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movprod", MovingOp::Prod, args).await
    }
}

pub mod movmin {
    use super::*;
    pub use runmat_builtins::{
        MOVMIN_DESCRIPTOR as DESCRIPTOR, MOVMIN_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVMIN_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movmin",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movmin"
    )]
    pub(crate) async fn movmin_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movmin",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movmin", MovingOp::Min, args).await
    }
}

pub mod movmax {
    use super::*;
    pub use runmat_builtins::{
        MOVMAX_DESCRIPTOR as DESCRIPTOR, MOVMAX_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVMAX_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movmax",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movmax"
    )]
    pub(crate) async fn movmax_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movmax",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movmax", MovingOp::Max, args).await
    }
}

pub mod movmedian {
    use super::*;
    pub use runmat_builtins::{
        MOVMEDIAN_DESCRIPTOR as DESCRIPTOR,
        MOVMEDIAN_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVMEDIAN_GPU_LARGE_WINDOW_EXTENSION as GPU_LARGE_WINDOW_EXTENSION,
        MOVMEDIAN_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
    };
    #[runtime_builtin(
        name = "movmedian",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movmedian"
    )]
    pub(crate) async fn movmedian_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movmedian",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movmedian", MovingOp::Median, args).await
    }
}

pub mod movstd {
    use super::*;
    pub use runmat_builtins::{
        MOVSTD_DESCRIPTOR as DESCRIPTOR, MOVSTD_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVSTD_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
        MOVSTD_TYPED_INTEGER_CONTROL_EXTENSION as TYPED_INTEGER_CONTROL_EXTENSION,
    };
    #[runtime_builtin(
        name = "movstd",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movstd"
    )]
    pub(crate) async fn movstd_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movstd",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movstd", MovingOp::Std, args).await
    }
}

pub mod movvar {
    use super::*;
    pub use runmat_builtins::{
        MOVVAR_DESCRIPTOR as DESCRIPTOR, MOVVAR_ERROR_TOO_MANY_OUTPUTS as ERROR_TOO_MANY_OUTPUTS,
        MOVVAR_GPU_SAMPLE_POINTS_EXTENSION as GPU_SAMPLE_POINTS_EXTENSION,
        MOVVAR_TYPED_INTEGER_CONTROL_EXTENSION as TYPED_INTEGER_CONTROL_EXTENSION,
    };
    #[runtime_builtin(
        name = "movvar",
        binding_variant = "default",
        context = true,
        builtin_path = "crate::builtins::math::reduction::moving::movvar"
    )]
    pub(crate) async fn movvar_builtin(
        runtime: Option<crate::context::RuntimeContext>,
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        crate::output_count::validate_fixed_outputs(
            &DESCRIPTOR,
            &ERROR_TOO_MANY_OUTPUTS,
            "movvar",
        )?;
        super::dispatch::moving_builtin(runtime.as_ref(), "movvar", MovingOp::Var, args).await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MovingOp {
    Sum,
    Mean,
    Prod,
    Min,
    Max,
    Median,
    Std,
    Var,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NanMode {
    Include,
    Omit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Endpoints {
    Shrink,
    Discard,
    FillDefault,
    Fill(NumericScalar),
}

#[derive(Clone, Debug)]
struct ParsedMoving {
    window: WindowSpec,
    dim: Option<usize>,
    nan_mode: NanMode,
    endpoints: Endpoints,
    sample_points: Option<Vec<f64>>,
    normalization: VarianceNormalization,
}

#[cfg(test)]
#[path = "moving/owning_tests.rs"]
mod owning_tests;

#[cfg(test)]
#[path = "moving/admission_tests.rs"]
mod admission_tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarianceNormalization {
    Sample,
    Population,
}

#[derive(Clone, Copy, Debug)]
enum WindowSpec {
    Counts { before: usize, after: usize },
    Span { before: f64, after: f64 },
}

#[derive(Clone, Copy, Debug)]
struct CountWindow {
    start: usize,
    end: usize,
    fill_count: usize,
}

impl WindowSpec {
    fn count_radius(self) -> Option<(usize, usize)> {
        match self {
            WindowSpec::Counts { before, after } => Some((before, after)),
            WindowSpec::Span { .. } => None,
        }
    }

    fn checked_count_len(self, name: &'static str) -> BuiltinResult<Option<usize>> {
        match self {
            WindowSpec::Counts { before, after } => before
                .checked_add(after)
                .and_then(|sum| sum.checked_add(1))
                .map(Some)
                .ok_or_else(|| invalid_argument(name, format!("{name}: window length overflow"))),
            WindowSpec::Span { .. } => Ok(None),
        }
    }
}

impl MovingOp {
    fn default_nan_mode(self) -> NanMode {
        match self {
            MovingOp::Min | MovingOp::Max => NanMode::Omit,
            MovingOp::Sum
            | MovingOp::Mean
            | MovingOp::Prod
            | MovingOp::Median
            | MovingOp::Std
            | MovingOp::Var => NanMode::Include,
        }
    }

    fn default_fill(self) -> f64 {
        match self {
            MovingOp::Min => f64::INFINITY,
            MovingOp::Max => f64::NEG_INFINITY,
            MovingOp::Sum
            | MovingOp::Mean
            | MovingOp::Prod
            | MovingOp::Median
            | MovingOp::Std
            | MovingOp::Var => f64::NAN,
        }
    }

    fn uses_variance_normalization(self) -> bool {
        matches!(self, MovingOp::Std | MovingOp::Var)
    }

    fn provider_op(self) -> Option<ProviderMovingWindowOp> {
        match self {
            MovingOp::Sum => Some(ProviderMovingWindowOp::Sum),
            MovingOp::Mean => Some(ProviderMovingWindowOp::Mean),
            MovingOp::Prod => Some(ProviderMovingWindowOp::Prod),
            MovingOp::Min => Some(ProviderMovingWindowOp::Min),
            MovingOp::Max => Some(ProviderMovingWindowOp::Max),
            MovingOp::Median => Some(ProviderMovingWindowOp::Median),
            MovingOp::Std => Some(ProviderMovingWindowOp::Std),
            MovingOp::Var => Some(ProviderMovingWindowOp::Var),
        }
    }
}

fn is_real_typed_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(
            value,
            Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_integer_type(handle).is_some()
        )
}

fn stdvar_typed_integer_control_extension(op: MovingOp) -> &'static BuiltinExtensionDescriptor {
    match op {
        MovingOp::Std => &movstd::TYPED_INTEGER_CONTROL_EXTENSION,
        MovingOp::Var => &movvar::TYPED_INTEGER_CONTROL_EXTENSION,
        _ => unreachable!("only moving dispersion operations have typed integer controls"),
    }
}

fn gpu_sample_points_extension(op: MovingOp) -> &'static BuiltinExtensionDescriptor {
    match op {
        MovingOp::Sum => &movsum::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Mean => &movmean::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Prod => &movprod::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Min => &movmin::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Max => &movmax::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Median => &movmedian::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Std => &movstd::GPU_SAMPLE_POINTS_EXTENSION,
        MovingOp::Var => &movvar::GPU_SAMPLE_POINTS_EXTENSION,
    }
}

fn provider_endpoints(op: MovingOp, endpoints: Endpoints) -> ProviderMovingWindowEndpoints {
    match endpoints {
        Endpoints::Shrink => ProviderMovingWindowEndpoints::Shrink,
        Endpoints::Discard => ProviderMovingWindowEndpoints::Discard,
        Endpoints::FillDefault => ProviderMovingWindowEndpoints::Fill(op.default_fill()),
        Endpoints::Fill(value) => ProviderMovingWindowEndpoints::Fill(value.materialize_f64()),
    }
}

fn provider_nan_mode(mode: NanMode) -> ProviderNanMode {
    match mode {
        NanMode::Include => ProviderNanMode::Include,
        NanMode::Omit => ProviderNanMode::Omit,
    }
}

fn provider_normalization(normalization: VarianceNormalization) -> ProviderStdNormalization {
    match normalization {
        VarianceNormalization::Sample => ProviderStdNormalization::Sample,
        VarianceNormalization::Population => ProviderStdNormalization::Population,
    }
}

fn moving_real(
    name: &'static str,
    op: MovingOp,
    tensor: Tensor,
    parsed: &ParsedMoving,
) -> BuiltinResult<Tensor> {
    let dim = parsed
        .dim
        .unwrap_or_else(|| default_dimension(tensor.shape()));
    if dim == 0 {
        return Err(invalid_argument(
            name,
            format!("{name}: dimension must be >= 1"),
        ));
    }
    let input_shape = shape_with_trailing_singletons(tensor.shape(), dim);
    let shape = output_shape(name, &input_shape, dim, parsed)?;
    let count = checked_element_count(name, &shape)?;
    let dim_index = dim - 1;
    let axis_len = input_shape[dim_index];
    validate_sample_points_len(name, axis_len, parsed)?;
    let stride_before = checked_product(name, &input_shape[..dim_index])?;
    let stride_after = checked_product(name, &input_shape[dim..])?;
    let out_axis = shape[dim_index];
    let dtype = tensor.numeric_dtype();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|error| internal(name, error))?;
    let (input, output_is_double) = match storage.into_integer_storage() {
        Ok(integer) if matches!(op, MovingOp::Min | MovingOp::Max | MovingOp::Median) => {
            return moving_integer_exact(name, op, integer, input_shape, shape, dim, parsed);
        }
        Ok(integer) => (
            NumericStorage::from_integer_storage(integer).materialize_f64(),
            true,
        ),
        Err(floating) => (floating.materialize_f64(), false),
    };
    let mut output = vec![0.0; count];

    for after in 0..stride_after {
        for out_pos in 0..out_axis {
            let center = source_center(name, out_pos, parsed)?;
            let sample_positions = sample_window_positions(name, center, axis_len, parsed)?;
            let count_window = if sample_positions.is_none() {
                Some(count_window(name, center, axis_len, parsed)?)
            } else {
                None
            };
            let capacity = sample_positions
                .as_ref()
                .map(Vec::len)
                .or_else(|| count_window.map(|window| window.end - window.start))
                .unwrap_or(0);
            let mut values = Vec::with_capacity(capacity);
            for before in 0..stride_before {
                let out_idx = before + out_pos * stride_before + after * stride_before * out_axis;
                values.clear();
                let mut saw_nan = false;
                if let Some(positions) = sample_positions.as_ref() {
                    for &pos in positions {
                        let idx = before + pos * stride_before + after * stride_before * axis_len;
                        let value = input[idx];
                        if value.is_nan() {
                            if parsed.nan_mode == NanMode::Include {
                                saw_nan = true;
                                break;
                            }
                            continue;
                        }
                        values.push(value);
                    }
                    output[out_idx] =
                        reduce_real_window(op, &values, saw_nan, parsed.normalization);
                    continue;
                }

                let window = count_window.expect("count window computed");
                for pos in window.start..window.end {
                    let idx = before + pos * stride_before + after * stride_before * axis_len;
                    let value = input[idx];
                    if value.is_nan() {
                        if parsed.nan_mode == NanMode::Include {
                            saw_nan = true;
                            break;
                        }
                        continue;
                    }
                    values.push(value);
                }
                output[out_idx] = reduce_real_window_with_fill(
                    op,
                    &values,
                    saw_nan,
                    fill_value(op, parsed, window.fill_count),
                    parsed.nan_mode,
                    parsed.normalization,
                );
            }
        }
    }

    if output_is_double {
        Tensor::new(output, shape).map_err(|err| internal(name, err))
    } else {
        Tensor::new_with_dtype(output, shape, dtype).map_err(|err| internal(name, err))
    }
}

fn moving_integer_exact(
    name: &'static str,
    op: MovingOp,
    storage: IntegerStorage,
    input_shape: Vec<usize>,
    shape: Vec<usize>,
    dim: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<Tensor> {
    debug_assert!(matches!(
        op,
        MovingOp::Min | MovingOp::Max | MovingOp::Median
    ));
    let count = checked_element_count(name, &shape)?;
    let dim_index = dim - 1;
    let axis_len = input_shape[dim_index];
    let stride_before = checked_product(name, &input_shape[..dim_index])?;
    let stride_after = checked_product(name, &input_shape[dim..])?;
    let out_axis = shape[dim_index];
    let mut output = Vec::with_capacity(count);

    for after in 0..stride_after {
        for out_pos in 0..out_axis {
            let center = source_center(name, out_pos, parsed)?;
            let sample_positions = sample_window_positions(name, center, axis_len, parsed)?;
            let count_window = if sample_positions.is_none() {
                Some(count_window(name, center, axis_len, parsed)?)
            } else {
                None
            };
            let capacity = sample_positions
                .as_ref()
                .map(Vec::len)
                .or_else(|| count_window.map(|window| window.end - window.start))
                .unwrap_or(0);
            let fill = count_window
                .and_then(|window| integer_fill_value(&storage, op, parsed, window.fill_count));
            for before in 0..stride_before {
                let mut values = Vec::with_capacity(capacity);
                if let Some(positions) = sample_positions.as_ref() {
                    for &pos in positions {
                        let index = before + pos * stride_before + after * stride_before * axis_len;
                        values.push(
                            storage
                                .value_at(index)
                                .expect("validated integer moving-window index"),
                        );
                    }
                } else {
                    let window = count_window.expect("count window computed");
                    for pos in window.start..window.end {
                        let index = before + pos * stride_before + after * stride_before * axis_len;
                        values.push(
                            storage
                                .value_at(index)
                                .expect("validated integer moving-window index"),
                        );
                    }
                }
                output.push(reduce_integer_window(op, &values, fill.as_ref()));
            }
        }
    }

    Tensor::new_integer(
        storage
            .from_same_class_values(output)
            .map_err(|error| internal(name, error))?,
        shape,
    )
    .map_err(|error| internal(name, error))
}

fn integer_fill_value(
    storage: &IntegerStorage,
    op: MovingOp,
    parsed: &ParsedMoving,
    count: usize,
) -> Option<(IntValue, usize)> {
    if count == 0 {
        return None;
    }
    match parsed.endpoints {
        Endpoints::FillDefault => Some((storage.cast_f64_assignment(op.default_fill()), count)),
        Endpoints::Fill(value) => Some((
            match value.into_int_value() {
                Some(integer) => storage.cast_exact_assignment(&integer),
                None => storage.cast_f64_assignment(value.materialize_f64()),
            },
            count,
        )),
        Endpoints::Shrink | Endpoints::Discard => None,
    }
}

fn reduce_integer_window(
    op: MovingOp,
    values: &[IntValue],
    fill: Option<&(IntValue, usize)>,
) -> IntValue {
    match op {
        MovingOp::Min => values
            .iter()
            .chain(fill.map(|(value, _)| value))
            .min_by(|left, right| super::median::compare_same_class_integer(left, right))
            .expect("integer moving minimum window is nonempty")
            .clone(),
        MovingOp::Max => values
            .iter()
            .chain(fill.map(|(value, _)| value))
            .max_by(|left, right| super::median::compare_same_class_integer(left, right))
            .expect("integer moving maximum window is nonempty")
            .clone(),
        MovingOp::Median => integer_median_with_fill(values, fill),
        _ => unreachable!("exact integer moving path only serves min, max, and median"),
    }
}

fn integer_median_with_fill(values: &[IntValue], fill: Option<&(IntValue, usize)>) -> IntValue {
    let mut sorted = values.to_vec();
    sorted.sort_by(super::median::compare_same_class_integer);
    let Some((fill, fill_count)) = fill else {
        return super::median::integer_median_from_sorted(&sorted);
    };
    if *fill_count == 0 {
        return super::median::integer_median_from_sorted(&sorted);
    }
    let total = sorted.len() + *fill_count;
    let middle = total / 2;
    if total % 2 == 1 {
        return kth_integer_with_repeated_fill(&sorted, fill, *fill_count, middle);
    }
    let lower = kth_integer_with_repeated_fill(&sorted, fill, *fill_count, middle - 1);
    let upper = kth_integer_with_repeated_fill(&sorted, fill, *fill_count, middle);
    super::median::integer_median_from_sorted(&[lower, upper])
}

fn kth_integer_with_repeated_fill(
    sorted: &[IntValue],
    fill: &IntValue,
    fill_count: usize,
    index: usize,
) -> IntValue {
    let less = sorted.partition_point(|value| {
        super::median::compare_same_class_integer(value, fill) == Ordering::Less
    });
    let equal = sorted[less..].partition_point(|value| {
        super::median::compare_same_class_integer(value, fill) == Ordering::Equal
    });
    if index < less {
        sorted[index].clone()
    } else if index < less + equal + fill_count {
        fill.clone()
    } else {
        sorted[index - fill_count].clone()
    }
}

fn complex_tensor_into_value(tensor: ComplexTensor) -> Value {
    if tensor::is_scalar_complex_tensor(&tensor) && tensor.integer_storage().is_none() {
        let value = tensor::complex_tensor_value_complex64(&tensor, 0);
        Value::Complex(value.re, value.im)
    } else {
        Value::ComplexTensor(tensor)
    }
}

fn reduce_real_window(
    op: MovingOp,
    values: &[f64],
    saw_nan: bool,
    normalization: VarianceNormalization,
) -> f64 {
    if saw_nan {
        return f64::NAN;
    }
    if values.is_empty() {
        return match op {
            MovingOp::Sum => 0.0,
            MovingOp::Prod => 1.0,
            MovingOp::Mean
            | MovingOp::Min
            | MovingOp::Max
            | MovingOp::Median
            | MovingOp::Std
            | MovingOp::Var => f64::NAN,
        };
    }
    match op {
        MovingOp::Sum => values.iter().sum(),
        MovingOp::Mean => values.iter().sum::<f64>() / values.len() as f64,
        MovingOp::Prod => values.iter().product(),
        MovingOp::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        MovingOp::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        MovingOp::Median => median(values),
        MovingOp::Var => variance_real(values, normalization),
        MovingOp::Std => variance_real(values, normalization).sqrt(),
    }
}

fn reduce_real_window_with_fill(
    op: MovingOp,
    values: &[f64],
    saw_nan: bool,
    fill: Option<(f64, usize)>,
    nan_mode: NanMode,
    normalization: VarianceNormalization,
) -> f64 {
    let Some((fill, fill_count)) = fill else {
        return reduce_real_window(op, values, saw_nan, normalization);
    };
    if fill_count == 0 {
        return reduce_real_window(op, values, saw_nan, normalization);
    }
    if saw_nan || (fill.is_nan() && nan_mode == NanMode::Include) {
        return f64::NAN;
    }
    if fill.is_nan() && nan_mode == NanMode::Omit {
        return reduce_real_window(op, values, false, normalization);
    }
    match op {
        MovingOp::Sum => values.iter().sum::<f64>() + fill * fill_count as f64,
        MovingOp::Mean => {
            (values.iter().sum::<f64>() + fill * fill_count as f64)
                / (values.len() + fill_count) as f64
        }
        MovingOp::Prod => values.iter().product::<f64>() * fill.powf(fill_count as f64),
        MovingOp::Min => values
            .iter()
            .copied()
            .chain(std::iter::once(fill))
            .fold(f64::INFINITY, f64::min),
        MovingOp::Max => values
            .iter()
            .copied()
            .chain(std::iter::once(fill))
            .fold(f64::NEG_INFINITY, f64::max),
        MovingOp::Median => median_with_fill(values, fill, fill_count),
        MovingOp::Var => variance_real_with_fill(values, fill, fill_count, normalization),
        MovingOp::Std => variance_real_with_fill(values, fill, fill_count, normalization).sqrt(),
    }
}

fn variance_denominator(n: usize, normalization: VarianceNormalization) -> f64 {
    match normalization {
        VarianceNormalization::Population => n as f64,
        VarianceNormalization::Sample if n > 1 => (n - 1) as f64,
        VarianceNormalization::Sample => n as f64,
    }
}

fn variance_real(values: &[f64], normalization: VarianceNormalization) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut acc = RealVarianceAccumulator::default();
    for value in values {
        acc.push(*value);
    }
    acc.finish(normalization)
}

fn variance_real_with_fill(
    values: &[f64],
    fill: f64,
    fill_count: usize,
    normalization: VarianceNormalization,
) -> f64 {
    let n = values.len() + fill_count;
    if n == 0 {
        return f64::NAN;
    }
    let mut acc = RealVarianceAccumulator::default();
    for value in values {
        acc.push(*value);
    }
    acc.merge_repeated(fill, fill_count);
    acc.finish(normalization)
}

#[derive(Default)]
struct RealVarianceAccumulator {
    n: usize,
    mean: f64,
    m2: f64,
}

impl RealVarianceAccumulator {
    fn push(&mut self, value: f64) {
        self.n += 1;
        let delta = value - self.mean;
        self.mean += delta / self.n as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn merge_repeated(&mut self, value: f64, count: usize) {
        if count == 0 {
            return;
        }
        if self.n == 0 {
            self.n = count;
            self.mean = value;
            self.m2 = 0.0;
            return;
        }
        let total = self.n + count;
        let delta = value - self.mean;
        self.mean += delta * (count as f64 / total as f64);
        self.m2 += delta * delta * (self.n as f64 * count as f64 / total as f64);
        self.n = total;
    }

    fn finish(self, normalization: VarianceNormalization) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        self.m2 / variance_denominator(self.n, normalization)
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

fn median_with_fill(values: &[f64], fill: f64, fill_count: usize) -> f64 {
    if fill_count == 0 {
        return median(values);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let total = sorted.len() + fill_count;
    if total == 0 {
        return f64::NAN;
    }
    let mid = total / 2;
    if total % 2 == 1 {
        kth_with_repeated_fill(&sorted, fill, fill_count, mid)
    } else {
        (kth_with_repeated_fill(&sorted, fill, fill_count, mid - 1)
            + kth_with_repeated_fill(&sorted, fill, fill_count, mid))
            / 2.0
    }
}

fn kth_with_repeated_fill(sorted: &[f64], fill: f64, fill_count: usize, k: usize) -> f64 {
    let less = sorted.partition_point(|value| *value < fill);
    let equal = sorted[less..].partition_point(|value| *value == fill);
    if k < less {
        sorted[k]
    } else if k < less + equal + fill_count {
        fill
    } else {
        sorted[k - fill_count]
    }
}

fn source_center(
    name: &'static str,
    out_pos: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<usize> {
    match parsed.endpoints {
        Endpoints::Discard => {
            let Some((before, _)) = parsed.window.count_radius() else {
                return Ok(out_pos);
            };
            out_pos
                .checked_add(before)
                .ok_or_else(|| invalid_argument(name, format!("{name}: window index overflow")))
        }
        Endpoints::Shrink | Endpoints::FillDefault | Endpoints::Fill(_) => Ok(out_pos),
    }
}

fn fill_value(op: MovingOp, parsed: &ParsedMoving, fill_count: usize) -> Option<(f64, usize)> {
    if fill_count == 0 {
        return None;
    }
    match parsed.endpoints {
        Endpoints::FillDefault => Some((op.default_fill(), fill_count)),
        Endpoints::Fill(value) => Some((value.materialize_f64(), fill_count)),
        Endpoints::Shrink | Endpoints::Discard => None,
    }
}

fn count_window(
    name: &'static str,
    center: usize,
    axis_len: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<CountWindow> {
    let Some((before, after)) = parsed.window.count_radius() else {
        return Err(invalid_argument(
            name,
            format!("{name}: sample points are required for duration windows"),
        ));
    };
    let start = center as i128 - before as i128;
    let end = center as i128 + after as i128;
    let in_start = start.max(0).min(axis_len as i128) as usize;
    let in_end = end
        .checked_add(1)
        .ok_or_else(|| invalid_argument(name, format!("{name}: window index overflow")))?
        .max(0)
        .min(axis_len as i128) as usize;
    let fill_count = match parsed.endpoints {
        Endpoints::FillDefault | Endpoints::Fill(_) => {
            let before_missing = if start < 0 { (-start) as usize } else { 0 };
            let after_missing = if end >= axis_len as i128 {
                (end - axis_len as i128 + 1) as usize
            } else {
                0
            };
            before_missing
                .checked_add(after_missing)
                .ok_or_else(|| invalid_argument(name, format!("{name}: window length overflow")))?
        }
        Endpoints::Shrink | Endpoints::Discard => 0,
    };
    Ok(CountWindow {
        start: in_start,
        end: in_end,
        fill_count,
    })
}

fn sample_window_positions(
    name: &'static str,
    center: usize,
    axis_len: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<Option<Vec<usize>>> {
    let Some(sample_points) = parsed.sample_points.as_ref() else {
        return Ok(None);
    };
    if center >= axis_len || center >= sample_points.len() {
        return Err(invalid_argument(
            name,
            format!("{name}: sample point center is outside the selected dimension"),
        ));
    }
    let WindowSpec::Span { before, after } = parsed.window else {
        return Err(invalid_argument(
            name,
            format!("{name}: SamplePoints requires a distance window"),
        ));
    };
    let center_point = sample_points[center];
    let lower = center_point - before;
    let upper = center_point + after;
    Ok(Some(
        sample_points
            .iter()
            .enumerate()
            .filter_map(|(idx, point)| {
                if *point >= lower && *point <= upper {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect(),
    ))
}

fn shape_with_trailing_singletons(shape: &[usize], dim: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    if dim > out.len() {
        out.resize(dim, 1);
    }
    out
}

fn validate_sample_points_len(
    name: &'static str,
    axis_len: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<()> {
    if let Some(points) = parsed.sample_points.as_ref() {
        if points.len() != axis_len {
            return Err(invalid_argument(
                name,
                format!("{name}: SamplePoints length must match the selected dimension length"),
            ));
        }
    }
    Ok(())
}

fn output_shape(
    name: &'static str,
    input_shape: &[usize],
    dim: usize,
    parsed: &ParsedMoving,
) -> BuiltinResult<Vec<usize>> {
    let mut shape = input_shape.to_vec();
    if dim == 0 {
        return Ok(shape);
    }
    if matches!(parsed.endpoints, Endpoints::Discard) {
        let Some((before, after)) = parsed.window.count_radius() else {
            return Err(invalid_argument(
                name,
                format!("{name}: Endpoints 'discard' is not supported with SamplePoints"),
            ));
        };
        let axis = shape[dim - 1];
        let trim = before
            .checked_add(after)
            .ok_or_else(|| invalid_argument(name, format!("{name}: window length overflow")))?;
        shape[dim - 1] = axis.saturating_sub(trim);
    }
    checked_element_count(name, &shape)?;
    Ok(shape)
}

fn scalar_numeric(value: &Value) -> Option<NumericScalar> {
    match value {
        Value::Num(n) => Some(NumericScalar::F64(*n)),
        Value::Int(i) => Some(i.clone().into()),
        Value::Bool(b) => Some(NumericScalar::F64(if *b { 1.0 } else { 0.0 })),
        Value::Tensor(t) if tensor::is_scalar_tensor(t) => t.numeric_value_at(0),
        Value::LogicalArray(l) if l.data.len() == 1 => {
            Some(NumericScalar::F64(if l.data[0] != 0 { 1.0 } else { 0.0 }))
        }
        _ => None,
    }
}

fn positive_integer(name: &'static str, raw: f64, what: &str) -> BuiltinResult<usize> {
    let value = nonnegative_integer(name, raw, what)?;
    if value == 0 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be positive"),
        ));
    }
    Ok(value)
}

fn positive_integer_value(
    name: &'static str,
    value: &IntValue,
    what: &str,
) -> BuiltinResult<usize> {
    let value = nonnegative_integer_value(name, value, what)?;
    if value == 0 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be positive"),
        ));
    }
    Ok(value)
}

fn nonnegative_integer_value(
    name: &'static str,
    value: &IntValue,
    what: &str,
) -> BuiltinResult<usize> {
    value.try_to_usize().ok_or_else(|| {
        invalid_argument(
            name,
            format!("{name}: {what} must be a nonnegative integer"),
        )
    })
}

fn nonnegative_integer(name: &'static str, raw: f64, what: &str) -> BuiltinResult<usize> {
    if !raw.is_finite() {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be finite"),
        ));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > 1e-9 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be an integer"),
        ));
    }
    if rounded < 0.0 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be nonnegative"),
        ));
    }
    if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} is too large"),
        ));
    }
    Ok(rounded as usize)
}

fn positive_span(name: &'static str, raw: f64, what: &str) -> BuiltinResult<f64> {
    let value = nonnegative_span(name, raw, what)?;
    if value <= 0.0 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be positive"),
        ));
    }
    Ok(value)
}

fn nonnegative_span(name: &'static str, raw: f64, what: &str) -> BuiltinResult<f64> {
    if !raw.is_finite() {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be finite"),
        ));
    }
    if raw < 0.0 {
        return Err(invalid_argument(
            name,
            format!("{name}: {what} must be nonnegative"),
        ));
    }
    Ok(raw)
}

fn value_as_string(name: &'static str, value: &Value) -> BuiltinResult<Option<String>> {
    Ok(match value {
        Value::String(runmat_value::StringElement::Text(s)) => Some(s.as_str().to_owned()),
        Value::StringArray(sa) if sa.data().len() == 1 && !sa.data()[0].is_missing() => {
            sa.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(ca) if ca.rows == 1 => Some(
            runmat_value::decode_utf16_code_units(ca.data()).map_err(|source| {
                let mut error = invalid_argument(name, source.to_string());
                error.source = Some(Box::new(source));
                error
            })?,
        ),
        _ => None,
    })
}

fn default_dimension(shape: &[usize]) -> usize {
    shape
        .iter()
        .position(|&dim| dim != 1)
        .map(|idx| idx + 1)
        .unwrap_or(1)
}

fn checked_product(name: &'static str, values: &[usize]) -> BuiltinResult<usize> {
    values.iter().try_fold(1usize, |acc, value| {
        acc.checked_mul(*value)
            .ok_or_else(|| internal(name, format!("{name}: shape product overflow")))
    })
}

fn checked_element_count(name: &'static str, shape: &[usize]) -> BuiltinResult<usize> {
    checked_product(name, shape)
}

fn invalid_argument(name: &'static str, detail: impl Into<String>) -> RuntimeError {
    descriptor_error(name, &ERROR_INVALID_ARGUMENT, "InvalidArgument", detail)
}

fn invalid_input(name: &'static str, detail: impl Into<String>) -> RuntimeError {
    descriptor_error(name, &ERROR_INVALID_INPUT, "InvalidInput", detail)
}

fn internal(name: &'static str, detail: impl Into<String>) -> RuntimeError {
    descriptor_error(name, &ERROR_INTERNAL, "Internal", detail)
}

fn descriptor_error(
    name: &'static str,
    descriptor: &'static BuiltinErrorDescriptor,
    identifier_suffix: &'static str,
    detail: impl Into<String>,
) -> RuntimeError {
    let builder = build_runtime_error(format!("{}: {}", descriptor.message, detail.into()))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:{identifier_suffix}"));
    builder.build()
}

#[cfg(test)]
mod tests;
