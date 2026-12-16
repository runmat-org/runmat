//! Sampling utilities for Statistics and Machine Learning Toolbox compatibility.
use runmat_builtins::{
    BuiltinExtensionDescriptor,
    SAMPLING_BOOTSTRP_GPU_INPUT_EXTENSION as BOOTSTRP_GPU_INPUT_EXTENSION,
    SAMPLING_BOOTSTRP_INTEGER_DATA_EXTENSION as BOOTSTRP_INTEGER_DATA_EXTENSION,
    SAMPLING_BOOTSTRP_INTEGER_NBOOT_EXTENSION as BOOTSTRP_INTEGER_NBOOT_EXTENSION,
    SAMPLING_BOOTSTRP_INTEGER_WEIGHTS_EXTENSION as BOOTSTRP_INTEGER_WEIGHTS_EXTENSION,
    SAMPLING_BOOTSTRP_LOGICAL_NBOOT_EXTENSION as BOOTSTRP_LOGICAL_NBOOT_EXTENSION,
    SAMPLING_BOOTSTRP_LOGICAL_WEIGHTS_EXTENSION as BOOTSTRP_LOGICAL_WEIGHTS_EXTENSION,
    SAMPLING_BOOTSTRP_TEXT_CALLABLE_EXTENSION as BOOTSTRP_TEXT_CALLABLE_EXTENSION,
    SAMPLING_DATASAMPLE_INTEGER_DATA_EXTENSION as DATASAMPLE_INTEGER_DATA_EXTENSION,
    SAMPLING_DATASAMPLE_INTEGER_DIM_EXTENSION as DATASAMPLE_INTEGER_DIM_EXTENSION,
    SAMPLING_DATASAMPLE_INTEGER_K_EXTENSION as DATASAMPLE_INTEGER_K_EXTENSION,
    SAMPLING_DATASAMPLE_INTEGER_WEIGHTS_EXTENSION as DATASAMPLE_INTEGER_WEIGHTS_EXTENSION,
    SAMPLING_DATASAMPLE_LOGICAL_WEIGHTS_EXTENSION as DATASAMPLE_LOGICAL_WEIGHTS_EXTENSION,
    SAMPLING_DATASAMPLE_NUMERIC_REPLACE_EXTENSION as DATASAMPLE_NUMERIC_REPLACE_EXTENSION,
    SAMPLING_DATASAMPLE_RESIDENT_INPUT_EXTENSION as DATASAMPLE_RESIDENT_INPUT_EXTENSION,
    SAMPLING_DIVIDERAND_RESIDENT_ARGUMENT_EXTENSION as DIVIDERAND_RESIDENT_ARGUMENT_EXTENSION,
    SAMPLING_RANDSAMPLE_INTEGER_K_EXTENSION as RANDSAMPLE_INTEGER_K_EXTENSION,
    SAMPLING_RANDSAMPLE_INTEGER_N_EXTENSION as RANDSAMPLE_INTEGER_N_EXTENSION,
    SAMPLING_RANDSAMPLE_INTEGER_POPULATION_EXTENSION as RANDSAMPLE_INTEGER_POPULATION_EXTENSION,
    SAMPLING_RANDSAMPLE_INTEGER_REPLACEMENT_EXTENSION as RANDSAMPLE_INTEGER_REPLACEMENT_EXTENSION,
    SAMPLING_RANDSAMPLE_INTEGER_WEIGHTS_EXTENSION as RANDSAMPLE_INTEGER_WEIGHTS_EXTENSION,
    SAMPLING_UNIDRND_INTEGER_LIMIT_EXTENSION as UNIDRND_INTEGER_LIMIT_EXTENSION,
    SAMPLING_UNIDRND_INTEGER_SIZE_EXTENSION as UNIDRND_INTEGER_SIZE_EXTENSION,
};
#[cfg(test)]
use runmat_builtins::{
    SAMPLING_BOOTSTRP_EXTENSIONS as BOOTSTRP_EXTENSIONS,
    SAMPLING_BOOTSTRP_INTEGER_CAPABILITIES as BOOTSTRP_INTEGER_CAPABILITIES,
    SAMPLING_DATASAMPLE_INTEGER_CAPABILITIES as DATASAMPLE_INTEGER_CAPABILITIES,
    SAMPLING_DIVIDERAND_INTEGER_CAPABILITIES as DIVIDERAND_INTEGER_CAPABILITIES,
};

use runmat_macros::runtime_builtin;
use runmat_value::{
    CellArray, CharArray, IntValue, LogicalArray, NumericDType, NumericStorage, StringArray,
    Tensor, Value,
};

use crate::builtins::common::random;
use crate::builtins::common::random_args::keyword_of;
use crate::builtins::common::tensor;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const MAX_DIVIDERAND_Q: usize = 10_000_000;

fn sampling_error(name: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message).with_builtin(name).build()
}

async fn gathered(value: Value, name: &str) -> BuiltinResult<Value> {
    gather_if_needed_async(&value)
        .await
        .map_err(|source| sampling_gather_error(name, source))
}
fn sampling_gather_error(name: &str, source: RuntimeError) -> RuntimeError {
    let mut error = sampling_error(name, format!("{name}: {source}"));
    error.gpu_gather_retry = source.gpu_gather_retry;
    error.source = Some(Box::new(source));
    error
}
async fn gather_arguments(
    args: crate::call::BuiltinArguments,
    name: &str,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    let runtime = crate::context::legacy::active();
    crate::dispatcher::gather_builtin_arguments_async(args, runtime.as_ref())
        .await
        .map_err(|source| sampling_gather_error(name, source))
}

fn parse_positive_usize(name: &str, value: &Value, label: &str) -> BuiltinResult<usize> {
    if let Some(value) = scalar_integer_value(value) {
        return value
            .try_to_usize()
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                sampling_error(name, format!("{name}: {label} must be a positive integer"))
            });
    }
    let raw = match value {
        Value::Num(v) => *v,
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor::tensor_value_f64(tensor, 0)
        }
        Value::Bool(v) => {
            if *v {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(sampling_error(
                name,
                format!(
                    "{name}: {label} must be a positive integer, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    if !raw.is_finite()
        || raw < 1.0
        || raw.fract() != 0.0
        || raw > usize::MAX as f64
        || (usize::BITS == 64 && raw == usize::MAX as f64)
    {
        return Err(sampling_error(
            name,
            format!("{name}: {label} must be a positive integer"),
        ));
    }
    Ok(raw as usize)
}

fn scalar_integer_value(value: &Value) -> Option<IntValue> {
    match value {
        Value::Int(value) => Some(value.clone()),
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor.integer_storage().map(|storage| {
                storage
                    .value_at(0)
                    .expect("scalar integer tensor has one storage value")
            })
        }
        _ => None,
    }
}

fn parse_bool(name: &str, value: &Value, label: &str) -> BuiltinResult<bool> {
    if let Some(value) = scalar_integer_value(value) {
        return match value.try_to_usize() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(sampling_error(
                name,
                format!(
                    "{name}: {label} must be logical true or false, got {__vt_value}",
                    __vt_value = crate::value_text!(value)
                ),
            )),
        };
    }
    match value {
        Value::Bool(v) => Ok(*v),
        Value::Num(v) if *v == 0.0 || *v == 1.0 => Ok(*v != 0.0),
        other => Err(sampling_error(
            name,
            format!(
                "{name}: {label} must be logical true or false, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn first_non_singleton(shape: &[usize]) -> usize {
    shape.iter().position(|dim| *dim > 1).unwrap_or(0)
}

fn normalize_shape(mut shape: Vec<usize>) -> Vec<usize> {
    if shape.is_empty() {
        shape = vec![1, 1];
    } else if shape.len() == 1 {
        shape.push(1);
    }
    while shape.len() > 2 && shape.last() == Some(&1) {
        shape.pop();
    }
    shape
}

fn parse_weights(name: &str, value: Value, expected: usize) -> BuiltinResult<Vec<f64>> {
    let tensor = tensor::value_into_tensor_for(name, value)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))?;
    let weights = tensor::tensor_into_values_f64(tensor);
    if weights.len() != expected {
        return Err(sampling_error(
            name,
            format!("{name}: weights length must match the sampled dimension"),
        ));
    }
    if weights
        .iter()
        .any(|weight| weight.is_nan() || *weight < 0.0)
    {
        return Err(sampling_error(
            name,
            format!("{name}: weights must be nonnegative and cannot contain NaN"),
        ));
    }
    if weights.iter().sum::<f64>() <= 0.0 {
        return Err(sampling_error(
            name,
            format!("{name}: weights must contain at least one positive value"),
        ));
    }
    Ok(weights)
}

fn sample_indices(
    turn: &mut random::RandomTurn,
    name: &str,
    population_len: usize,
    k: usize,
    replacement: bool,
    weights: Option<&[f64]>,
) -> BuiltinResult<Vec<usize>> {
    if population_len == 0 {
        return Err(sampling_error(name, format!("{name}: population is empty")));
    }
    if !replacement && k > population_len {
        return Err(sampling_error(
            name,
            format!("{name}: k cannot exceed population size without replacement"),
        ));
    }
    match (replacement, weights) {
        (true, Some(weights)) => weighted_with_replacement(turn, name, k, weights),
        (false, Some(weights)) => weighted_without_replacement(turn, name, k, weights),
        (true, None) => {
            let uniforms = random::generate_uniform(turn, k, name)?;
            Ok(uniforms
                .into_iter()
                .map(|u| ((u * population_len as f64).floor() as usize).min(population_len - 1))
                .collect())
        }
        (false, None) => unweighted_without_replacement(turn, name, population_len, k),
    }
}

fn unweighted_without_replacement(
    turn: &mut random::RandomTurn,
    name: &str,
    population_len: usize,
    k: usize,
) -> BuiltinResult<Vec<usize>> {
    let uniforms = random::generate_uniform(turn, k, name)?;
    let mut pool = (0..population_len).collect::<Vec<_>>();
    let mut out = Vec::with_capacity(k);
    for (draw, u) in uniforms.into_iter().enumerate() {
        let span = population_len - draw;
        let offset = ((u * span as f64).floor() as usize).min(span - 1);
        out.push(pool.swap_remove(offset));
    }
    Ok(out)
}

fn weighted_with_replacement(
    turn: &mut random::RandomTurn,
    name: &str,
    k: usize,
    weights: &[f64],
) -> BuiltinResult<Vec<usize>> {
    let total = weights.iter().sum::<f64>();
    let uniforms = random::generate_uniform(turn, k, name)?;
    Ok(uniforms
        .into_iter()
        .map(|u| choose_weighted(weights, total, u))
        .collect())
}

fn weighted_without_replacement(
    turn: &mut random::RandomTurn,
    name: &str,
    k: usize,
    weights: &[f64],
) -> BuiltinResult<Vec<usize>> {
    let uniforms = random::generate_uniform(turn, k, name)?;
    let mut weights = weights.to_vec();
    let mut out = Vec::with_capacity(k);
    for u in uniforms {
        let total = weights.iter().sum::<f64>();
        if total <= 0.0 {
            return Err(sampling_error(
                name,
                format!("{name}: not enough positive weights to sample without replacement"),
            ));
        }
        let idx = choose_weighted(&weights, total, u);
        weights[idx] = 0.0;
        out.push(idx);
    }
    Ok(out)
}

fn choose_weighted(weights: &[f64], total: f64, u: f64) -> usize {
    let mut threshold = u * total;
    for (idx, weight) in weights.iter().enumerate() {
        if *weight <= 0.0 {
            continue;
        }
        if threshold < *weight {
            return idx;
        }
        threshold -= *weight;
    }
    weights
        .iter()
        .rposition(|weight| *weight > 0.0)
        .unwrap_or(0)
}

fn indices_value(indices: &[usize]) -> BuiltinResult<Value> {
    Tensor::new(
        indices.iter().map(|idx| (idx + 1) as f64).collect(),
        vec![indices.len(), 1],
    )
    .map(tensor::tensor_into_value)
    .map_err(|err| sampling_error("datasample", format!("datasample: {err}")))
}

fn sample_tensor_axis(
    tensor: Tensor,
    shape: &[usize],
    axis: usize,
    indices: &[usize],
    name: &str,
) -> BuiltinResult<Value> {
    let mut out_shape = shape.to_vec();
    out_shape[axis] = indices.len();
    let out_len = tensor::element_count(&out_shape);
    let mut source_indices = vec![0; out_len];
    let pre: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let post: usize = shape[axis + 1..].iter().product();
    for prefix in 0..pre {
        for suffix in 0..post {
            for (dst_axis, src_axis) in indices.iter().enumerate() {
                if *src_axis >= axis_len {
                    return Err(sampling_error(
                        name,
                        format!("{name}: sample index out of range"),
                    ));
                }
                let src = prefix + src_axis * pre + suffix * pre * axis_len;
                let dst = prefix + dst_axis * pre + suffix * pre * indices.len();
                source_indices[dst] = src;
            }
        }
    }
    let storage = tensor
        .into_numeric_storage()
        .and_then(|storage| storage.gather(&source_indices))
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))?;
    Tensor::from_numeric_storage(storage, out_shape)
        .map(tensor::tensor_into_value)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))
}

fn sample_logical_axis(
    data: &[u8],
    shape: &[usize],
    axis: usize,
    indices: &[usize],
    name: &str,
) -> BuiltinResult<Value> {
    let mut out_shape = shape.to_vec();
    out_shape[axis] = indices.len();
    let out_len = tensor::element_count(&out_shape);
    let mut out = vec![0u8; out_len];
    let pre: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let post: usize = shape[axis + 1..].iter().product();
    for prefix in 0..pre {
        for suffix in 0..post {
            for (dst_axis, src_axis) in indices.iter().enumerate() {
                let src = prefix + src_axis * pre + suffix * pre * axis_len;
                let dst = prefix + dst_axis * pre + suffix * pre * indices.len();
                out[dst] = data[src];
            }
        }
    }
    LogicalArray::new(out, out_shape)
        .map(Value::LogicalArray)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))
}

fn sample_string_axis(
    array: &StringArray,
    axis: usize,
    indices: &[usize],
    _name: &str,
) -> BuiltinResult<Value> {
    let shape = normalize_shape(array.shape().to_vec());
    let mut out_shape = shape.clone();
    out_shape[axis] = indices.len();
    let out_len = tensor::element_count(&out_shape);
    let mut out = vec![runmat_value::StringElement::default(); out_len];
    let pre: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let post: usize = shape[axis + 1..].iter().product();
    for prefix in 0..pre {
        for suffix in 0..post {
            for (dst_axis, src_axis) in indices.iter().enumerate() {
                let src = prefix + src_axis * pre + suffix * pre * axis_len;
                let dst = prefix + dst_axis * pre + suffix * pre * indices.len();
                out[dst] = array.data()[src].clone();
            }
        }
    }
    Ok(Value::StringArray(
        StringArray::from_elements_unbounded(out, out_shape)
            .map_err(|err| sampling_error(_name, format!("{_name}: {err}")))?,
    ))
}

fn sample_char_axis(
    array: &CharArray,
    axis: usize,
    indices: &[usize],
    name: &str,
) -> BuiltinResult<Value> {
    let shape = vec![array.rows, array.cols];
    let mut out_shape = shape.clone();
    out_shape[axis] = indices.len();
    let out_len = tensor::element_count(&out_shape);
    let mut out = vec![runmat_value::Utf16CodeUnit::from_raw(b' ' as u16); out_len];
    let pre: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let post: usize = shape[axis + 1..].iter().product();
    for prefix in 0..pre {
        for suffix in 0..post {
            for (dst_axis, src_axis) in indices.iter().enumerate() {
                let src = prefix + src_axis * pre + suffix * pre * axis_len;
                let dst = prefix + dst_axis * pre + suffix * pre * indices.len();
                out[dst] = array.data()[src];
            }
        }
    }
    CharArray::from_code_units(out, out_shape[0], out_shape[1])
        .map(Value::CharArray)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))
}

fn sample_cell_axis(
    array: &CellArray,
    axis: usize,
    indices: &[usize],
    name: &str,
) -> BuiltinResult<Value> {
    let shape = normalize_shape(array.shape().to_vec());
    let mut out_shape = shape.clone();
    out_shape[axis] = indices.len();
    let out_len = tensor::element_count(&out_shape);
    let mut out = vec![Value::Num(0.0); out_len];
    let source_strides = row_major_strides(&shape);
    let output_strides = row_major_strides(&out_shape);
    for output_linear in 0..out_len {
        let mut rem = output_linear;
        let mut coords = vec![0usize; out_shape.len()];
        for (dim, stride) in output_strides.iter().enumerate() {
            coords[dim] = rem / *stride;
            rem %= *stride;
        }
        let source_axis = indices[coords[axis]];
        if source_axis >= shape[axis] {
            return Err(sampling_error(
                name,
                format!("{name}: sample index out of range"),
            ));
        }
        coords[axis] = source_axis;
        let source_linear = coords
            .iter()
            .zip(source_strides.iter())
            .map(|(coord, stride)| coord * stride)
            .sum::<usize>();
        out[output_linear] = array.data()[source_linear].clone();
    }
    CellArray::new_with_shape(out, out_shape)
        .map(Value::Cell)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for idx in (0..shape.len()).rev() {
        strides[idx] = acc;
        acc = acc.saturating_mul(shape[idx]);
    }
    strides
}

fn sample_value_axis(
    data: Value,
    axis: usize,
    indices: &[usize],
    name: &str,
) -> BuiltinResult<Value> {
    match data {
        Value::Tensor(t) => {
            let shape = normalize_shape(t.shape().to_vec());
            sample_tensor_axis(t, &shape, axis, indices, name)
        }
        Value::Num(value) => {
            let tensor = Tensor::new(vec![value], vec![1, 1])
                .map_err(|err| sampling_error(name, format!("{name}: {err}")))?;
            sample_tensor_axis(tensor, &[1, 1], axis, indices, name)
        }
        Value::Int(value) => {
            let tensor =
                Tensor::new_integer(runmat_value::IntegerStorage::from_scalar(value), vec![1, 1])
                    .map_err(|err| sampling_error(name, format!("{name}: {err}")))?;
            sample_tensor_axis(tensor, &[1, 1], axis, indices, name)
        }
        Value::Bool(value) => {
            let byte = if value { 1 } else { 0 };
            sample_logical_axis(&[byte], &[1, 1], axis, indices, name)
        }
        Value::LogicalArray(array) => sample_logical_axis(
            &array.data,
            &normalize_shape(array.shape.to_vec()),
            axis,
            indices,
            name,
        ),
        Value::String(value) => sample_string_axis(
            &StringArray::from_elements_unbounded(vec![value], vec![1, 1])
                .map_err(|err| sampling_error(name, format!("{name}: {err}")))?,
            axis,
            indices,
            name,
        ),
        Value::StringArray(array) => sample_string_axis(&array, axis, indices, name),
        Value::CharArray(array) => sample_char_axis(&array, axis, indices, name),
        Value::Cell(array) => sample_cell_axis(&array, axis, indices, name),
        other => Err(sampling_error(
            name,
            format!(
                "{name}: unsupported population type {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn shape_of_sampled_value(value: &Value) -> BuiltinResult<Vec<usize>> {
    match value {
        Value::Tensor(t) => Ok(normalize_shape(t.shape().to_vec())),
        Value::LogicalArray(a) => Ok(normalize_shape(a.shape.to_vec())),
        Value::StringArray(a) => Ok(normalize_shape(a.shape().to_vec())),
        Value::CharArray(a) => Ok(vec![a.rows, a.cols]),
        Value::Cell(a) => Ok(normalize_shape(a.shape().to_vec())),
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) => Ok(vec![1, 1]),
        other => Err(sampling_error(
            "datasample",
            format!(
                "datasample: unsupported population type {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[derive(Clone)]
struct DatasampleArgs {
    _arguments: crate::call::BuiltinArguments,
    data: Value,
    k: usize,
    dim: Option<usize>,
    replacement: bool,
    weights: Option<Vec<f64>>,
}

fn datasample_integer_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(value_tensor) if value_tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn datasample_logical_value(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

fn datasample_numeric_replace(value: &Value) -> bool {
    matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
        || matches!(value, Value::GpuTensor(handle) if !runmat_accelerate_api::handle_is_logical(handle))
}

fn ensure_datasample_extension(extension: &BuiltinExtensionDescriptor) -> BuiltinResult<()> {
    crate::compatibility::ensure_builtin_extension_enabled(extension, "datasample")
}

fn ensure_datasample_extensions(
    data: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if datasample_integer_value(data) {
        ensure_datasample_extension(&DATASAMPLE_INTEGER_DATA_EXTENSION)?;
    }
    if matches!(data, Value::GpuTensor(_))
        || rest
            .iter()
            .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        ensure_datasample_extension(&DATASAMPLE_RESIDENT_INPUT_EXTENSION)?;
    }
    if let Some(k) = rest.first() {
        if datasample_integer_value(k) {
            ensure_datasample_extension(&DATASAMPLE_INTEGER_K_EXTENSION)?;
        }
    }
    let mut index = 1usize;
    while index < rest.len() {
        if let Some(keyword) = keyword_of(&rest[index])? {
            let Some(value) = rest.get(index + 1) else {
                break;
            };
            match keyword.as_str() {
                "replace" if datasample_numeric_replace(value) => {
                    ensure_datasample_extension(&DATASAMPLE_NUMERIC_REPLACE_EXTENSION)?;
                }
                "weights" if datasample_integer_value(value) => {
                    ensure_datasample_extension(&DATASAMPLE_INTEGER_WEIGHTS_EXTENSION)?;
                }
                "weights" if datasample_logical_value(value) => {
                    ensure_datasample_extension(&DATASAMPLE_LOGICAL_WEIGHTS_EXTENSION)?;
                }
                _ => {}
            }
            index += 2;
        } else {
            if datasample_integer_value(&rest[index]) {
                ensure_datasample_extension(&DATASAMPLE_INTEGER_DIM_EXTENSION)?;
            }
            index += 1;
        }
    }
    Ok(())
}

async fn parse_datasample_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<DatasampleArgs> {
    if args.len() < 2 {
        return Err(sampling_error("datasample", "datasample: k is required"));
    }
    let args = gather_arguments(args, "datasample").await?;
    let data = args[0].clone();
    let rest = args.view().range(1..)?;
    let k = parse_positive_usize("datasample", &rest[0], "k")?;
    let mut dim = None;
    let mut replacement = true;
    let mut weight_value = None;
    let mut idx = 1usize;
    while idx < rest.len() {
        if let Some(keyword) = keyword_of(&rest[idx])? {
            match keyword.as_str() {
                "replace" => {
                    let Some(value) = rest.get(idx + 1) else {
                        return Err(sampling_error(
                            "datasample",
                            "datasample: Replace requires a value",
                        ));
                    };
                    replacement = parse_bool("datasample", value, "Replace")?;
                    idx += 2;
                    continue;
                }
                "weights" => {
                    let Some(value) = rest.get(idx + 1) else {
                        return Err(sampling_error(
                            "datasample",
                            "datasample: Weights requires a value",
                        ));
                    };
                    weight_value = Some(gathered(value.clone(), "datasample").await?);
                    idx += 2;
                    continue;
                }
                other => {
                    return Err(sampling_error(
                        "datasample",
                        format!("datasample: unsupported option '{other}'"),
                    ));
                }
            }
        }
        if dim.is_some() {
            return Err(sampling_error(
                "datasample",
                "datasample: dimension can only be specified once",
            ));
        }
        dim = Some(parse_positive_usize("datasample", &rest[idx], "dim")?);
        idx += 1;
    }
    let shape = shape_of_sampled_value(&data)?;
    let axis = dim
        .map(|value| value - 1)
        .unwrap_or_else(|| first_non_singleton(&shape));
    if axis >= shape.len() {
        return Err(sampling_error(
            "datasample",
            "datasample: dimension exceeds input rank",
        ));
    }
    let weights = match weight_value {
        Some(value) => Some(parse_weights("datasample", value, shape[axis])?),
        None => None,
    };
    Ok(DatasampleArgs {
        _arguments: args,
        data,
        k,
        dim: Some(axis),
        replacement,
        weights,
    })
}

fn datasample_compute(
    turn: &mut random::RandomTurn,
    args: DatasampleArgs,
) -> BuiltinResult<(Value, Value)> {
    let shape = shape_of_sampled_value(&args.data)?;
    let axis = args.dim.unwrap_or_else(|| first_non_singleton(&shape));
    let indices = sample_indices(
        turn,
        "datasample",
        shape[axis],
        args.k,
        args.replacement,
        args.weights.as_deref(),
    )?;
    let idx_value = indices_value(&indices)?;
    let sample = sample_value_axis(args.data, axis, &indices, "datasample")?;
    Ok((sample, idx_value))
}

pub mod datasample {
    use super::*;

    #[runtime_builtin(
        name = "datasample",
        binding_variant = "default",
        builtin_path = "crate::builtins::stats::random::sampling::datasample"
    )]
    pub(crate) async fn datasample_builtin(
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        let data = args
            .first()
            .ok_or_else(|| sampling_error("datasample", "datasample: data and k are required"))?;
        super::ensure_datasample_extensions(data, args.view().range(1..)?)?;
        let args = super::parse_datasample_args(args).await?;
        let mut turn = random::acquire_turn(None, "datasample").await?;
        let (sample, idx) = super::datasample_compute(&mut turn, args)?;
        match crate::output_count::current_output_count() {
            Some(0) => Ok(Value::output_list(Vec::new())),
            Some(1) => Ok(Value::output_list(vec![sample])),
            Some(out_count) => Ok(crate::output_count::output_list_with_padding(
                out_count,
                vec![sample, idx],
            )),
            None => Ok(sample),
        }
    }
}

enum RandsamplePopulation {
    Range(usize),
    Values(Box<Value>, Vec<usize>, usize),
}

struct RandsampleArgs {
    _arguments: crate::call::BuiltinArguments,
    population: RandsamplePopulation,
    k: usize,
    replacement: bool,
    weights: Option<Vec<f64>>,
}

async fn parse_randsample_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RandsampleArgs> {
    if args.len() < 2 {
        return Err(sampling_error(
            "randsample",
            "randsample: population and k are required",
        ));
    }
    let runtime = crate::context::legacy::active();
    let args = args
        .try_map_preserving_roots_async(args.len(), runtime.as_ref(), async |index| {
            if index == 0 || index == 3 {
                gathered(args[index].clone(), "randsample").await
            } else {
                Ok(args[index].clone())
            }
        })
        .await?;
    let first = args[0].clone();
    let k = parse_positive_usize("randsample", &args[1], "k")?;
    let mut replacement = false;
    let mut weights_value = None;
    match args.len() {
        2 => {}
        3 => replacement = parse_bool("randsample", &args[2], "replacement")?,
        4 => {
            replacement = parse_bool("randsample", &args[2], "replacement")?;
            weights_value = Some(gathered(args[3].clone(), "randsample").await?);
        }
        _ => {
            return Err(sampling_error(
                "randsample",
                "randsample: too many arguments",
            ))
        }
    }
    let population = match &first {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => {
            RandsamplePopulation::Range(parse_positive_usize("randsample", &first, "n")?)
        }
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            RandsamplePopulation::Range(parse_positive_usize("randsample", &first, "n")?)
        }
        _ => {
            let shape = shape_of_sampled_value(&first).map_err(|err| {
                sampling_error("randsample", format!("randsample: {}", err.message()))
            })?;
            if shape.iter().filter(|dim| **dim > 1).count() > 1 {
                return Err(sampling_error(
                    "randsample",
                    "randsample: population must be a vector",
                ));
            }
            let axis = first_non_singleton(&shape);
            RandsamplePopulation::Values(Box::new(first), shape, axis)
        }
    };
    let pop_len = match &population {
        RandsamplePopulation::Range(n) => *n,
        RandsamplePopulation::Values(_, shape, axis) => shape[*axis],
    };
    let weights = match weights_value {
        Some(value) => {
            if !replacement {
                return Err(sampling_error(
                    "randsample",
                    "randsample: weights require sampling with replacement",
                ));
            }
            Some(parse_weights("randsample", value, pop_len)?)
        }
        None => None,
    };
    Ok(RandsampleArgs {
        _arguments: args,
        population,
        k,
        replacement,
        weights,
    })
}

fn randsample_compute(turn: &mut random::RandomTurn, args: RandsampleArgs) -> BuiltinResult<Value> {
    match args.population {
        RandsamplePopulation::Range(n) => {
            let indices = sample_indices(
                turn,
                "randsample",
                n,
                args.k,
                args.replacement,
                args.weights.as_deref(),
            )?;
            Tensor::new(
                indices.into_iter().map(|idx| (idx + 1) as f64).collect(),
                if args.k == 1 {
                    vec![1, 1]
                } else {
                    vec![args.k, 1]
                },
            )
            .map(tensor::tensor_into_value)
            .map_err(|err| sampling_error("randsample", format!("randsample: {err}")))
        }
        RandsamplePopulation::Values(value, shape, axis) => {
            let indices = sample_indices(
                turn,
                "randsample",
                shape[axis],
                args.k,
                args.replacement,
                args.weights.as_deref(),
            )?;
            sample_value_axis(*value, axis, &indices, "randsample")
        }
    }
}

pub mod randsample {
    use super::*;

    #[runtime_builtin(
        name = "randsample",
        binding_variant = "default",
        builtin_path = "crate::builtins::stats::random::sampling::randsample"
    )]
    pub(crate) async fn randsample_builtin(
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        ensure_randsample_extensions(args.view()).await?;
        let resident_population = args.first().and_then(|value| match value {
            Value::GpuTensor(handle) if tensor::element_count(handle.shape()) > 1 => {
                Some(handle.clone())
            }
            _ => None,
        });
        // Choose publication before consuming the authoritative RNG stream.
        // A policy-disabled automatic source publishes the normal host result;
        // explicit device intent and invalid owners fail before any sampling.
        let restore_provider = match resident_population.as_ref() {
            Some(source) => {
                match crate::builtins::common::gpu_helpers::resolve_resident_compute_owner(source) {
                    Ok(provider) => Some(provider),
                    Err(
                        crate::builtins::common::gpu_helpers::ResidentComputeDecline::PolicyDenied,
                    ) if !runmat_accelerate_api::handle_is_explicit(source) => None,
                    Err(decline) => {
                        let mut error = decline.with_domain_error(sampling_error(
                            "randsample",
                            "randsample: resident population owner is unavailable",
                        ));
                        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                        return Err(error);
                    }
                }
            }
            None => None,
        };
        let args = super::parse_randsample_args(args).await?;
        let mut turn = random::acquire_turn(None, "randsample").await?;
        let output = super::randsample_compute(&mut turn, args)?;
        if let (Some(source), Some(provider)) = (resident_population, restore_provider) {
            return crate::builtins::common::provider_restore::upload_value_like(
                provider,
                output,
                "randsample",
                &source,
            )
            .map_err(|mut error| {
                // Sampling has already advanced the authoritative RNG stream.
                // A restore error cannot authorize another sampling attempt,
                // even if its retained provider cause requests gather/retry.
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                error
            });
        }
        Ok(output)
    }
}

async fn ensure_randsample_extensions(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if args.len() < 2 {
        return Ok(());
    }
    let first = &args[0];
    if crate::builtins::common::validation::value_has_native_integer_class(first) {
        let scalar = match first {
            Value::Int(_) => true,
            Value::Tensor(tensor) => tensor::is_scalar_tensor(tensor),
            Value::GpuTensor(handle) => tensor::element_count(handle.shape()) == 1,
            _ => false,
        };
        crate::compatibility::ensure_builtin_extension_enabled(
            if scalar {
                &RANDSAMPLE_INTEGER_N_EXTENSION
            } else {
                &RANDSAMPLE_INTEGER_POPULATION_EXTENSION
            },
            "randsample",
        )?;
    }
    if crate::builtins::common::validation::value_has_native_integer_class(&args[1]) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &RANDSAMPLE_INTEGER_K_EXTENSION,
            "randsample",
        )?;
    }
    if let Some(replacement) = args.get(2) {
        if crate::builtins::common::validation::value_has_native_integer_class(replacement) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &RANDSAMPLE_INTEGER_REPLACEMENT_EXTENSION,
                "randsample",
            )?;
        }
    }
    if let Some(weights) = args.get(3) {
        crate::builtins::common::validation::reject_typed_complex_integer(weights, "randsample")?;
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            weights,
            &RANDSAMPLE_INTEGER_WEIGHTS_EXTENSION,
            "randsample",
            "weights",
        )
        .await?;
    }
    Ok(())
}

async fn parse_shape_args(
    name: &str,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<usize>> {
    if rest.is_empty() {
        return Ok(vec![1, 1]);
    }
    let mut dims = Vec::new();
    for arg in rest {
        match crate::builtins::common::random_args::extract_dims(arg, name).await {
            Ok(Some(values)) => dims.extend(values),
            Ok(None) => {
                return Err(sampling_error(
                    name,
                    format!(
                        "{name}: invalid size argument {__vt_arg}",
                        __vt_arg = crate::value_text!(arg)
                    ),
                ));
            }
            Err(err) => return Err(sampling_error(name, err)),
        }
    }
    if dims.is_empty() {
        Ok(vec![0, 0])
    } else if dims.len() == 1 {
        Ok(vec![dims[0], dims[0]])
    } else {
        while dims.len() > 2 && dims.last() == Some(&1) {
            dims.pop();
        }
        Ok(dims)
    }
}

async fn parse_unidrnd_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<(Tensor, Vec<usize>)> {
    if args.is_empty() {
        return Err(sampling_error("unidrnd", "unidrnd: n is required"));
    }
    let args = gather_arguments(args, "unidrnd").await?;
    let n = tensor::value_into_tensor_for("unidrnd", args[0].clone())
        .map_err(|err| sampling_error("unidrnd", format!("unidrnd: {err}")))?;
    let n_values = tensor::tensor_values_f64(&n);
    if n_values
        .iter()
        .any(|value| !value.is_finite() || *value < 1.0 || value.fract() != 0.0)
    {
        return Err(sampling_error(
            "unidrnd",
            "unidrnd: n must contain positive integers",
        ));
    }
    let shape = if args.len() == 1 {
        normalize_shape(n.shape().to_vec())
    } else {
        parse_shape_args("unidrnd", args.view().range(1..)?).await?
    };
    if !tensor::is_scalar_tensor(&n) && normalize_shape(n.shape().to_vec()) != shape {
        return Err(sampling_error(
            "unidrnd",
            "unidrnd: requested size must match non-scalar n",
        ));
    }
    Ok((n, shape))
}

pub mod unidrnd {
    use super::*;

    #[runtime_builtin(
        name = "unidrnd",
        binding_variant = "default",
        builtin_path = "crate::builtins::stats::random::sampling::unidrnd"
    )]
    pub(crate) async fn unidrnd_builtin(
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        if let Some(value) = args.first() {
            crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
                value,
                &UNIDRND_INTEGER_LIMIT_EXTENSION,
                "unidrnd",
                "upper-limit",
            )
            .await?;
        }
        if args
            .iter()
            .skip(1)
            .any(crate::builtins::common::validation::value_has_native_integer_class)
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &UNIDRND_INTEGER_SIZE_EXTENSION,
                "unidrnd",
            )?;
        }
        let (n, shape) = super::parse_unidrnd_args(args).await?;
        let len = tensor::element_count(&shape);
        let mut turn = random::acquire_turn(None, "unidrnd").await?;
        let uniforms = random::generate_uniform(&mut turn, len, "unidrnd")?;
        let data = uniforms
            .into_iter()
            .enumerate()
            .map(|(idx, u)| {
                let upper = if tensor::is_scalar_tensor(&n) {
                    tensor::tensor_value_f64(&n, 0)
                } else {
                    tensor::tensor_value_f64(&n, idx)
                };
                (u * upper).floor() + 1.0
            })
            .collect();
        Tensor::new(data, shape)
            .map(tensor::tensor_into_value)
            .map_err(|err| sampling_error("unidrnd", format!("unidrnd: {err}")))
    }
}

#[derive(Clone, Copy)]
struct DividerandArgs {
    q: usize,
    ratios: [f64; 3],
}

async fn parse_dividerand_args(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<DividerandArgs> {
    if args.len() != 1 && args.len() != 4 {
        return Err(sampling_error(
            "dividerand",
            "dividerand: expected Q or Q, trainRatio, valRatio, testRatio",
        ));
    }
    let args = gather_arguments(args, "dividerand").await?;
    let q = parse_nonnegative_usize(
        "dividerand",
        gathered(args[0].clone(), "dividerand").await?,
        "Q",
    )?;
    let ratios = if args.len() == 1 {
        [0.7, 0.15, 0.15]
    } else {
        [
            parse_nonnegative_scalar_ratio(
                gathered(args[1].clone(), "dividerand").await?,
                "trainRatio",
            )?,
            parse_nonnegative_scalar_ratio(
                gathered(args[2].clone(), "dividerand").await?,
                "valRatio",
            )?,
            parse_nonnegative_scalar_ratio(
                gathered(args[3].clone(), "dividerand").await?,
                "testRatio",
            )?,
        ]
    };
    if ratios.iter().sum::<f64>() <= 0.0 {
        return Err(sampling_error(
            "dividerand",
            "dividerand: at least one ratio must be positive",
        ));
    }
    Ok(DividerandArgs { q, ratios })
}

fn parse_nonnegative_usize(name: &str, value: Value, label: &str) -> BuiltinResult<usize> {
    if let Some(value) = scalar_integer_value(&value) {
        return value.try_to_usize().ok_or_else(|| {
            sampling_error(
                name,
                format!("{name}: {label} must be a nonnegative integer"),
            )
        });
    }
    let tensor = tensor::value_into_tensor_for(name, value)
        .map_err(|err| sampling_error(name, format!("{name}: {err}")))?;
    if !tensor::is_scalar_tensor(&tensor) {
        return Err(sampling_error(
            name,
            format!("{name}: {label} must be a scalar"),
        ));
    }
    let raw = tensor::tensor_value_f64(&tensor, 0);
    if !raw.is_finite()
        || raw < 0.0
        || raw.fract() != 0.0
        || raw > usize::MAX as f64
        || (usize::BITS == 64 && raw == usize::MAX as f64)
    {
        return Err(sampling_error(
            name,
            format!("{name}: {label} must be a nonnegative integer"),
        ));
    }
    Ok(raw as usize)
}

fn parse_nonnegative_scalar_ratio(value: Value, label: &str) -> BuiltinResult<f64> {
    let tensor = tensor::value_into_tensor_for("dividerand", value)
        .map_err(|err| sampling_error("dividerand", format!("dividerand: {err}")))?;
    if !tensor::is_scalar_tensor(&tensor) {
        return Err(sampling_error(
            "dividerand",
            format!("dividerand: {label} must be a scalar"),
        ));
    }
    let raw = tensor::tensor_value_f64(&tensor, 0);
    if !raw.is_finite() || raw < 0.0 {
        return Err(sampling_error(
            "dividerand",
            format!("dividerand: {label} must be a finite nonnegative scalar"),
        ));
    }
    Ok(raw)
}

fn dividerand_counts(q: usize, ratios: [f64; 3]) -> [usize; 3] {
    if q == 0 {
        return [0, 0, 0];
    }
    let max_ratio = ratios.iter().copied().fold(0.0, f64::max);
    let normalized = ratios.map(|ratio| ratio / max_ratio);
    let total = normalized.iter().sum::<f64>();
    let mut counts = [0usize; 3];
    let mut remainders = [(0usize, 0.0f64); 3];
    let mut assigned = 0usize;
    for (idx, ratio) in normalized.iter().enumerate() {
        let exact = (*ratio / total) * q as f64;
        let count = exact.floor().min(q as f64) as usize;
        counts[idx] = count;
        assigned += count;
        remainders[idx] = (idx, exact - count as f64);
    }
    remainders.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    for (idx, _) in remainders.iter().take(q.saturating_sub(assigned)) {
        counts[*idx] += 1;
    }
    counts
}

fn dividerand_permutation(turn: &mut random::RandomTurn, q: usize) -> BuiltinResult<Vec<usize>> {
    if q > MAX_DIVIDERAND_Q {
        return Err(sampling_error(
            "dividerand",
            format!("dividerand: Q exceeds the maximum supported value of {MAX_DIVIDERAND_Q}"),
        ));
    }
    let uniforms = random::generate_uniform(turn, q, "dividerand")?;
    let mut pool = Vec::new();
    pool.try_reserve_exact(q)
        .map_err(|_| sampling_error("dividerand", "dividerand: requested output is too large"))?;
    pool.extend(0..q);
    for (draw, u) in uniforms.into_iter().enumerate() {
        let span = q - draw;
        let offset = ((u * span as f64).floor() as usize).min(span - 1);
        pool.swap(draw, draw + offset);
    }
    Ok(pool)
}

fn row_index_value(indices: &[usize]) -> BuiltinResult<Value> {
    let mut data = Vec::new();
    data.try_reserve_exact(indices.len())
        .map_err(|_| sampling_error("dividerand", "dividerand: requested output is too large"))?;
    data.extend(indices.iter().map(|idx| (idx + 1) as f64));
    Tensor::new(data, vec![1, indices.len()])
        .map(Value::Tensor)
        .map_err(|err| sampling_error("dividerand", format!("dividerand: {err}")))
}

fn dividerand_compute(
    turn: &mut random::RandomTurn,
    args: DividerandArgs,
) -> BuiltinResult<[Value; 3]> {
    let counts = dividerand_counts(args.q, args.ratios);
    let permutation = if args.q == 0 {
        Vec::new()
    } else {
        dividerand_permutation(turn, args.q)?
    };
    let train_end = counts[0];
    let val_end = train_end + counts[1];
    Ok([
        row_index_value(&permutation[..train_end])?,
        row_index_value(&permutation[train_end..val_end])?,
        row_index_value(&permutation[val_end..])?,
    ])
}

pub mod dividerand {
    use super::*;

    #[runtime_builtin(
        name = "dividerand",
        binding_variant = "default",
        builtin_path = "crate::builtins::stats::random::sampling::dividerand"
    )]
    pub(crate) async fn dividerand_builtin(
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        if args
            .iter()
            .any(|value| matches!(value, Value::GpuTensor(_)))
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &super::DIVIDERAND_RESIDENT_ARGUMENT_EXTENSION,
                "dividerand",
            )?;
        }
        let parsed = super::parse_dividerand_args(args).await?;
        let mut turn = random::acquire_turn(None, "dividerand").await?;
        let [train, val, test] = super::dividerand_compute(&mut turn, parsed)?;
        match crate::output_count::current_output_count() {
            Some(0) => Ok(Value::output_list(Vec::new())),
            Some(1) => Ok(Value::output_list(vec![train])),
            Some(2) => Ok(Value::output_list(vec![train, val])),
            Some(3) => Ok(Value::output_list(vec![train, val, test])),
            None => Ok(train),
            Some(_) => Err(super::sampling_error(
                "dividerand",
                "dividerand: too many output arguments",
            )),
        }
    }
}

struct BootstrpArgs {
    _arguments: crate::call::BuiltinArguments,
    nboot: usize,
    bootfun: Value,
    data: crate::call::BuiltinArguments,
    sample_axis: usize,
    sample_len: usize,
    weights: Option<Vec<f64>>,
}

struct BootstrpEval {
    bootstat: Value,
    bootsam: Option<Value>,
}

fn is_integer_bootstrp_value(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

fn is_logical_bootstrp_value(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_logical(handle))
}

fn is_text_bootstrp_callable(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    )
}

fn enable_bootstrp_extension(extension: &BuiltinExtensionDescriptor) -> BuiltinResult<()> {
    crate::compatibility::ensure_builtin_extension_enabled(extension, "bootstrp")
}

fn ensure_bootstrp_extensions_enabled(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if args.len() < 3 {
        return Ok(());
    }
    if is_integer_bootstrp_value(&args[0]) {
        enable_bootstrp_extension(&BOOTSTRP_INTEGER_NBOOT_EXTENSION)?;
    }
    if is_logical_bootstrp_value(&args[0]) {
        enable_bootstrp_extension(&BOOTSTRP_LOGICAL_NBOOT_EXTENSION)?;
    }
    if is_text_bootstrp_callable(&args[1]) {
        enable_bootstrp_extension(&BOOTSTRP_TEXT_CALLABLE_EXTENSION)?;
    }

    let mut idx = 2usize;
    while idx < args.len() {
        if let Some(keyword) = keyword_of(&args[idx])? {
            match keyword.as_str() {
                "weights" => {
                    if let Some(value) = args.get(idx + 1) {
                        if is_integer_bootstrp_value(value) {
                            enable_bootstrp_extension(&BOOTSTRP_INTEGER_WEIGHTS_EXTENSION)?;
                        }
                        if is_logical_bootstrp_value(value) {
                            enable_bootstrp_extension(&BOOTSTRP_LOGICAL_WEIGHTS_EXTENSION)?;
                        }
                    }
                    idx += 2;
                    continue;
                }
                "options" => {
                    idx += 2;
                    continue;
                }
                _ => {}
            }
        }
        if is_integer_bootstrp_value(&args[idx]) {
            enable_bootstrp_extension(&BOOTSTRP_INTEGER_DATA_EXTENSION)?;
        }
        idx += 1;
    }

    if args
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        enable_bootstrp_extension(&BOOTSTRP_GPU_INPUT_EXTENSION)?;
    }
    Ok(())
}

fn is_empty_function(value: &Value) -> bool {
    match value {
        Value::Tensor(t) => tensor::tensor_element_len(t) == 0,
        Value::LogicalArray(a) => a.data.is_empty(),
        Value::Cell(c) => c.data().is_empty(),
        Value::String(runmat_value::StringElement::Text(s)) => s.is_empty(),
        Value::StringArray(a) => a.data().is_empty(),
        Value::CharArray(a) => a.data().is_empty(),
        _ => false,
    }
}

fn is_scalar_boot_arg(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::String(_) => true,
        Value::Tensor(t) => tensor::is_scalar_tensor(t),
        Value::LogicalArray(a) => a.data.len() == 1,
        Value::StringArray(a) => a.data().len() == 1,
        Value::CharArray(a) => a.data().len() == 1,
        Value::Cell(a) => a.data().len() == 1,
        _ => false,
    }
}

fn bootstrp_data_axis(
    value: &Value,
    single_data_arg: bool,
) -> BuiltinResult<Option<(usize, usize)>> {
    if is_scalar_boot_arg(value) {
        return Ok(None);
    }
    let shape = shape_of_sampled_value(value)
        .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {}", err.message())))?;
    if single_data_arg && shape.iter().filter(|dim| **dim > 1).count() == 1 {
        let axis = first_non_singleton(&shape);
        Ok(Some((axis, shape[axis])))
    } else {
        Ok(Some((0, shape[0])))
    }
}

async fn parse_bootstrp_args(args: crate::call::BuiltinArguments) -> BuiltinResult<BootstrpArgs> {
    if args.len() < 3 {
        return Err(sampling_error(
            "bootstrp",
            "bootstrp: expected nboot, bootfun, and at least one data argument",
        ));
    }
    let args = gather_arguments(args, "bootstrp").await?;
    let nboot_value = args[0].clone();
    let nboot = parse_positive_usize("bootstrp", &nboot_value, "nboot")?;
    let bootfun = gathered(args[1].clone(), "bootstrp").await?;
    let mut data_count = 0usize;
    let mut weight_value = None;
    let mut idx = 2usize;
    while idx < args.len() {
        if let Some(keyword) = keyword_of(&args[idx])? {
            match keyword.as_str() {
                "weights" => {
                    let Some(value) = args.get(idx + 1) else {
                        return Err(sampling_error(
                            "bootstrp",
                            "bootstrp: weights requires a value",
                        ));
                    };
                    weight_value = Some(gathered(value.clone(), "bootstrp").await?);
                    idx += 2;
                    continue;
                }
                "options" => {
                    let Some(value) = args.get(idx + 1) else {
                        return Err(sampling_error(
                            "bootstrp",
                            "bootstrp: options requires a value",
                        ));
                    };
                    let options = gathered(value.clone(), "bootstrp").await?;
                    if !matches!(options, Value::Struct(_)) {
                        return Err(sampling_error(
                            "bootstrp",
                            "bootstrp: Options must be a statset/options struct",
                        ));
                    }
                    idx += 2;
                    continue;
                }
                _ => {}
            }
        }
        data_count += 1;
        idx += 1;
    }
    if data_count == 0 {
        return Err(sampling_error(
            "bootstrp",
            "bootstrp: at least one data argument is required",
        ));
    }
    let runtime = crate::context::legacy::active();
    let mut source_index = 2usize;
    let data =
        args.fork()
            .try_map_preserving_roots(data_count, runtime.as_ref(), |_, source| {
                // The validation pass established each option pair and data slot.
                // Advance one cursor rather than materializing another index batch.
                while matches!(
                    keyword_of(&source[source_index])?.as_deref(),
                    Some("weights" | "options")
                ) {
                    source_index += 2;
                }
                let value = source[source_index].clone();
                source_index += 1;
                Ok(value)
            })?;
    let single_nonscalar_arg = data
        .iter()
        .filter(|value| !is_scalar_boot_arg(value))
        .count()
        == 1;
    let mut sample_axis = 0usize;
    let mut sample_len = None;
    for value in &data {
        let Some((axis, len)) = bootstrp_data_axis(value, single_nonscalar_arg)? else {
            continue;
        };
        if let Some(expected) = sample_len {
            if len != expected {
                return Err(sampling_error(
                    "bootstrp",
                    "bootstrp: nonscalar data arguments must have the same number of rows",
                ));
            }
        } else {
            sample_axis = axis;
            sample_len = Some(len);
        }
    }
    let sample_len = sample_len.unwrap_or(1);
    if sample_len == 0 {
        return Err(sampling_error("bootstrp", "bootstrp: data cannot be empty"));
    }
    let weights = match weight_value {
        Some(value) => Some(parse_weights("bootstrp", value, sample_len)?),
        None => None,
    };
    Ok(BootstrpArgs {
        _arguments: args,
        nboot,
        bootfun,
        data,
        sample_axis,
        sample_len,
        weights,
    })
}

enum BootstatRow {
    Numeric(NumericStorage),
    Logical(Vec<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BootstatClass {
    Numeric(NumericDType),
    Logical,
}

impl BootstatRow {
    fn len(&self) -> usize {
        match self {
            Self::Numeric(storage) => storage.len(),
            Self::Logical(values) => values.len(),
        }
    }

    fn class(&self) -> BootstatClass {
        match self {
            Self::Numeric(storage) => BootstatClass::Numeric(storage.numeric_dtype()),
            Self::Logical(_) => BootstatClass::Logical,
        }
    }
}

async fn bootstat_row(value: Value) -> BuiltinResult<BootstatRow> {
    // Adapt callback output arity before passing a scalar value to gathering.
    let value = match value {
        Value::OutputList(values) if values.len() == 1 => {
            crate::sequence::into_first_output(values)?.expect("one bootstat output")
        }
        Value::OutputList(_) => {
            return Err(sampling_error(
                "bootstrp",
                "bootstrp: bootfun must return exactly one output",
            ));
        }
        value => value,
    };
    if matches!(value, Value::OutputList(_)) {
        return Err(sampling_error(
            "bootstrp",
            "bootstrp: bootfun must return exactly one output",
        ));
    }
    let value = gather_if_needed_async(&value)
        .await
        .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))?;
    match value {
        Value::OutputList(_) => Err(sampling_error(
            "bootstrp",
            "bootstrp: bootfun must return exactly one output",
        )),
        Value::Num(v) => Ok(BootstatRow::Numeric(NumericStorage::F64(vec![v]))),
        Value::Int(v) => Ok(BootstatRow::Numeric(
            runmat_value::IntegerStorage::from_scalar(v).into(),
        )),
        Value::Bool(v) => Ok(BootstatRow::Logical(vec![u8::from(v)])),
        Value::Tensor(t) => t
            .into_numeric_storage()
            .map(BootstatRow::Numeric)
            .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}"))),
        Value::LogicalArray(a) => Ok(BootstatRow::Logical(a.data.into_vec())),
        other => Err(sampling_error(
            "bootstrp",
            format!(
                "bootstrp: bootfun must return numeric or logical values, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn bootsam_value(samples: &[Vec<usize>], n: usize, nboot: usize) -> BuiltinResult<Value> {
    let len = n.checked_mul(nboot).ok_or_else(|| {
        sampling_error(
            "bootstrp",
            "bootstrp: bootstrap sample index output is too large",
        )
    })?;
    let mut data = Vec::with_capacity(len);
    for sample in samples {
        data.extend(sample.iter().map(|idx| (*idx + 1) as f64));
    }
    Tensor::new(data, vec![n, nboot])
        .map(Value::Tensor)
        .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))
}

fn empty_bootstat(nboot: usize) -> BuiltinResult<Value> {
    Tensor::new(Vec::new(), vec![nboot, 0])
        .map(Value::Tensor)
        .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))
}

fn assemble_bootstat(rows: Vec<BootstatRow>, nboot: usize) -> BuiltinResult<Value> {
    let Some(first) = rows.first() else {
        return empty_bootstat(nboot);
    };
    let width = first.len();
    let class = first.class();
    if rows
        .iter()
        .any(|row| row.len() != width || row.class() != class)
    {
        return Err(sampling_error(
            "bootstrp",
            "bootstrp: bootfun output size and class must be consistent across bootstrap samples",
        ));
    }
    let len = nboot.checked_mul(width).ok_or_else(|| {
        sampling_error(
            "bootstrp",
            "bootstrp: bootstrap statistic output is too large",
        )
    })?;

    match first {
        BootstatRow::Numeric(first_storage) => {
            let mut storage = NumericStorage::zeros(first_storage.numeric_dtype(), len);
            for (boot_idx, row) in rows.iter().enumerate() {
                let BootstatRow::Numeric(row_storage) = row else {
                    unreachable!("class consistency checked above");
                };
                for col in 0..width {
                    let value = row_storage.value_at(col).ok_or_else(|| {
                        sampling_error(
                            "bootstrp",
                            "bootstrp: callback output storage does not match its shape",
                        )
                    })?;
                    storage
                        .set_value(boot_idx + col * nboot, value)
                        .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))?;
                }
            }
            Tensor::from_numeric_storage(storage, vec![nboot, width])
                .map(tensor::tensor_into_value)
                .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))
        }
        BootstatRow::Logical(_) => {
            let mut data = vec![0u8; len];
            for (boot_idx, row) in rows.iter().enumerate() {
                let BootstatRow::Logical(values) = row else {
                    unreachable!("class consistency checked above");
                };
                for (col, value) in values.iter().enumerate() {
                    data[boot_idx + col * nboot] = u8::from(*value != 0);
                }
            }
            LogicalArray::new(data, vec![nboot, width])
                .map(Value::LogicalArray)
                .map_err(|err| sampling_error("bootstrp", format!("bootstrp: {err}")))
        }
    }
}

async fn bootstrp_compute(
    args: BootstrpArgs,
    include_bootsam: bool,
) -> BuiltinResult<BootstrpEval> {
    let mut samples = if include_bootsam {
        Some(Vec::with_capacity(args.nboot))
    } else {
        None
    };
    let mut rows = Vec::with_capacity(args.nboot);
    for _ in 0..args.nboot {
        let mut turn = random::acquire_turn(None, "bootstrp").await?;
        let indices = sample_indices(
            &mut turn,
            "bootstrp",
            args.sample_len,
            args.sample_len,
            true,
            args.weights.as_deref(),
        )?;
        drop(turn);
        if !is_empty_function(&args.bootfun) {
            let runtime = crate::context::legacy::active();
            let callback_args = args.data.fork().try_map_preserving_roots(
                args.data.len(),
                runtime.as_ref(),
                |index, data| {
                    let value = data[index].clone();
                    if is_scalar_boot_arg(&value) {
                        Ok(value)
                    } else {
                        sample_value_axis(value, args.sample_axis, &indices, "bootstrp")
                    }
                },
            )?;
            let result = crate::call::feval::invoke_retained(
                runtime.as_ref(),
                args.bootfun.clone(),
                callback_args,
                1,
                None,
            )
            .await
            .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
            .map_err(|source| {
                let mut error = sampling_error(
                    "bootstrp",
                    format!("bootstrp: bootfun failed: {}", source.message()),
                );
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                error.source = Some(Box::new(source));
                error
            })?;
            rows.push(result.with_owned_async(bootstat_row).await?);
        }
        if let Some(samples) = samples.as_mut() {
            samples.push(indices);
        }
    }
    let bootsam = match samples {
        Some(samples) => Some(bootsam_value(&samples, args.sample_len, args.nboot)?),
        None => None,
    };
    let bootstat = if is_empty_function(&args.bootfun) {
        empty_bootstat(args.nboot)?
    } else {
        assemble_bootstat(rows, args.nboot)?
    };
    Ok(BootstrpEval { bootstat, bootsam })
}

pub mod bootstrp {
    use super::*;

    #[runtime_builtin(
        name = "bootstrp",
        binding_variant = "default",
        builtin_path = "crate::builtins::stats::random::sampling::bootstrp"
    )]
    pub(crate) async fn bootstrp_builtin(
        args: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Value> {
        let requested_outputs = crate::output_count::current_output_count();
        match requested_outputs {
            Some(0) => return Ok(Value::output_list(Vec::new())),
            Some(count) if count > 2 => {
                return Err(super::sampling_error(
                    "bootstrp",
                    "bootstrp: too many output arguments; maximum is 2",
                ));
            }
            _ => {}
        }
        super::ensure_bootstrp_extensions_enabled(args.view())?;
        let include_bootsam = matches!(requested_outputs, Some(2));
        let args = super::parse_bootstrp_args(args).await?;
        let eval = super::bootstrp_compute(args, include_bootsam).await?;
        match requested_outputs {
            Some(1) => Ok(Value::output_list(vec![eval.bootstat])),
            Some(2) => Ok(Value::output_list(vec![
                eval.bootstat,
                eval.bootsam.unwrap_or(Value::Num(0.0)),
            ])),
            None => Ok(eval.bootstat),
            Some(0) | Some(_) => unreachable!("validated output count before evaluation"),
        }
    }
}

#[cfg(test)]
#[path = "sampling/restore_tests.rs"]
mod restore_tests;

#[cfg(test)]
mod tests;
