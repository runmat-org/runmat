//! MATLAB-compatible `repmat` builtin with GPU-aware semantics for RunMat.
//!
//! Replicates arrays by tiling their contents across one or more dimensions.

use crate::aggregate::structure::operations as struct_ops;

use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::{gpu_helpers, tensor};
use crate::{build_runtime_error, RuntimeError};
use runmat_accelerate_api::GpuTensorHandle;
pub use runmat_builtins::REPMAT_DESCRIPTOR;
use runmat_builtins::*;
use runmat_macros::runtime_builtin;
use runmat_value::{
    CellArray, CharArray, ComplexTensor, IntValue, IntegerStorage, LogicalArray, NumericScalar,
    NumericStorage, StringArray, Tensor, Value,
};

const BUILTIN_NAME: &str = "repmat";

fn repmat_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn repmat_missing_factors(message: impl Into<String>) -> RuntimeError {
    repmat_error(&REPMAT_ERROR_MISSING_FACTORS, message)
}

fn repmat_invalid_factors(message: impl Into<String>) -> RuntimeError {
    repmat_error(&REPMAT_ERROR_INVALID_FACTORS, message)
}

fn repmat_unsupported(message: impl Into<String>) -> RuntimeError {
    repmat_error(&REPMAT_ERROR_UNSUPPORTED_INPUT, message)
}

fn repmat_internal(message: impl Into<String>) -> RuntimeError {
    repmat_error(&REPMAT_ERROR_INTERNAL, message)
}

#[runtime_builtin(
    name = "repmat",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::shape::repmat"
)]
pub(super) async fn repmat_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if !rest.is_empty()
        && !super::temporal::supported(&value)
        && !shape_transform_input_supported(
            &crate::value_fact::value_fact(&value),
            ArrayShapeTransform::Tile,
        )
    {
        return Err(repmat_unsupported(format!(
            "repmat: unsupported input of class {}",
            crate::builtins::introspection::class_identity::describe_value(&value)
        )));
    }

    crate::output_count::validate_fixed_outputs(
        &REPMAT_DESCRIPTOR,
        &REPMAT_ERROR_INVALID_FACTORS,
        "repmat",
    )?;
    for control in &rest {
        if !shape_transform_control_supported(
            &crate::value_fact::value_fact(control),
            ArrayShapeTransform::Tile,
            rest.len() > 1,
        ) {
            return Err(repmat_invalid_factors(
                "repmat: unsupported size control class or geometry",
            ));
        }
    }

    if rest.is_empty() {
        return Err(repmat_missing_factors(REPMAT_ERROR_MISSING_FACTORS.message));
    }
    let raw_reps = parse_replication_factors(rest.view()).await?;
    if super::temporal::supported(&value) {
        let (component, metadata) = super::temporal::project(&value, false)?;
        return metadata
            .restore(repmat_tensor(&component, &raw_reps)?)
            .await;
    }
    match value {
        Value::SparseTensor(sparse) => {
            if raw_reps.iter().skip(2).any(|&n| n != 1) {
                return Err(repmat_invalid_factors(
                    "repmat: sparse arrays must be two-dimensional",
                ));
            }
            let runtime = crate::context::legacy::active();
            crate::context::host_allocation::require_unbounded_workspace(
                runtime.as_ref(),
                "repmat",
                "sparse replication requires an unrestricted workspace",
            )?;
            let vertical = raw_reps.first().copied().unwrap_or(1);
            let horizontal = raw_reps.get(1).copied().unwrap_or(vertical);
            sparse
                .tiled(vertical, horizontal)
                .map(Value::SparseTensor)
                .map_err(repmat_invalid_factors)
        }
        Value::Object(object)
            if crate::builtins::table::categorical_label_view(&object).is_ok() =>
        {
            let runtime = crate::context::legacy::active();
            let view = crate::builtins::table::categorical_label_view(&object)?;
            let codes = view.checked_code_component(runtime.as_ref()).await?;
            let tiled = repmat_tensor(codes, &raw_reps)?;
            Ok(view
                .with_reduced_codes(runtime.as_ref(), tiled)
                .await?
                .value()
                .clone())
        }
        Value::Tensor(t) => {
            let tiled = repmat_tensor(&t, &raw_reps)?;
            Ok(tensor::tensor_into_value(tiled))
        }
        Value::Num(_) => {
            let tensor = tensor::value_into_tensor_for("repmat", value).map_err(repmat_internal)?;
            let tiled = repmat_tensor(&tensor, &raw_reps)?;
            Ok(tensor::tensor_into_value(tiled))
        }
        Value::Int(value) => {
            let tensor = Tensor::new_integer(IntegerStorage::from_scalar(value), vec![1, 1])
                .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
            let tiled = repmat_tensor(&tensor, &raw_reps)?;
            Ok(tensor::tensor_into_value(tiled))
        }
        Value::Bool(flag) => {
            let logical = LogicalArray::new(vec![if flag { 1 } else { 0 }], vec![1, 1])
                .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
            let tiled = repmat_logical(&logical, &raw_reps)?;
            Ok(Value::LogicalArray(tiled))
        }
        Value::LogicalArray(logical) => {
            let tiled = repmat_logical(&logical, &raw_reps)?;
            Ok(Value::LogicalArray(tiled))
        }
        Value::Complex(re, im) => {
            let tensor = ComplexTensor::new(vec![(re, im)], vec![1, 1])
                .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
            let tiled = repmat_complex_tensor(&tensor, &raw_reps)?;
            Ok(complex_tensor_into_value(tiled))
        }
        Value::ComplexTensor(ct) => {
            let tiled = repmat_complex_tensor(&ct, &raw_reps)?;
            Ok(Value::ComplexTensor(tiled))
        }
        Value::String(s) => {
            let array = StringArray::from_elements_unbounded(vec![s], vec![1, 1])
                .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
            let tiled = repmat_string_array(&array, &raw_reps)?;
            Ok(Value::StringArray(tiled))
        }
        Value::StringArray(sa) => {
            let tiled = repmat_string_array(&sa, &raw_reps)?;
            Ok(Value::StringArray(tiled))
        }
        Value::CharArray(ca) => {
            let tiled = repmat_char_array(&ca, &raw_reps)?;
            Ok(Value::CharArray(tiled))
        }
        Value::Cell(ca) => {
            let tiled = repmat_cell_array(&ca, &raw_reps)?;
            Ok(Value::Cell(tiled))
        }
        Value::Struct(structure) => {
            let mut shape = raw_reps.clone();
            shape.resize(shape.len().max(2), 1);
            let count = if shape.contains(&0) {
                0
            } else {
                shape.iter().try_fold(1usize, |total, extent| {
                    total.checked_mul(*extent).ok_or_else(|| {
                        repmat_internal(
                            "repmat: structure array replication exceeds platform limits",
                        )
                    })
                })?
            };
            debug_assert_eq!(count, shape.iter().product::<usize>());
            struct_ops::replicate_scalar(&structure, &shape)
                .map_err(|error| struct_ops::remap(error, |message| repmat_internal(message)))
        }
        Value::StructArray(array) => struct_ops::tile(&array, &raw_reps)
            .map(Value::StructArray)
            .map_err(|error| struct_ops::remap(error, |message| repmat_internal(message))),
        Value::GpuTensor(handle) => Ok(repmat_gpu_tensor(handle, &raw_reps).await?),
        Value::ObjectArray(array) => repmat_object_array(&array, &raw_reps),
        object @ (Value::Object(_) | Value::HandleObject(_)) => repmat_object(object, &raw_reps),
        other => Err(repmat_unsupported(format!(
            "repmat: unsupported input of class {}",
            crate::builtins::introspection::class_identity::describe_value(&other)
        ))),
    }
}

/// Tile an object array: each output element is the source element at the
/// tiled position. Value objects are copied; handle objects repeat the same
/// handle, so the copies refer to one object.
fn repmat_object_array(
    array: &runmat_value::ObjectArray,
    reps: &[usize],
) -> crate::BuiltinResult<Value> {
    let positions: Vec<usize> = (0..array.len()).collect();
    let (indices, shape) = repmat_column_major(&positions, array.shape(), reps, "repmat")?;
    if let ([index], [1, 1]) = (indices.as_slice(), shape.as_slice()) {
        if let Some(element) = array.get_linear(*index) {
            return Ok(element.clone());
        }
    }
    let context = crate::context::legacy::active();
    crate::execution::object_array::select(array, indices.into_iter(), &shape, context.as_ref())
        .map(|output| output.with_owned(|value| value))
}

/// Tile one object of a user class into an object array of that class.
fn repmat_object(object: Value, reps: &[usize]) -> crate::BuiltinResult<Value> {
    let (class, owner) = match &object {
        Value::Object(instance) => (instance.class_name().clone(), instance.class_name_owner()),
        Value::HandleObject(handle) => {
            (handle.class_name.as_identity().clone(), &handle.class_name)
        }
        _ => unreachable!("repmat_object takes an object"),
    };
    if crate::class_registry::is_registered_builtin_class(&class) {
        return Err(repmat_unsupported(format!(
            "repmat: objects of class {class} cannot be replicated"
        )));
    }
    if reps.iter().any(|&count| count != 1) {
        crate::execution::object_array::require_array_class(&object)?;
    }
    let (copies, shape) = repmat_column_major(&[()], &[1, 1], reps, "repmat")?;
    if shape == [1, 1] {
        return Ok(object);
    }
    let context = crate::context::legacy::active();
    let mut output = crate::execution::object_array::ObjectArrayConstruction::new(
        context.as_ref(),
        crate::execution::object_array::Class::Owner(owner),
        copies.len(),
        &shape,
        std::iter::empty(),
        false,
    )?;
    for _ in copies {
        output.push(object.clone())?;
    }
    output.finish_value()
}

async fn parse_replication_factors(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<Vec<usize>> {
    if args.is_empty() {
        return Err(repmat_missing_factors(REPMAT_ERROR_MISSING_FACTORS.message));
    }
    if args.len() == 1 {
        parse_replication_vector(&args[0]).await
    } else {
        let mut factors = Vec::with_capacity(args.len());
        for value in args.iter() {
            factors.push(parse_replication_scalar(value).await?);
        }
        Ok(factors)
    }
}

async fn parse_replication_vector(value: &Value) -> crate::BuiltinResult<Vec<usize>> {
    match value {
        Value::SparseTensor(s) => {
            if s.rows != 1 && s.cols != 1 || s.rows == 0 || s.cols == 0 || s.is_complex() {
                return Err(repmat_invalid_factors(
                    "repmat: expected a nonempty real size vector",
                ));
            }
            let mut factors = Vec::new();
            factors
                .try_reserve_exact(s.rows.max(s.cols))
                .map_err(|_| repmat_invalid_factors("repmat: size vector too large"))?;
            factors.resize(s.rows.max(s.cols), 0);
            for col in 0..s.cols {
                for index in s.col_ptrs[col]..s.col_ptrs[col + 1] {
                    let position = col + s.row_indices[index];
                    let raw = s
                        .numeric_value_at(index)
                        .ok_or_else(|| repmat_invalid_factors("repmat: invalid size value"))?;
                    factors[position] = coerce_numeric_rep_factor(raw, position + 1)?;
                }
            }
            return Ok(factors);
        }
        Value::Tensor(t) => {
            if tensor_element_len(t) == 0 {
                return Err(repmat_invalid_factors(
                    "repmat: replication vector must contain at least one element",
                ));
            }
        }
        Value::LogicalArray(la) => {
            if la.data.is_empty() {
                return Err(repmat_invalid_factors(
                    "repmat: replication vector must contain at least one element",
                ));
            }
        }
        _ => {}
    }

    match tensor::dims_from_value_async_typed(value).await {
        Ok(Some(dims)) => {
            if dims.is_empty() {
                return Err(repmat_invalid_factors(
                    "repmat: replication vector must contain at least one element",
                ));
            }
            return Ok(dims);
        }
        Ok(None) => {
            if matches!(value, Value::GpuTensor(_)) {
                return Err(repmat_invalid_factors(
                    "repmat: replication vector must be a row or column vector",
                ));
            }
        }
        Err(err) => {
            if matches!(value, Value::GpuTensor(_)) {
                let owner = repmat_invalid_factors(format!("repmat: {err}"));
                return Err(err.attach_cause(owner));
            }
        }
    }

    let tensor =
        tensor::value_into_tensor_for("repmat", value.clone()).map_err(repmat_invalid_factors)?;
    if tensor_element_len(&tensor) == 0 {
        return Err(repmat_invalid_factors(
            "repmat: replication vector must contain at least one element",
        ));
    }
    let mut factors = Vec::with_capacity(tensor.len());
    for idx in 0..tensor.len() {
        let value = tensor.numeric_value_at(idx).ok_or_else(|| {
            repmat_invalid_factors("repmat: replication vector storage length mismatch")
        })?;
        factors.push(coerce_numeric_rep_factor(value, idx + 1)?);
    }
    Ok(factors)
}

async fn parse_replication_scalar(value: &Value) -> crate::BuiltinResult<usize> {
    let gathered;
    let value = if matches!(value, Value::GpuTensor(_)) {
        gathered = crate::gather_if_needed_async(value)
            .await
            .map_err(|source| {
                build_runtime_error(format!("repmat: {source}"))
                    .with_builtin(BUILTIN_NAME)
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .with_source(source)
                    .build()
            })?;
        &gathered
    } else {
        value
    };

    match value {
        Value::SparseTensor(s) if s.rows == 1 && s.cols == 1 => {
            return match s.real_scalar_at(0, 0).map_err(repmat_invalid_factors)? {
                Some(value) => coerce_numeric_rep_factor(value, 1),
                None => Ok(0),
            };
        }
        Value::Int(value) => return coerce_integer_rep_factor(value, 1),
        Value::Tensor(t) => {
            if t.len() != 1 {
                return Err(repmat_invalid_factors(
                    "repmat: size arguments must be scalars",
                ));
            }
            let value = t.numeric_value_at(0).ok_or_else(|| {
                repmat_invalid_factors("repmat: numeric scalar storage length mismatch")
            })?;
            return coerce_numeric_rep_factor(value, 1);
        }
        Value::LogicalArray(la) => {
            if la.data.len() != 1 {
                return Err(repmat_invalid_factors(
                    "repmat: size arguments must be scalars",
                ));
            }
        }
        _ => {}
    }

    if let Some(raw) = tensor::scalar_f64_from_value_async(value)
        .await
        .map_err(|e| repmat_invalid_factors(format!("repmat: {e}")))?
    {
        return coerce_rep_factor(raw, 1);
    }

    let tensor =
        tensor::value_into_tensor_for("repmat", value.clone()).map_err(repmat_invalid_factors)?;
    if !tensor::is_scalar_tensor(&tensor) {
        return Err(repmat_invalid_factors(
            "repmat: size arguments must be scalars",
        ));
    }
    let value = tensor
        .numeric_value_at(0)
        .ok_or_else(|| repmat_invalid_factors("repmat: numeric scalar storage length mismatch"))?;
    coerce_numeric_rep_factor(value, 1)
}

fn coerce_integer_rep_factor(value: &IntValue, position: usize) -> crate::BuiltinResult<usize> {
    value.try_to_usize().ok_or_else(|| {
        repmat_invalid_factors(format!(
            "repmat: replication factor {position} must be a non-negative platform integer"
        ))
    })
}

fn coerce_numeric_rep_factor(value: NumericScalar, position: usize) -> crate::BuiltinResult<usize> {
    match value {
        NumericScalar::F64(value) => coerce_rep_factor(value, position),
        NumericScalar::F32(value) => coerce_rep_factor(f64::from(value), position),
        value => value
            .into_int_value()
            .ok_or_else(|| repmat_invalid_factors("repmat: invalid integer storage"))
            .and_then(|value| coerce_integer_rep_factor(&value, position)),
    }
}

fn coerce_rep_factor(value: f64, position: usize) -> crate::BuiltinResult<usize> {
    use runmat_types::DimensionValueError as Error;
    runmat_types::dimension::decode_replication_factor(value).map_err(|error| match error {
        Error::NonFinite => repmat_invalid_factors(format!(
            "repmat: replication factor {position} must be finite"
        )),
        Error::Fractional => repmat_invalid_factors(format!(
            "repmat: replication factor {position} must be an integer"
        )),
        Error::Negative => {
            repmat_invalid_factors("repmat: replication factors must be non-negative integers")
        }
        Error::OutsidePlatformRange => repmat_invalid_factors(format!(
            "repmat: replication factor {position} exceeds the maximum supported size"
        )),
    })
}

fn tensor_element_len(tensor: &Tensor) -> usize {
    tensor.len()
}

fn repmat_tensor(tensor: &Tensor, reps: &[usize]) -> crate::BuiltinResult<Tensor> {
    let storage = tensor
        .clone()
        .into_numeric_storage()
        .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
    let (storage, shape) = repmat_numeric_storage(&storage, tensor.shape(), reps)?;
    Tensor::from_numeric_storage(storage, shape)
        .map_err(|e| repmat_internal(format!("repmat: {e}")))
}

fn repmat_logical(logical: &LogicalArray, reps: &[usize]) -> crate::BuiltinResult<LogicalArray> {
    let (data, shape) = repmat_column_major(&logical.data, &logical.shape, reps, "repmat")?;
    LogicalArray::new(data, shape).map_err(|e| repmat_internal(format!("repmat: {e}")))
}

fn repmat_complex_tensor(
    tensor: &ComplexTensor,
    reps: &[usize],
) -> crate::BuiltinResult<ComplexTensor> {
    let indices = (0..tensor.len()).collect::<Vec<_>>();
    let (indices, shape) = repmat_column_major(&indices, tensor.shape(), reps, "repmat")?;
    let storage = tensor
        .complex_storage()
        .gather(&indices)
        .map_err(|e| repmat_internal(format!("repmat: {e}")))?;
    ComplexTensor::from_complex_storage(storage, shape)
        .map_err(|e| repmat_internal(format!("repmat: {e}")))
}

fn repmat_numeric_storage(
    storage: &NumericStorage,
    shape: &[usize],
    reps: &[usize],
) -> crate::BuiltinResult<(NumericStorage, Vec<usize>)> {
    macro_rules! tile_storage {
        ($values:expr, $variant:ident) => {{
            let (values, shape) = repmat_column_major($values, shape, reps, "repmat")?;
            Ok((NumericStorage::$variant(values), shape))
        }};
    }

    match storage {
        NumericStorage::F64(values) => tile_storage!(values, F64),
        NumericStorage::F32(values) => tile_storage!(values, F32),
        NumericStorage::I8(values) => tile_storage!(values, I8),
        NumericStorage::I16(values) => tile_storage!(values, I16),
        NumericStorage::I32(values) => tile_storage!(values, I32),
        NumericStorage::I64(values) => tile_storage!(values, I64),
        NumericStorage::U8(values) => tile_storage!(values, U8),
        NumericStorage::U16(values) => tile_storage!(values, U16),
        NumericStorage::U32(values) => tile_storage!(values, U32),
        NumericStorage::U64(values) => tile_storage!(values, U64),
    }
}

fn repmat_string_array(sa: &StringArray, reps: &[usize]) -> crate::BuiltinResult<StringArray> {
    let (data, shape) = repmat_column_major(sa.data(), &sa.shape, reps, "repmat")?;
    StringArray::from_elements_unbounded(data, shape)
        .map_err(|e| repmat_internal(format!("repmat: {e}")))
}

fn repmat_char_array(ca: &CharArray, reps: &[usize]) -> crate::BuiltinResult<CharArray> {
    let (row_factor, col_factor) = compute_2d_reps(reps)?;
    let (data, rows, cols) = repmat_row_major(
        ca.data(),
        ca.rows,
        ca.cols,
        row_factor,
        col_factor,
        "repmat",
    )?;
    CharArray::from_code_units(data, rows, cols)
        .map_err(|e| repmat_internal(format!("repmat: {e}")))
}

fn repmat_cell_array(cell: &CellArray, reps: &[usize]) -> crate::BuiltinResult<CellArray> {
    let (row_factor, col_factor) = compute_2d_reps(reps)?;
    let (rows, cols) = (
        cell.rows.saturating_mul(row_factor),
        cell.cols.saturating_mul(col_factor),
    );
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| repmat_invalid_factors("repmat: requested output exceeds maximum size"))?;
    if total == 0 {
        return CellArray::new(Vec::new(), rows, cols)
            .map_err(|e| repmat_internal(format!("repmat: {e}")));
    }
    let mut values = Vec::with_capacity(total);
    for _ in 0..row_factor {
        for r in 0..cell.rows {
            for _ in 0..col_factor {
                for c in 0..cell.cols {
                    let idx = r * cell.cols + c;
                    values.push(cell.data()[idx].clone());
                }
            }
        }
    }
    CellArray::new(values, rows, cols).map_err(|e| repmat_internal(format!("repmat: {e}")))
}

async fn repmat_gpu_tensor(handle: GpuTensorHandle, reps: &[usize]) -> crate::BuiltinResult<Value> {
    let provider = gpu_helpers::require_resident_compute_owner(&handle, || {
        repmat_internal("repmat: no acceleration provider is registered")
    })?;
    let _residency = gpu_helpers::ResidencyRestoreGuard::new(&handle);
    let shape = gpu_helpers::replication_shape(handle.shape(), reps)
        .ok_or_else(|| repmat_invalid_factors("repmat: requested output dimensions overflow"))?;
    if runmat_accelerate_api::handle_integer_type(&handle).is_none() {
        match provider.repmat(&handle, reps) {
            Ok(Some(mut output)) => {
                if !gpu_helpers::replication_output_matches(&handle, &output, provider, &shape) {
                    return Err(gpu_helpers::reject_gpu_output(
                        output,
                        repmat_internal("repmat: provider returned an invalid tiling result"),
                    ));
                }
                output = gpu_helpers::propagate_owned_output_provenance(output, [&handle])?;
                return Ok(Value::GpuTensor(output));
            }
            Ok(None) => {}
            Err(source) => {
                return Err(crate::runtime_error::with_provider_execution_source(
                    repmat_internal(format!("repmat: provider tiling failed: {source}")),
                    source,
                ))
            }
        }
    }
    let gathered =
        gpu_helpers::download_value_preserving_residency_async(provider, &handle).await?;
    let tiled = match gathered {
        Value::Tensor(value) => tensor::tensor_into_value(repmat_tensor(&value, reps)?),
        Value::LogicalArray(value) => Value::LogicalArray(repmat_logical(&value, reps)?),
        Value::ComplexTensor(value) => Value::ComplexTensor(repmat_complex_tensor(&value, reps)?),
        other => {
            return Err(repmat_internal(format!(
                "repmat: unexpected downloaded input of class {}",
                crate::builtins::introspection::class_identity::describe_value(&other)
            )))
        }
    };
    gpu_helpers::restore_class_preserving_value(&handle, tiled, BUILTIN_NAME)
}

fn repmat_column_major<T: Clone>(
    data: &[T],
    shape: &[usize],
    reps: &[usize],
    context: &str,
) -> crate::BuiltinResult<(Vec<T>, Vec<usize>)> {
    let orig_rank = if shape.is_empty() { 1 } else { shape.len() };
    let rank = if reps.len() == 1 {
        orig_rank.max(2)
    } else {
        orig_rank.max(reps.len())
    };

    let mut base_shape = vec![1usize; rank];
    for (idx, &dim) in shape.iter().enumerate() {
        if idx < rank {
            base_shape[idx] = dim;
        }
    }

    let mut factors = vec![1usize; rank];
    if reps.len() == 1 {
        factors.fill(reps[0]);
    } else {
        for (idx, &factor) in reps.iter().enumerate() {
            if idx < rank {
                factors[idx] = factor;
            }
        }
    }

    let mut new_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        new_shape.push(base_shape[i].checked_mul(factors[i]).ok_or_else(|| {
            repmat_invalid_factors(format!("{context}: requested output exceeds maximum size"))
        })?);
    }

    let orig_total = checked_total(&base_shape, context)?;
    if !(orig_total == data.len() || (orig_total == 0 && data.is_empty())) {
        return Err(repmat_internal(format!(
            "{context}: internal shape mismatch (expected {orig_total} elements, found {})",
            data.len()
        )));
    }

    let new_total = checked_total(&new_shape, context)?;
    if new_total == 0 {
        return Ok((Vec::new(), new_shape));
    }

    let strides = column_major_strides(&base_shape);
    let mut out = Vec::with_capacity(new_total);
    for idx in 0..new_total {
        let mut rem = idx;
        let mut src_index = 0usize;
        for dim in 0..rank {
            let dim_size = new_shape[dim];
            let coord = rem % dim_size;
            rem /= dim_size;
            let base = base_shape[dim];
            let orig_coord = if base == 0 { 0 } else { coord % base };
            src_index += orig_coord * strides[dim];
        }
        out.push(data[src_index].clone());
    }
    Ok((out, new_shape))
}

fn repmat_row_major<T: Clone>(
    data: &[T],
    rows: usize,
    cols: usize,
    row_factor: usize,
    col_factor: usize,
    context: &str,
) -> crate::BuiltinResult<(Vec<T>, usize, usize)> {
    if rows.checked_mul(cols).unwrap_or(0) != data.len() && !(rows == 0 || cols == 0) {
        return Err(repmat_internal(format!(
            "{context}: internal shape mismatch for row-major array"
        )));
    }
    let new_rows = rows.saturating_mul(row_factor);
    let new_cols = cols.saturating_mul(col_factor);
    let total = new_rows.checked_mul(new_cols).ok_or_else(|| {
        repmat_invalid_factors(format!("{context}: requested output exceeds maximum size"))
    })?;
    if total == 0 {
        return Ok((Vec::new(), new_rows, new_cols));
    }
    let mut out = Vec::with_capacity(total);
    for _ in 0..row_factor {
        for r in 0..rows {
            for _ in 0..col_factor {
                for c in 0..cols {
                    let idx = r * cols + c;
                    out.push(data[idx].clone());
                }
            }
        }
    }
    Ok((out, new_rows, new_cols))
}

fn compute_2d_reps(reps: &[usize]) -> crate::BuiltinResult<(usize, usize)> {
    if reps.is_empty() {
        return Err(repmat_missing_factors(REPMAT_ERROR_MISSING_FACTORS.message));
    }
    if reps.len() == 1 {
        Ok((reps[0], reps[0]))
    } else {
        if reps.len() > 2 && reps[2..].iter().any(|&f| f > 1) {
            return Err(repmat_invalid_factors(
                "repmat: RunMat currently supports at most two dimensions for char and cell arrays",
            ));
        }
        Ok((
            reps.first().copied().unwrap_or(1),
            reps.get(1).copied().unwrap_or(1),
        ))
    }
}

fn column_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(dims.len());
    let mut stride = 1usize;
    for &dim in dims {
        strides.push(stride);
        stride = stride.saturating_mul(dim.max(1));
    }
    strides
}

fn checked_total(shape: &[usize], context: &str) -> crate::BuiltinResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            repmat_invalid_factors(format!("{context}: requested output exceeds maximum size"))
        })
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use futures::executor::block_on;

    fn repmat_builtin(value: Value, rest: Vec<Value>) -> crate::BuiltinResult<Value> {
        block_on(super::repmat_builtin(
            value,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
    }
    use crate::builtins::common::test_support;
    use runmat_accelerate_api::{
        HostIntegerDataView, HostIntegerTensorView, HostTensorView, IntegerElementType,
    };
    use runmat_value::{IntValue, IntegerComplexStorage, IntegerStorage, NumericStorage, Tensor};

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repeats_matrix_with_vector_reps() {
        let tensor = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap();
        let result = repmat_builtin(
            Value::Tensor(tensor),
            vec![Value::Tensor(
                Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap(),
            )],
        )
        .expect("repmat");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[4, 6]);
                let rows = t.shape()[0];
                let values = t.as_f64_slice().expect("double output");
                for col in 0..t.shape()[1] {
                    let expected = if col % 2 == 0 {
                        vec![1.0, 3.0, 1.0, 3.0]
                    } else {
                        vec![2.0, 4.0, 2.0, 4.0]
                    };
                    let start = col * rows;
                    let end = start + rows;
                    assert_eq!(&values[start..end], expected.as_slice());
                }
            }
            other => panic!("expected tensor output, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_accepts_column_vector_arguments() {
        let tensor = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap();
        let reps = Tensor::new(vec![2.0, 3.0], vec![2, 1]).unwrap();
        let result =
            repmat_builtin(Value::Tensor(tensor), vec![Value::Tensor(reps)]).expect("repmat");
        match result {
            Value::Tensor(t) => assert_eq!(t.shape(), &[4, 6]),
            other => panic!("expected tensor output, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn scalar_replication_factor_expands_all_dims() {
        let row = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
        let sparse = |x| {
            Value::SparseTensor(
                runmat_value::SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![x]).unwrap(),
            )
        };
        let result = repmat_builtin(
            Value::Tensor(row.clone()),
            vec![Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");
        assert_eq!(
            result,
            repmat_builtin(Value::Tensor(row.clone()), vec![sparse(2.)]).unwrap()
        );
        assert_eq!(
            result,
            repmat_builtin(Value::Tensor(row.clone()), vec![sparse(2.), sparse(2.)]).unwrap()
        );
        assert!(repmat_builtin(Value::Tensor(row), vec![sparse(1.5)]).is_err());
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 6]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[test]
    fn repmat_parses_typed_integer_replication_factors_exactly() {
        // Rejected resident metadata and abandoned call futures never consult
        // a provider or retire a borrowed allocation.
        let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
        let allocation = owner
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F32,
                runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
            )
            .unwrap();
        let future = super::repmat_builtin(
            Value::Num(1.0),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                allocation.handle.clone(),
            )]),
        );
        drop(future);
        assert_eq!(allocation.probe.retirements(), 0);
        let error = repmat_builtin(
            Value::Num(1.0),
            vec![Value::GpuTensor(allocation.handle.clone())],
        )
        .expect_err("complex controls rejected before gather");
        assert!(error.message().contains("unsupported size control"));
        allocation
            .handle
            .allocation_lease()
            .validate_live()
            .unwrap();
        drop(allocation.handle);
        assert_eq!(allocation.probe.retirements(), 1);
        let large = 9_007_199_254_740_993_u64;
        let scalar = Tensor::new_integer(IntegerStorage::U64(vec![large]), vec![1, 1]).unwrap();
        assert_eq!(
            block_on(parse_replication_scalar(&Value::Tensor(scalar))).unwrap(),
            large as usize
        );
        #[cfg(target_pointer_width = "64")]
        test_support::with_test_provider(|provider| {
            let handle = provider
                .upload_integer(&HostIntegerTensorView {
                    data: HostIntegerDataView::U64(&[large]),
                    shape: &[1, 1],
                })
                .expect("resident replication factor");
            assert_eq!(
                block_on(parse_replication_scalar(&Value::GpuTensor(handle.clone())))
                    .expect("exact gathered factor"),
                large as usize
            );
            handle
                .allocation_lease()
                .validate_live()
                .expect("borrowed control remains live");
        });

        let vector = Tensor::new_integer(IntegerStorage::U64(vec![large, 0]), vec![1, 2]).unwrap();
        assert_eq!(
            block_on(parse_replication_vector(&Value::Tensor(vector))).unwrap(),
            vec![large as usize, 0]
        );
        assert!(block_on(parse_replication_scalar(&Value::Num(usize::MAX as f64))).is_err());
        assert!(block_on(parse_replication_scalar(&Value::Num(
            (usize::MAX as f64) + 1.0
        )))
        .is_err());
    }

    #[test]
    fn repmat_rejects_negative_typed_integer_replication_factors() {
        let scalar = Tensor::new_integer(IntegerStorage::I64(vec![-1]), vec![1, 1]).unwrap();
        assert!(block_on(parse_replication_scalar(&Value::Tensor(scalar))).is_err());

        let vector = Tensor::new_integer(IntegerStorage::I64(vec![2, -1]), vec![1, 2]).unwrap();
        assert!(block_on(parse_replication_vector(&Value::Tensor(vector))).is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_high_dim_numeric() {
        let base_data: Vec<f64> = (0..6).map(|v| v as f64).collect();
        let tensor = Tensor::new(base_data.clone(), vec![1, 3, 2]).unwrap();
        let result = repmat_builtin(
            Value::Tensor(tensor),
            vec![
                Value::Int(IntValue::I32(2)),
                Value::Int(IntValue::I32(1)),
                Value::Int(IntValue::I32(3)),
            ],
        )
        .expect("repmat");
        match result {
            Value::Tensor(out) => {
                assert_eq!(out.shape(), &[2, 3, 6]);
                let values = out.as_f64_slice().expect("double output");
                let rows = out.shape()[0];
                let cols = out.shape()[1];
                let depth = out.shape()[2];
                for k in 0..depth {
                    for j in 0..cols {
                        for i in 0..rows {
                            let idx = i + rows * (j + cols * k);
                            let base_col = j % 3;
                            let base_depth = k % 2;
                            let base_idx = base_col + 3 * base_depth;
                            assert_eq!(values[idx], base_data[base_idx]);
                        }
                    }
                }
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn logical_array_replication_preserves_type() {
        let logical = LogicalArray::new(vec![1, 0, 1], vec![3, 1]).unwrap();
        let result =
            repmat_builtin(Value::LogicalArray(logical), vec![Value::from(2.0)]).expect("repmat");
        match result {
            Value::LogicalArray(la) => {
                assert_eq!(la.shape, vec![6, 2]);
                let rows = la.shape[0];
                for col in 0..la.shape[1] {
                    let expected = vec![1u8, 0, 1, 1, 0, 1];
                    let start = col * rows;
                    let end = start + rows;
                    assert_eq!(&la.data[start..end], expected.as_slice());
                }
            }
            other => panic!("expected logical array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_bool_scalar_returns_logical() {
        let result =
            repmat_builtin(Value::Bool(true), vec![Value::Int(IntValue::I32(2))]).expect("repmat");
        match result {
            Value::LogicalArray(la) => {
                assert_eq!(la.shape, vec![2, 2]);
                assert!(la.data.iter().all(|&b| b == 1));
            }
            other => panic!("expected logical array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn char_array_replication_tiles_rows_and_cols() {
        let ca = CharArray::from_unicode_scalars("hi".chars().collect(), 1, 2).unwrap();
        let result = repmat_builtin(
            Value::CharArray(ca),
            vec![Value::from(2.0), Value::from(3.0)],
        )
        .expect("repmat");
        match result {
            Value::CharArray(out) => {
                assert_eq!(out.rows, 2);
                assert_eq!(out.cols, 6);
                let text = runmat_value::decode_utf16_code_units(out.data())
                    .expect("valid UTF-16 fixture text");
                assert_eq!(text, "hihihihihihi");
            }
            other => panic!("expected char array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_char_rejects_high_dim() {
        let ca = CharArray::from_unicode_scalars("hi".chars().collect(), 1, 2).unwrap();
        let reps = Tensor::new(vec![2.0, 1.0, 2.0], vec![1, 3]).unwrap();
        let err =
            repmat_builtin(Value::CharArray(ca), vec![Value::Tensor(reps)]).expect_err("repmat");
        assert!(err.to_string().contains("two dimensions"));
        assert_eq!(err.identifier(), REPMAT_ERROR_INVALID_FACTORS.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn zero_replication_yields_empty_dimension() {
        let shape = [u32::MAX as usize, u32::MAX as usize, 2, 0];
        let (empty, output_shape) =
            repmat_column_major::<f64>(&[], &shape, &[1, 1, 1, 1], "repmat").unwrap();
        assert!(empty.is_empty());
        assert_eq!(output_shape, shape);
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
        let result = repmat_builtin(
            Value::Tensor(tensor),
            vec![Value::Int(IntValue::I32(0)), Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[0, 2]);
                assert!(t.is_empty());
            }
            other => panic!("expected empty tensor, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_errors_on_fractional_replication() {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let err =
            repmat_builtin(Value::Tensor(tensor), vec![Value::Num(1.5)]).expect_err("repmat err");
        assert!(err.to_string().contains("integer"));
        assert_eq!(err.identifier(), REPMAT_ERROR_INVALID_FACTORS.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_errors_on_negative_factor() {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let err = repmat_builtin(Value::Tensor(tensor), vec![Value::Int(IntValue::I32(-1))])
            .expect_err("repmat err");
        assert!(err.to_string().contains("non-negative"));
        assert_eq!(err.identifier(), REPMAT_ERROR_INVALID_FACTORS.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_errors_on_infinite_factor() {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let err = repmat_builtin(Value::Tensor(tensor), vec![Value::Num(f64::INFINITY)])
            .expect_err("repmat err");
        assert!(err.to_string().contains("finite"));
        assert_eq!(err.identifier(), REPMAT_ERROR_INVALID_FACTORS.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_requires_replication_factors_identifier() {
        let tensor = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
        let err = repmat_builtin(Value::Tensor(tensor), Vec::new()).expect_err("repmat err");
        assert_eq!(err.identifier(), REPMAT_ERROR_MISSING_FACTORS.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_complex_scalar_tiles() {
        let result = repmat_builtin(
            Value::Complex(1.0, -2.0),
            vec![Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");
        match result {
            Value::ComplexTensor(ct) => {
                assert_eq!(ct.shape(), &[2, 2]);
                assert!(ct
                    .materialize_f64()
                    .iter()
                    .all(|&(re, im)| re == 1.0 && im == -2.0));
            }
            other => panic!("expected complex tensor, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_complex_tensor_tiles_entries() {
        let base = ComplexTensor::new(vec![(1.0, 0.0), (0.0, 1.0)], vec![1, 2]).unwrap();
        let result = repmat_builtin(
            Value::ComplexTensor(base.clone()),
            vec![Value::Int(IntValue::I32(3)), Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");
        match result {
            Value::ComplexTensor(ct) => {
                assert_eq!(ct.shape(), &[3, 4]);
                let rows = ct.rows();
                let cols = ct.cols();
                let base_rows = base.rows();
                let base_cols = base.cols();
                for col in 0..cols {
                    let orig_col = col % base_cols;
                    for row in 0..rows {
                        let orig_row = row % base_rows;
                        let idx = row + col * rows;
                        let expected_idx = orig_row + orig_col * base_rows;
                        assert_eq!(
                            ct.materialize_f64()[idx],
                            base.materialize_f64()[expected_idx]
                        );
                    }
                }
            }
            other => panic!("expected complex tensor, got {other:?}"),
        }
    }

    #[test]
    fn repmat_typed_complex_integer_preserves_exact_paired_storage() {
        let complex = ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![9_223_372_036_854_775_808, u64::MAX]),
                IntegerStorage::U64(vec![7, 8]),
            )
            .expect("storage"),
            vec![1, 2],
        )
        .expect("complex");
        let value = repmat_builtin(
            Value::ComplexTensor(complex),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");

        let Value::ComplexTensor(output) = value else {
            panic!("expected complex tensor");
        };
        assert_eq!(output.shape(), &[2, 4]);
        assert_eq!(
            output
                .integer_storage()
                .as_ref()
                .map(|storage| (storage.real(), storage.imag())),
            Some((
                &IntegerStorage::U64(vec![
                    9_223_372_036_854_775_808,
                    9_223_372_036_854_775_808,
                    u64::MAX,
                    u64::MAX,
                    9_223_372_036_854_775_808,
                    9_223_372_036_854_775_808,
                    u64::MAX,
                    u64::MAX,
                ]),
                &IntegerStorage::U64(vec![7, 7, 8, 8, 7, 7, 8, 8]),
            ))
        );
    }

    #[test]
    fn repmat_preserves_all_exact_real_integer_classes() {
        let storages = [
            IntegerStorage::I8(vec![-2, 7]),
            IntegerStorage::I16(vec![-300, 400]),
            IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
            IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
            IntegerStorage::U8(vec![0, u8::MAX]),
            IntegerStorage::U16(vec![0, u16::MAX]),
            IntegerStorage::U32(vec![0, u32::MAX]),
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        ];

        for storage in storages {
            let values = storage.exact_values();
            let tensor = Tensor::new_integer(storage.clone(), vec![1, 2]).expect("tensor");
            let Value::Tensor(output) = repmat_builtin(
                Value::Tensor(tensor),
                vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(2))],
            )
            .expect("repmat") else {
                panic!("expected exact real integer tensor");
            };
            assert_eq!(output.shape(), &[2, 4]);
            assert_eq!(
                output.integer_storage(),
                Some(
                    &storage
                        .from_exact_values_like(vec![
                            values[0].clone(),
                            values[0].clone(),
                            values[1].clone(),
                            values[1].clone(),
                            values[0].clone(),
                            values[0].clone(),
                            values[1].clone(),
                            values[1].clone(),
                        ])
                        .expect("expected tiled storage")
                )
            );
        }

        let Value::Tensor(scalar) = repmat_builtin(
            Value::Int(IntValue::U64(u64::MAX)),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(3))],
        )
        .expect("scalar repmat") else {
            panic!("expected exact real integer scalar output");
        };
        assert_eq!(scalar.shape(), &[2, 3]);
        assert_eq!(
            scalar.integer_storage(),
            Some(&IntegerStorage::U64(vec![u64::MAX; 6]))
        );

        let tensor =
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).expect("tensor");
        let Value::Tensor(empty) = repmat_builtin(
            Value::Tensor(tensor),
            vec![Value::Int(IntValue::I32(0)), Value::Int(IntValue::I32(2))],
        )
        .expect("empty repmat") else {
            panic!("expected exact empty integer tensor");
        };
        assert_eq!(empty.shape(), &[0, 2]);
        assert_eq!(
            empty.integer_storage(),
            Some(&IntegerStorage::U64(Vec::new()))
        );
    }

    #[test]
    fn repmat_preserves_native_single_storage() {
        let tensor =
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.5]), vec![1, 2])
                .expect("single tensor");
        let Value::Tensor(output) = repmat_builtin(
            Value::Tensor(tensor),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(2))],
        )
        .expect("repmat") else {
            panic!("expected single tensor");
        };
        assert_eq!(output.shape(), &[2, 4]);
        assert_eq!(
            output.into_numeric_storage().expect("single storage"),
            NumericStorage::F32(vec![1.25, 1.25, -2.5, -2.5, 1.25, 1.25, -2.5, -2.5])
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_cell_array_tiles_values() {
        let cell = CellArray::new(vec![Value::Num(1.0), Value::Num(2.0)], 1, 2).unwrap();
        let result = repmat_builtin(
            Value::Cell(cell),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(2))],
        )
        .expect("repmat");
        match result {
            Value::Cell(out) => {
                assert_eq!(out.rows, 2);
                assert_eq!(out.cols, 4);
                for r in 0..out.rows {
                    for c in 0..out.cols {
                        let value = out.get(r, c).expect("cell element");
                        let expected = if c % 2 == 0 { 1.0 } else { 2.0 };
                        match value {
                            Value::Num(n) => assert_eq!(n, expected),
                            other => panic!("expected numeric cell element, got {other:?}"),
                        }
                    }
                }
            }
            other => panic!("expected cell array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_gpu_roundtrip() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
            let view = HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result =
                repmat_builtin(Value::GpuTensor(handle), vec![Value::Int(IntValue::I32(2))])
                    .expect("repmat");
            let gathered = test_support::gather(result).expect("gather");
            assert_eq!(gathered.shape(), &[4, 2]);
            assert_eq!(
                gathered.materialize_f64(),
                vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
            );
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_gpu_integer_fallback_preserves_exact_storage_resident() {
        test_support::with_test_provider(|provider| {
            let values = [9_007_199_254_740_993_u64, u64::MAX];
            let handle = provider
                .upload_integer(&HostIntegerTensorView {
                    data: HostIntegerDataView::U64(&values),
                    shape: &[2, 1],
                })
                .expect("upload integer");
            let result =
                repmat_builtin(Value::GpuTensor(handle), vec![Value::Int(IntValue::I32(2))])
                    .expect("repmat integer gpu");
            let Value::GpuTensor(handle) = result else {
                panic!("expected resident gpuArray");
            };
            assert_eq!(
                runmat_accelerate_api::handle_integer_type(&handle),
                Some(IntegerElementType::U64)
            );
            let gathered = test_support::gather(Value::GpuTensor(handle)).expect("gather");
            assert_eq!(gathered.shape(), &[4, 2]);
            assert_eq!(
                gathered.integer_storage(),
                Some(&IntegerStorage::U64(vec![
                    9_007_199_254_740_993,
                    u64::MAX,
                    9_007_199_254_740_993,
                    u64::MAX,
                    9_007_199_254_740_993,
                    u64::MAX,
                    9_007_199_254_740_993,
                    u64::MAX,
                ]))
            );
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn repmat_string_scalar() {
        let result =
            repmat_builtin(Value::String("runmat".into()), vec![Value::from(2.0)]).expect("repmat");
        match result {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![2, 2]);
                assert_eq!(
                    sa.data(),
                    vec![
                        "runmat".to_string(),
                        "runmat".to_string(),
                        "runmat".to_string(),
                        "runmat".to_string()
                    ]
                );
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn repmat_wgpu_matches_cpu() {
        let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        );
        let tensor = Tensor::new(vec![1.0, 4.0, 2.0, 5.0], vec![2, 2]).unwrap();
        let cpu_value = repmat_builtin(
            Value::Tensor(tensor.clone()),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(3))],
        )
        .expect("repmat cpu");
        let cpu_tensor = match cpu_value {
            Value::Tensor(t) => t,
            other => panic!("expected tensor, got {other:?}"),
        };
        let provider = runmat_accelerate_api::provider().expect("provider");
        let view = HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let handle = provider.upload(&view).expect("upload");
        let gpu_value = repmat_builtin(
            Value::GpuTensor(handle),
            vec![Value::Int(IntValue::I32(2)), Value::Int(IntValue::I32(3))],
        )
        .expect("repmat gpu");
        let gathered = test_support::gather(gpu_value).expect("gather");
        assert_eq!(gathered.shape(), cpu_tensor.shape());
        assert_eq!(gathered.materialize_f64(), cpu_tensor.materialize_f64());
    }
}
