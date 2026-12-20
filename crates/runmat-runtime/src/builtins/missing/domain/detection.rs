use super::numeric::{integer_size_to_usize, is_missing_text, scalar_text, scalar_usize};
use super::*;

pub(super) fn parse_size_args(args: &[Value]) -> BuiltinResult<Vec<usize>> {
    if args.is_empty() {
        return Ok(vec![1, 1]);
    }
    if args.len() == 1 {
        match &args[0] {
            Value::Tensor(tensor) => return tensor_shape_as_size(tensor),
            Value::Int(_) | Value::Num(_) => {
                let n = scalar_usize(&args[0], "missing size")?;
                return Ok(vec![n, n]);
            }
            Value::String(s) if s.as_str().is_some_and(|s| s.eq_ignore_ascii_case("like")) => {
                return Err(invalid_argument(
                    "missing: 'like' requires a prototype value",
                ));
            }
            _ => {}
        }
    }
    let mut out = Vec::with_capacity(args.len());
    let mut idx = 0;
    while idx < args.len() {
        if scalar_text(&args[idx])?
            .map(|text| text.eq_ignore_ascii_case("like"))
            .unwrap_or(false)
        {
            if idx + 1 >= args.len() {
                return Err(invalid_argument(
                    "missing: 'like' requires a prototype value",
                ));
            }
            idx += 2;
            continue;
        }
        out.push(scalar_usize(&args[idx], "missing size")?);
        idx += 1;
    }
    if out.is_empty() {
        Ok(vec![1, 1])
    } else {
        Ok(out)
    }
}

pub(super) fn tensor_shape_as_size(tensor: &Tensor) -> BuiltinResult<Vec<usize>> {
    if let Some(storage) = tensor.integer_storage() {
        return (0..storage.len())
            .map(|index| {
                let value = storage.value_at(index).ok_or_else(|| {
                    internal_error("missing: integer size vector storage length mismatch")
                })?;
                integer_size_to_usize(&value, "missing size")
            })
            .collect();
    }
    let values = tensor_utils::tensor_values_f64_cow(tensor);
    if values.is_empty() {
        return Ok(vec![0, 0]);
    }
    values
        .iter()
        .map(|value| {
            if !value.is_finite() || *value < 0.0 || value.fract() != 0.0 {
                return Err(invalid_argument(
                    "missing: sizes must be nonnegative finite integers",
                ));
            }
            if *value > usize::MAX as f64 {
                return Err(invalid_argument("missing: size exceeds platform limits"));
            }
            if usize::BITS == 64 && *value == usize::MAX as f64 {
                return Err(invalid_argument("missing: size exceeds platform limits"));
            }
            Ok(*value as usize)
        })
        .collect()
}

pub(super) fn missing_string_array(shape: Vec<usize>) -> BuiltinResult<Value> {
    let count = element_count(&shape)?;
    let array = StringArray::from_elements_unbounded(
        vec![runmat_value::StringElement::Missing; count],
        shape,
    )
    .map_err(internal_error)?;
    Ok(Value::StringArray(array))
}

pub(super) fn element_count(shape: &[usize]) -> BuiltinResult<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| invalid_argument("array size is too large"))
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecursiveMissingPurpose {
    Observe,
    LegacyCleanup,
}

pub(super) fn ismissing_value(value: &Value) -> BuiltinResult<Value> {
    recursive_missing_mask(value, RecursiveMissingPurpose::Observe)
}

fn recursive_missing_mask(value: &Value, purpose: RecursiveMissingPurpose) -> BuiltinResult<Value> {
    if purpose == RecursiveMissingPurpose::LegacyCleanup {
        use runmat_types::standard;
        match value {
            Value::CharArray(array) => {
                let flags = super::numeric::char_rows(array)?
                    .iter()
                    .map(|text| u8::from(text.trim().is_empty()))
                    .collect();
                return LogicalArray::new(flags, vec![array.rows, 1])
                    .map(Value::LogicalArray)
                    .map_err(internal_error);
            }
            Value::Object(object)
                if object.is_class(standard::CATEGORICAL)
                    || object.is_class(standard::CALENDAR_DURATION) =>
            {
                // The legacy transforms have no typed replacement or selection
                // path for these classes. Do not feed them a whole-value match
                // from the new per-observation detector.
                return Ok(Value::Bool(false));
            }
            _ => {}
        }
    }
    if let Some(mask) = standard_class_mask(None, value)? {
        // Internal cleanup routines consume dense logical row masks.
        if let Value::SparseTensor(sparse) = mask {
            return sparse
                .to_dense_logical()
                .map(Value::LogicalArray)
                .map_err(internal_error);
        }
        return Ok(mask);
    }
    match value {
        Value::Num(n) => Ok(Value::Bool(n.is_nan())),
        Value::Complex(re, im) => Ok(Value::Bool(re.is_nan() || im.is_nan())),
        Value::Int(_) | Value::Bool(_) | Value::FunctionHandle(_) | Value::ClassRef(_) => {
            Ok(Value::Bool(false))
        }
        Value::String(s) => Ok(Value::Bool(is_missing_text(s))),
        Value::Cell(cell) => {
            let mut data = Vec::with_capacity(cell.data().len());
            for item in cell.data() {
                let missing = match item {
                    Value::CharArray(array) if purpose == RecursiveMissingPurpose::Observe => {
                        is_empty_character_array(array)?
                    }
                    _ => any_missing_with(item, purpose)?,
                };
                data.push(u8::from(missing));
            }
            Ok(Value::LogicalArray(
                LogicalArray::new(data, vec![cell.rows, cell.cols]).map_err(internal_error)?,
            ))
        }
        Value::Struct(st) => {
            let mut out = runmat_value::UnboundedStructValueBuilder::new();
            for (name, field) in &st.fields {
                out.insert(name, recursive_missing_mask(field, purpose)?);
            }
            Ok(Value::Struct(out.finish()))
        }
        Value::StructArray(array) => {
            crate::aggregate::structure::operations::map_identity_preserving(array, |field| {
                recursive_missing_mask(&field, purpose)
            })
            .map(Value::StructArray)
        }
        Value::Object(object) if is_tabular_object(object) => {
            ismissing_table_with(object, |value, rows| {
                row_mask_from_value(recursive_missing_mask(value, purpose)?, rows)
            })
        }
        Value::OutputList(values) => {
            let mut data = Vec::with_capacity(values.len());
            for item in values {
                data.push(u8::from(any_missing_with(item, purpose)?));
            }
            Ok(Value::LogicalArray(
                LogicalArray::new(data, vec![1, values.len()]).map_err(internal_error)?,
            ))
        }
        _ => Ok(Value::Bool(false)),
    }
}

fn is_empty_character_array(array: &CharArray) -> BuiltinResult<bool> {
    array.validate_layout().map_err(internal_error)?;
    Ok(array.data().is_empty())
}

/// Public ismissing uses container rules without recursive field inspection.
pub(super) fn public_container_mask(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<Option<Value>> {
    match value {
        Value::Struct(_) => exact_mask(runtime, &[1, 1], |_| Ok(false)).map(Some),
        Value::StructArray(array) => exact_mask(runtime, array.shape(), |_| Ok(false)).map(Some),
        Value::Cell(cell) => {
            cell.validate_layout().map_err(internal_error)?;
            let mut characters = false;
            let mut noncharacters = false;
            exact_mask(runtime, cell.shape(), |index| {
                let entry = cell
                    .get_column_major(index)
                    .ok_or_else(|| internal_error("ismissing: invalid cell layout"))?;
                let empty = match entry {
                    Value::CharArray(array) => {
                        characters = true;
                        is_empty_character_array(array)?
                    }
                    _ => {
                        noncharacters = true;
                        false
                    }
                };
                if characters && noncharacters {
                    return Err(unsupported_type(
                        "ismissing: mixed character/noncharacter cells require a release-pinned missing-value oracle",
                    ));
                }
                Ok(empty)
            })
            .map(Some)
        }
        _ => Ok(None),
    }
}

/// Standard class masks share the exact categorical decoder and temporal
/// component storage. No labels, floating mirrors or scalar tensors are made.
pub(super) fn standard_class_mask(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<Option<Value>> {
    use runmat_types::standard;
    match value {
        Value::Object(object) if object.is_class(standard::MISSING) => Ok(Some(Value::Bool(true))),
        Value::SparseTensor(tensor) => sparse_mask(runtime, tensor).map(Some),
        Value::Tensor(tensor) => exact_mask(runtime, tensor.shape(), |index| {
            tensor
                .numeric_value_at(index)
                .map(|value| value.materialize_f64().is_nan())
                .ok_or_else(|| internal_error("ismissing: invalid numeric layout"))
        })
        .map(Some),
        Value::ComplexTensor(tensor) => exact_mask(runtime, tensor.shape(), |index| {
            tensor
                .numeric_value_at(index)
                .map(|(re, im)| re.materialize_f64().is_nan() || im.materialize_f64().is_nan())
                .ok_or_else(|| internal_error("ismissing: invalid complex layout"))
        })
        .map(Some),
        Value::LogicalArray(array) => {
            if element_count(&array.shape)? != array.len() {
                return Err(internal_error("ismissing: invalid logical layout"));
            }
            exact_mask(runtime, &array.shape, |_| Ok(false)).map(Some)
        }
        Value::StringArray(array) => {
            array.validate_layout().map_err(internal_error)?;
            exact_mask(runtime, &array.shape, |index| {
                Ok(array.data()[index].is_missing())
            })
            .map(Some)
        }
        Value::CharArray(array) => {
            array.validate_layout().map_err(internal_error)?;
            exact_mask(runtime, array.shape(), |_| Ok(false)).map(Some)
        }
        Value::Object(object) if object.is_class(standard::CATEGORICAL) => {
            let view = crate::builtins::table::categorical_label_view(object)?;
            exact_mask(runtime, view.shape(), |index| {
                view.observation_label_at(index)
                    .map(|label| label.is_none())
            })
            .map(Some)
        }
        Value::Object(object)
            if object.is_class(standard::CALENDAR_DURATION)
                || object.is_class(standard::DATETIME)
                || object.is_class(standard::DURATION) =>
        {
            let calendar = object.is_class(standard::CALENDAR_DURATION);
            if let Some(zoned) = runmat_value::zoned_datetime::ZonedArray::from_object(object)
                .map_err(internal_error)?
            {
                return exact_mask(runtime, zoned.shape(), |index| {
                    zoned
                        .at(index)
                        .map(|instant| instant.is_none())
                        .map_err(internal_error)
                })
                .map(Some);
            }
            let first_name = if calendar {
                runmat_builtins::CALENDAR_MONTHS_PROPERTY
            } else if object.is_class(standard::DATETIME) {
                runmat_builtins::DATETIME_SERIAL_PROPERTY
            } else {
                runmat_builtins::DURATION_DAYS_PROPERTY
            };
            let first = temporal_component(object, first_name)?;
            let second = calendar
                .then(|| temporal_component(object, runmat_builtins::CALENDAR_DAYS_PROPERTY))
                .transpose()?;
            let shape = component_shape(first);
            if second.is_some_and(|second| component_shape(second) != shape) {
                return Err(internal_error(
                    "ismissing: temporal component shapes differ",
                ));
            }
            exact_mask(runtime, shape, |index| {
                Ok(component_nan(first, index)?
                    || second
                        .map(|value| component_nan(value, index))
                        .transpose()?
                        .unwrap_or(false))
            })
            .map(Some)
        }
        _ => Ok(None),
    }
}

fn sparse_mask(
    runtime: Option<&crate::context::RuntimeContext>,
    tensor: &runmat_value::SparseTensor,
) -> BuiltinResult<Value> {
    use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationReceipt};
    let failed = |cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:ismissing:AllocationFailed",
            "ismissing: sparse mask authority",
            cause,
        )
    };
    let owner = HostAllocationReceipt::capture_owner(runtime).map_err(failed)?;
    let check = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(failed),
        None => Ok(()),
    };
    check()?;
    // Borrow the existing CSC owners; validation retains no second index store.
    let mut topology = runmat_value::SparseCscValidation::new(
        tensor.rows,
        tensor.cols,
        tensor.col_ptrs.clone(),
        tensor.row_indices.clone(),
        tensor.nnz(),
    )
    .map_err(internal_error)?;
    loop {
        let done = topology
            .advance(std::num::NonZeroUsize::new(1024).unwrap())
            .map_err(internal_error)?;
        check()?;
        if done {
            break;
        }
    }
    use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
    use runmat_value::{ExactHostSparseClass, ExactHostSparseTensorAllocation, SparseTensor};
    // Implicit zeros and stored logical or integer values are never missing.
    let missing = |position: usize| {
        if tensor.is_logical() || tensor.integer_storage().is_some() {
            Ok(false)
        } else if tensor.is_complex() {
            tensor
                .complex_value_at(position)
                .map(|runmat_value::ComplexElement(re, im)| re.is_nan() || im.is_nan())
                .ok_or_else(|| internal_error("ismissing: invalid complex sparse storage"))
        } else {
            tensor
                .numeric_value_at(position)
                .map(|value| value.materialize_f64().is_nan())
                .ok_or_else(|| internal_error("ismissing: invalid sparse storage"))
        }
    };
    let (rows, cols) = (tensor.rows, tensor.cols);
    let mut count = 0;
    for index in 0..tensor.nnz() {
        if index % 1024 == 0 {
            check()?;
        }
        count += usize::from(missing(index)?);
    }
    let class = ExactHostSparseClass::Logical;
    let raw =
        ExactHostSparseTensorAllocation::requested_bytes_for_dimensions(class, rows, cols, count)
            .map_err(|cause| failed(HostAllocationError::Numeric(cause)))?;
    let retained =
        HostAllocationPlan::retained_exact_output_bytes(raw as u64, class.retained_claim_count())
            .map_err(failed)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, retained).map_err(failed)?,
    )
    .map_err(failed)?;
    let mut output = match &receipt {
        Some(receipt) => Some(
            receipt
                .with_output_allocation(runtime.expect("managed context"), |permit| {
                    ExactHostSparseTensorAllocation::new(class, rows, cols, count, permit)
                })
                .map_err(failed)?,
        ),
        None => None,
    };
    let mut pointers = Vec::new();
    let mut indices = Vec::new();
    if output.is_none() {
        pointers
            .try_reserve_exact(cols + 1)
            .map_err(|_| failed(HostAllocationError::Overflow))?;
        indices
            .try_reserve_exact(count)
            .map_err(|_| failed(HostAllocationError::Overflow))?;
    }
    let mut written = 0;
    for col in 0..=cols {
        if col % 1024 == 0 {
            check()?;
        }
        if let Some(out) = &mut output {
            out.set_col_ptr(col, written).map_err(internal_error)?;
        } else {
            pointers.push(written);
        }
        if col == cols {
            break;
        }
        for index in tensor.col_ptrs[col]..tensor.col_ptrs[col + 1] {
            if index % 1024 == 0 {
                check()?;
            }
            if missing(index)? {
                let row = tensor.row_indices[index];
                if let Some(out) = &mut output {
                    out.set_row_index(written, row).map_err(internal_error)?;
                } else {
                    indices.push(row);
                }
                written += 1;
            }
        }
    }
    check()?;
    let mask = if let Some(output) = output {
        let mut valid = output.into_validation().map_err(internal_error)?;
        while !valid
            .advance(std::num::NonZeroUsize::new(1024).unwrap())
            .map_err(internal_error)?
        {
            check()?;
        }
        valid.into_tensor().map_err(internal_error)?
    } else {
        SparseTensor::new_logical(rows, cols, pointers, indices).map_err(internal_error)?
    };
    check()?;
    Ok(Value::SparseTensor(mask))
}

fn temporal_component<'a>(object: &'a ObjectInstance, field: &str) -> BuiltinResult<&'a Value> {
    match object.property(field) {
        Some(value @ Value::Num(_)) => Ok(value),
        Some(value @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => Ok(value),
        _ => Err(internal_error(format!(
            "ismissing: invalid temporal {field} storage"
        ))),
    }
}
fn component_shape(value: &Value) -> &[usize] {
    match value {
        Value::Tensor(tensor) => tensor.shape(),
        _ => &[1, 1],
    }
}
fn component_nan(value: &Value, index: usize) -> BuiltinResult<bool> {
    match value {
        Value::Num(value) => Ok(value.is_nan()),
        Value::Tensor(tensor) => tensor
            .numeric_value_at(index)
            .map(|value| value.materialize_f64().is_nan())
            .ok_or_else(|| internal_error("ismissing: invalid temporal component layout")),
        _ => unreachable!("checked temporal component"),
    }
}

pub(super) fn exact_mask(
    runtime: Option<&crate::context::RuntimeContext>,
    shape: &[usize],
    mut missing: impl FnMut(usize) -> BuiltinResult<bool>,
) -> BuiltinResult<Value> {
    use crate::context::host_allocation::{
        host_allocation_runtime_error, HostAllocationPlan, HostAllocationReceipt,
    };
    let failed = |cause| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:ismissing:AllocationFailed",
            "ismissing: logical mask allocation",
            cause,
        )
    };
    let bytes = HostAllocationPlan::retained_logical_tensor_bytes(shape).map_err(failed)?;
    let receipt =
        HostAllocationReceipt::admit(runtime, HostAllocationPlan::new(0, bytes).map_err(failed)?)
            .map_err(failed)?;
    let array = if let Some(receipt) = receipt {
        let runtime = runtime.expect("managed receipt has explicit context");
        receipt
            .with_output_construction(runtime, |permit| {
                let mut output = runmat_value::ExactHostLogicalTensorAllocation::new(shape, permit)
                    .map_err(|cause| failed(cause.into()))?;
                for (index, flag) in output.as_mut_slice().iter_mut().enumerate() {
                    if index % 1024 == 0 {
                        receipt.checkpoint(runtime).map_err(failed)?;
                    }
                    *flag = u8::from(missing(index)?);
                }
                receipt.checkpoint(runtime).map_err(failed)?;
                output.into_array().map_err(|cause| failed(cause.into()))
            })
            .map_err(failed)??
    } else {
        let count = element_count(shape)?;
        let mut flags = Vec::with_capacity(count);
        for index in 0..count {
            flags.push(u8::from(missing(index)?));
        }
        LogicalArray::new(flags, shape.to_vec()).map_err(internal_error)?
    };
    Ok(Value::LogicalArray(array))
}

pub(super) fn ismissing_table_public(object: &ObjectInstance) -> BuiltinResult<Value> {
    ismissing_table_with(object, |value, rows| {
        let mask = match public_container_mask(None, value)? {
            Some(mask) => mask,
            None => ismissing_value(value)?,
        };
        row_mask_from_value(mask, rows)
    })
}

pub(super) fn ismissing_table_with(
    object: &ObjectInstance,
    mut row_mask: impl FnMut(&Value, usize) -> BuiltinResult<Vec<u8>>,
) -> BuiltinResult<Value> {
    let height = table_height(object)?;
    let width = table_width(object)?;
    let names = table_variable_names_from_object(object)?;
    let variables = table_variables(object)?;
    let mut data = vec![0u8; height * width];
    for (col, name) in names.iter().enumerate() {
        let Some(value) = variables.fields.get(name) else {
            continue;
        };
        let mask = row_mask(value, height)?;
        for row in 0..height {
            if mask.get(row).copied().unwrap_or(0) != 0 {
                data[row + col * height] = 1;
            }
        }
    }
    Ok(Value::LogicalArray(
        LogicalArray::new(data, vec![height, width]).map_err(internal_error)?,
    ))
}

pub(super) fn any_missing(value: &Value) -> BuiltinResult<bool> {
    any_missing_with(value, RecursiveMissingPurpose::Observe)
}

pub(super) fn cleanup_has_missing(value: &Value) -> BuiltinResult<bool> {
    any_missing_with(value, RecursiveMissingPurpose::LegacyCleanup)
}

fn any_missing_with(value: &Value, purpose: RecursiveMissingPurpose) -> BuiltinResult<bool> {
    match recursive_missing_mask(value, purpose)? {
        Value::Bool(flag) => Ok(flag),
        Value::LogicalArray(array) => Ok(array.data.iter().any(|flag| *flag != 0)),
        Value::Struct(st) => {
            for field in st.fields.values() {
                if any_missing_with(field, purpose)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::StructArray(array) => {
            for field in array.field_names() {
                if let Some(values) = array.field_values(field) {
                    for value in values {
                        if any_missing_with(value, purpose)? {
                            return Ok(true);
                        }
                    }
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

pub(super) fn cleanup_row_mask(value: &Value, expected_rows: usize) -> BuiltinResult<Vec<u8>> {
    row_mask_from_value(
        recursive_missing_mask(value, RecursiveMissingPurpose::LegacyCleanup)?,
        expected_rows,
    )
}

pub(super) fn row_mask_from_value(
    mask_value: Value,
    expected_rows: usize,
) -> BuiltinResult<Vec<u8>> {
    match mask_value {
        Value::Bool(flag) => Ok(vec![u8::from(flag); expected_rows]),
        Value::LogicalArray(mask) => logical_array_mask_for_rows(&mask, expected_rows),
        _ => Err(unsupported_type("cannot build row missing mask for value")),
    }
}

pub(super) fn logical_array_mask_for_rows(
    mask: &LogicalArray,
    expected_rows: usize,
) -> BuiltinResult<Vec<u8>> {
    let rows = mask.shape.first().copied().unwrap_or(mask.data.len());
    let cols = mask.shape.get(1).copied().unwrap_or(1);
    if rows == expected_rows {
        let mut out = vec![0u8; expected_rows];
        for col in 0..cols {
            for (row, slot) in out.iter_mut().enumerate().take(expected_rows) {
                let idx = row + col * rows;
                if mask.data.get(idx).copied().unwrap_or(0) != 0 {
                    *slot = 1;
                }
            }
        }
        Ok(out)
    } else if mask.data.len() == expected_rows {
        Ok(mask.data.to_vec())
    } else {
        Err(invalid_argument(
            "missing mask shape does not match table height",
        ))
    }
}
