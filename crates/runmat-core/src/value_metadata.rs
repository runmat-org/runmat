use runmat_value::{IntValue, LogicalArray, NumericScalar, SparseTensor, Tensor, Value};

/// A scalar value in a workspace numeric preview.
///
/// Integer values retain their native class and exact magnitude until an
/// outer presentation boundary selects an encoding for them.
#[derive(Debug, Clone, PartialEq)]
pub enum NumericPreviewValue {
    Float(f64),
    Integer(IntValue),
}

/// MATLAB-style class name for a runtime value.
pub fn matlab_class_name(value: &Value) -> String {
    match value {
        Value::Num(_) | Value::Complex(_, _) => "double".to_string(),
        Value::Tensor(tensor) => tensor.numeric_dtype().class_name().to_string(),
        Value::SparseTensor(tensor) => tensor.class_name().to_string(),
        Value::ComplexTensor(tensor) => tensor.numeric_dtype().class_name().to_string(),
        Value::Int(iv) => iv.class_name().to_string(),
        Value::Bool(_) | Value::LogicalArray(_) => "logical".to_string(),
        Value::String(_) | Value::StringArray(_) => "string".to_string(),
        Value::CharArray(_) => "char".to_string(),
        Value::Symbolic(_) | Value::SymbolicArray(_) => "sym".to_string(),
        Value::Cell(_) => "cell".to_string(),
        Value::Struct(_) | Value::StructArray(_) => "struct".to_string(),
        Value::GpuTensor(_) => "gpuArray".to_string(),
        Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ScopedFunctionHandle(_) => "function_handle".to_string(),
        Value::HandleObject(handle) => handle.class_name.to_string(),
        Value::Listener(_) => "event.listener".to_string(),
        // Internal destructuring helper; shouldn't surface in user-facing values,
        // but handle it defensively for completeness.
        Value::OutputList(_) => "OutputList".to_string(),
        Value::ObjectArray(array) => array.class_name().to_string(),
        Value::Object(obj) => obj.class_name().to_string(),
        Value::ClassRef(_) => "meta.class".to_string(),
        Value::MException(_) => "MException".to_string(),
        Value::Future(_) => "parallel.Future".to_string(),
        Value::Task(_) => "parallel.Task".to_string(),
        Value::Pool(_) => "parallel.Pool".to_string(),
        Value::Job(_) => "parallel.Job".to_string(),
        Value::Distributed(_) => "distributed".to_string(),
        Value::Composite(_) => "Composite".to_string(),
        Value::Foreign(reference) => reference.type_identity.name.clone(),
    }
}

/// Returns the MATLAB-style shape for the provided value when applicable.
pub fn value_shape(value: &Value) -> Option<Vec<usize>> {
    match value {
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::Symbolic(_)
        | Value::Foreign(_) => Some(vec![1, 1]),
        Value::SymbolicArray(arr) => Some(arr.shape.to_vec()),
        Value::LogicalArray(arr) => Some(arr.shape.as_slice().to_vec()),
        Value::StringArray(sa) => Some(sa.shape.to_vec()),
        Value::String(_) => Some(vec![1, 1]),
        Value::CharArray(ca) => Some(ca.shape.to_vec()),
        Value::Tensor(t) => Some(t.shape().to_vec()),
        Value::SparseTensor(s) => Some(vec![s.rows, s.cols]),
        Value::ComplexTensor(t) => Some(t.shape().to_vec()),
        Value::Cell(ca) => Some(ca.shape.to_vec()),
        Value::StructArray(array) => Some(array.shape().to_vec()),
        Value::GpuTensor(handle) => Some(handle.shape().to_vec()),
        Value::Distributed(handle) => handle
            .global_shape
            .iter()
            .copied()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .ok(),
        Value::Composite(_) => Some(vec![1, 1]),
        Value::ObjectArray(array) => Some(array.shape().to_vec()),
        Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME) => {
            use runmat_value::zoned_datetime::ZonedArray;
            match ZonedArray::from_object(obj).ok()? {
                Some(zoned) => Some(zoned.shape().to_vec()),
                None => match obj.property(runmat_types::standard::DATETIME_SERIAL_PROPERTY) {
                    Some(Value::Tensor(tensor)) => Some(tensor.shape().to_vec()),
                    Some(Value::Num(_)) => Some(vec![1, 1]),
                    _ => None,
                },
            }
        }
        _ => None,
    }
}

/// Returns a MATLAB dtype label for numeric values when available.
pub fn numeric_dtype_label(value: &Value) -> Option<&'static str> {
    match value {
        Value::Num(_) | Value::Complex(_, _) => Some("double"),
        Value::Tensor(t) => Some(t.numeric_dtype().class_name()),
        Value::SparseTensor(s) => Some(s.class_name()),
        Value::LogicalArray(_) => Some("logical"),
        Value::Int(iv) => Some(iv.class_name()),
        Value::Distributed(handle) => match &handle.value.kind {
            runmat_types::ValueKindFact::Numeric(numeric) => Some(match numeric.class {
                runmat_types::NumericClass::Double => "double",
                runmat_types::NumericClass::Single => "single",
                runmat_types::NumericClass::Int8 => "int8",
                runmat_types::NumericClass::UInt8 => "uint8",
                runmat_types::NumericClass::Int16 => "int16",
                runmat_types::NumericClass::UInt16 => "uint16",
                runmat_types::NumericClass::Int32 => "int32",
                runmat_types::NumericClass::UInt32 => "uint32",
                runmat_types::NumericClass::Int64 => "int64",
                runmat_types::NumericClass::UInt64 => "uint64",
            }),
            runmat_types::ValueKindFact::Logical => Some("logical"),
            _ => None,
        },
        _ => None,
    }
}

/// Rough estimate of the in-memory footprint for the provided value, in bytes.
pub fn approximate_size_bytes(value: &Value) -> Option<u64> {
    Some(match value {
        Value::Num(_) | Value::Int(_) | Value::Complex(_, _) => 8,
        Value::Bool(_) => 1,
        Value::LogicalArray(arr) => arr.data.len() as u64,
        Value::Tensor(t) => (t.len() as u64).saturating_mul(t.numeric_dtype().byte_size() as u64),
        Value::SparseTensor(s) => sparse_tensor_memory_bytes(s),
        Value::ComplexTensor(t) => (t.len() as u64)
            .saturating_mul(t.numeric_dtype().byte_size() as u64)
            .saturating_mul(2),
        Value::String(s) => s.as_str().map_or(0, str::len) as u64,
        Value::StringArray(sa) => sa
            .data()
            .iter()
            .map(|s| s.as_str().map_or(0, str::len) as u64)
            .sum(),
        Value::CharArray(ca) => ca.data().len() as u64,
        Value::Symbolic(expr) => expr.to_string().len() as u64,
        Value::SymbolicArray(arr) => arr
            .data()
            .iter()
            .map(|expr| expr.to_string().len() as u64)
            .sum(),
        _ => return None,
    })
}

/// Rough estimate of the sparse tensor storage footprint, in bytes.
pub fn sparse_tensor_memory_bytes(sparse: &SparseTensor) -> u64 {
    sparse_tensor_memory_bytes_from_lengths(
        sparse.nnz(),
        sparse.value_byte_size(),
        sparse.row_indices.len(),
        sparse.col_ptrs.len(),
    )
}

fn sparse_tensor_memory_bytes_from_lengths(
    values_len: usize,
    value_byte_size: usize,
    row_indices_len: usize,
    col_ptrs_len: usize,
) -> u64 {
    (values_len as u64)
        .saturating_mul(value_byte_size as u64)
        .saturating_add(
            (row_indices_len as u64).saturating_mul(std::mem::size_of::<usize>() as u64),
        )
        .saturating_add((col_ptrs_len as u64).saturating_mul(std::mem::size_of::<usize>() as u64))
}

/// Produce a numeric preview (up to `limit` elements) for scalars and dense arrays.
pub fn preview_numeric_values(
    value: &Value,
    limit: usize,
) -> Option<(Vec<NumericPreviewValue>, bool)> {
    match value {
        Value::Num(n) => Some((vec![NumericPreviewValue::Float(*n)], false)),
        Value::Int(iv) => Some((vec![NumericPreviewValue::Integer(iv.clone())], false)),
        Value::Bool(flag) => Some((
            vec![NumericPreviewValue::Float(if *flag { 1.0 } else { 0.0 })],
            false,
        )),
        Value::Tensor(t) => Some(preview_tensor(t, limit)),
        Value::SparseTensor(s) if !s.is_complex() => Some(preview_sparse_tensor(s, limit)),
        Value::SparseTensor(_) => None,
        Value::LogicalArray(arr) => Some(preview_logical_slice(arr, limit)),
        Value::StringArray(_) | Value::String(_) | Value::CharArray(_) => None,
        Value::ComplexTensor(_) | Value::Complex(_, _) => None,
        Value::Cell(_)
        | Value::Symbolic(_)
        | Value::SymbolicArray(_)
        | Value::Struct(_)
        | Value::StructArray(_)
        | Value::ObjectArray(_)
        | Value::Object(_)
        | Value::HandleObject(_)
        | Value::Listener(_)
        | Value::OutputList(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ScopedFunctionHandle(_)
        | Value::ClassRef(_)
        | Value::MException(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_)
        | Value::Distributed(_)
        | Value::Composite(_)
        | Value::Foreign(_)
        | Value::GpuTensor(_) => None,
    }
}

fn preview_tensor(tensor: &Tensor, limit: usize) -> (Vec<NumericPreviewValue>, bool) {
    let preview_len = tensor.len().min(limit);
    let values = (0..preview_len)
        .map(|index| {
            let value = tensor
                .numeric_value_at(index)
                .expect("preview index is within authoritative tensor storage");
            match value {
                NumericScalar::F64(value) => NumericPreviewValue::Float(value),
                NumericScalar::F32(value) => NumericPreviewValue::Float(f64::from(value)),
                value => NumericPreviewValue::Integer(
                    value
                        .into_int_value()
                        .expect("non-floating numeric scalar must be an integer"),
                ),
            }
        })
        .collect();
    (values, tensor.len() > limit)
}

fn preview_sparse_tensor(sparse: &SparseTensor, limit: usize) -> (Vec<NumericPreviewValue>, bool) {
    let total_len = sparse.rows.saturating_mul(sparse.cols);
    let preview_len = total_len.min(limit);
    let mut preview = Vec::with_capacity(preview_len);
    if sparse.rows == 0 {
        return (preview, false);
    }
    for linear_index in 0..preview_len {
        let row = linear_index % sparse.rows;
        let col = linear_index / sparse.rows;
        preview.push(NumericPreviewValue::Float(
            sparse.get(row, col).unwrap_or(0.0),
        ));
    }
    (preview, total_len > limit)
}

fn preview_logical_slice(arr: &LogicalArray, limit: usize) -> (Vec<NumericPreviewValue>, bool) {
    let truncated = arr.data.len() > limit;
    let mut preview = Vec::with_capacity(arr.data.len().min(limit));
    for value in arr.data.iter().take(limit) {
        preview.push(NumericPreviewValue::Float(if *value == 0 {
            0.0
        } else {
            1.0
        }));
    }
    (preview, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{
        ComplexTensor, ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignRef,
        ForeignResourceKey, ForeignTypeIdentity, IntegerStorage, NumericDType, Tensor,
    };

    #[test]
    fn approximate_size_bytes_uses_authoritative_native_storage() {
        let cases = [
            (NumericDType::I8, 3),
            (NumericDType::I16, 6),
            (NumericDType::I32, 12),
            (NumericDType::I64, 24),
            (NumericDType::U8, 3),
            (NumericDType::U16, 6),
            (NumericDType::U32, 12),
            (NumericDType::U64, 24),
        ];
        for (dtype, expected_bytes) in cases {
            let tensor =
                Tensor::new_with_dtype(vec![1.0, 2.0, 3.0], vec![3, 1], dtype).expect("tensor");
            assert_eq!(
                approximate_size_bytes(&Value::Tensor(tensor)),
                Some(expected_bytes)
            );
        }

        let f32_tensor = Tensor::new_with_dtype(vec![1.0, 2.0, 3.0], vec![3, 1], NumericDType::F32)
            .expect("tensor");
        assert_eq!(approximate_size_bytes(&Value::Tensor(f32_tensor)), Some(12));

        let complex_single =
            ComplexTensor::from_f32(vec![(1.0, -1.0), (2.0, -2.0)], vec![2, 1]).unwrap();
        assert_eq!(
            matlab_class_name(&Value::ComplexTensor(complex_single.clone())),
            "single"
        );
        assert_eq!(
            approximate_size_bytes(&Value::ComplexTensor(complex_single)),
            Some(16)
        );
    }

    #[test]
    fn sparse_tensor_memory_bytes_uses_saturating_arithmetic() {
        let sparse =
            SparseTensor::new(3, 2, vec![0, 1, 2], vec![0, 2], vec![4.0, 5.0]).expect("sparse");
        let expected = (2 * std::mem::size_of::<f64>())
            + (2 * std::mem::size_of::<usize>())
            + (3 * std::mem::size_of::<usize>());

        assert_eq!(sparse_tensor_memory_bytes(&sparse), expected as u64);
        assert_eq!(
            sparse_tensor_memory_bytes_from_lengths(usize::MAX, usize::MAX, usize::MAX, usize::MAX,),
            u64::MAX
        );
    }

    #[test]
    fn logical_sparse_metadata_counts_only_authoritative_pattern_storage() {
        let sparse =
            SparseTensor::new_logical(3, 2, vec![0, 1, 2], vec![0, 2]).expect("logical sparse");
        let value = Value::SparseTensor(sparse);
        let expected = (2 * std::mem::size_of::<usize>()) + (3 * std::mem::size_of::<usize>());
        assert_eq!(matlab_class_name(&value), "logical");
        assert_eq!(numeric_dtype_label(&value), Some("logical"));
        assert_eq!(approximate_size_bytes(&value), Some(expected as u64));
    }

    #[test]
    fn datetime_object_shape_comes_from_internal_serial_tensor() {
        use runmat_types::standard::{
            DATETIME_INSTANT_NANOS_PROPERTY as NANOS, DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS,
            DATETIME_SERIAL_PROPERTY as SERIAL, DATETIME_TIME_ZONE_PROPERTY as ZONE,
        };
        use runmat_value::zoned_datetime::ZonedArrayAllocation;
        let mut object = runmat_value::UnboundedObjectBuilder::new("datetime");
        object.insert(
            SERIAL.to_string(),
            Value::Tensor(Tensor::new(vec![739351.0, 739352.0], vec![2, 1]).expect("tensor")),
        );

        assert_eq!(
            value_shape(&Value::Object(object.finish())),
            Some(vec![2, 1])
        );
        let fields = ZonedArrayAllocation::new(0).finish(&[2, 0, 3]).unwrap();
        let mut object = runmat_value::UnboundedObjectBuilder::new("datetime");
        object.insert(ZONE.to_string(), Value::from("+05:30"));
        for (name, value) in fields {
            assert!(matches!(name, SECONDS | NANOS));
            object.insert(name.to_string(), value);
        }
        let zoned = object.finish();
        assert_eq!(
            value_shape(&Value::Object(zoned.clone())),
            Some(vec![2, 0, 3])
        );
        let mut hybrid = zoned.into_unbounded_builder().unwrap();
        hybrid.insert(SERIAL.to_string(), Value::Num(0.));
        assert_eq!(value_shape(&Value::Object(hybrid.finish())), None);
    }

    #[test]
    fn foreign_reference_metadata_uses_declared_type_and_scalar_shape() {
        let value = Value::Foreign(ForeignRef::detached(
            ForeignResourceKey {
                host_identity: "browser-main".into(),
                handle: 5,
                generation: 1,
            },
            ForeignTypeIdentity {
                family: "web".into(),
                name: "dom.Element".into(),
                version: 1,
            },
            ForeignOwnership::Borrowed,
            ForeignAffinity::OriginThread,
            ForeignLifetime::External,
        ));
        assert_eq!(matlab_class_name(&value), "dom.Element");
        assert_eq!(value_shape(&value), Some(vec![1, 1]));
        assert_eq!(preview_numeric_values(&value, 8), None);
    }

    #[test]
    fn sparse_preview_uses_logical_column_major_values() {
        let sparse = SparseTensor::new(3, 3, vec![0, 1, 1, 3], vec![1, 0, 2], vec![4.0, 5.0, 6.0])
            .expect("sparse");

        assert_eq!(
            preview_numeric_values(&Value::SparseTensor(sparse), 9),
            Some((
                vec![0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 6.0]
                    .into_iter()
                    .map(NumericPreviewValue::Float)
                    .collect(),
                false
            ))
        );
    }

    #[test]
    fn sparse_preview_truncates_by_logical_element_count() {
        let sparse = SparseTensor::zeros(1000, 1000);

        assert_eq!(
            preview_numeric_values(&Value::SparseTensor(sparse), 3),
            Some((
                vec![0.0, 0.0, 0.0]
                    .into_iter()
                    .map(NumericPreviewValue::Float)
                    .collect(),
                true
            ))
        );
    }

    #[test]
    fn complex_sparse_values_do_not_claim_a_real_numeric_preview() {
        let sparse = SparseTensor::new_complex(1, 1, vec![0, 1], vec![0], vec![(1.0, 2.0)])
            .expect("complex sparse");
        assert_eq!(
            preview_numeric_values(&Value::SparseTensor(sparse), 1),
            None
        );
    }

    #[test]
    fn typed_integer_preview_preserves_exact_class_and_magnitude() {
        let values = vec![42, 9_007_199_254_740_993, u64::MAX];
        let tensor = Tensor::new_integer(IntegerStorage::U64(values.clone()), vec![3, 1])
            .expect("typed tensor");

        assert_eq!(
            preview_numeric_values(&Value::Tensor(tensor), 2),
            Some((
                vec![
                    NumericPreviewValue::Integer(IntValue::U64(values[0])),
                    NumericPreviewValue::Integer(IntValue::U64(values[1])),
                ],
                true
            ))
        );
        assert_eq!(
            preview_numeric_values(&Value::Int(IntValue::U64(u64::MAX)), 1),
            Some((
                vec![NumericPreviewValue::Integer(IntValue::U64(u64::MAX))],
                false
            ))
        );
    }

    #[test]
    fn native_single_preview_reads_authoritative_f32_values() {
        let values = vec![0.1_f32, f32::MAX, -0.0];
        let tensor = Tensor::from_f32(values.clone(), vec![3, 1]).expect("single tensor");

        assert_eq!(
            preview_numeric_values(&Value::Tensor(tensor), 2),
            Some((
                vec![
                    NumericPreviewValue::Float(f64::from(values[0])),
                    NumericPreviewValue::Float(f64::from(values[1])),
                ],
                true
            ))
        );
    }
}
