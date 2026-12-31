use super::*;

pub(super) fn evaluate_logical(
    kind: TopKKind,
    logical: LogicalArray,
    args: &TopKArgs,
) -> BuiltinResult<TopKEvaluation> {
    let shape = logical.shape.clone();
    let tensor = Tensor::new_integer(IntegerStorage::U8(logical.data.into_vec()), shape)
        .map_err(|message| topk_internal(kind, message))?;
    let evaluation = evaluate_real(kind, tensor, args)?;
    let values = match evaluation.values {
        Value::Int(IntValue::U8(value)) => Value::Bool(value != 0),
        Value::Tensor(tensor) => {
            let shape = tensor.shape().to_vec();
            let IntegerStorage::U8(values) = tensor
                .into_numeric_storage()
                .map_err(|error| topk_internal(kind, error))?
                .into_integer_storage()
                .map_err(|_| topk_internal(kind, "logical selection lost integer storage"))?
            else {
                return Err(topk_internal(
                    kind,
                    "logical selection changed its storage class",
                ));
            };
            Value::LogicalArray(
                LogicalArray::new(values, shape).map_err(|message| topk_internal(kind, message))?,
            )
        }
        other => {
            return Err(topk_internal(
                kind,
                format!(
                    "logical selection produced unexpected value {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ))
        }
    };
    Ok(TopKEvaluation {
        values,
        indices: evaluation.indices,
    })
}

pub(super) fn evaluate_real(
    kind: TopKKind,
    tensor: Tensor,
    args: &TopKArgs,
) -> BuiltinResult<TopKEvaluation> {
    let shape = normalize_shape(tensor.shape().to_vec());
    let dim = selected_dim(&shape, args.dim);
    let axis = dim.saturating_sub(1);
    let axis_len = shape.get(axis).copied().unwrap_or(1);
    let take = args.k.min(axis_len);
    if axis >= shape.len() && take != 0 {
        let indices = Tensor::new(vec![1.0; tensor.len()], shape)
            .map_err(|message| topk_internal(kind, message))?;
        return Ok(TopKEvaluation {
            values: tensor::tensor_into_value(tensor),
            indices: tensor::tensor_into_value(indices),
        });
    }
    let output_shape = output_shape_for_topk(kind, &shape, axis, take)?;
    let storage = tensor
        .into_numeric_storage()
        .map_err(|message| topk_internal(kind, message))?;
    if storage.is_empty() || take == 0 {
        let values = Tensor::from_numeric_storage(storage.zeros_like(0), output_shape.clone())
            .map_err(|message| topk_internal(kind, message))?;
        let indices = Tensor::new(Vec::new(), output_shape)
            .map_err(|message| topk_internal(kind, message))?;
        return Ok(TopKEvaluation {
            values: tensor::tensor_into_value(values),
            indices: tensor::tensor_into_value(indices),
        });
    }

    let (selected, indices) = select_slices(
        kind,
        &shape,
        axis,
        take,
        |index, input_index| {
            Ok(RealEntry {
                value: storage
                    .value_at(input_index)
                    .ok_or_else(|| topk_internal(kind, "invalid selection index"))?,
                index,
                source_index: input_index,
            })
        },
        |a, b| compare_real_entries(kind, args.comparison, a, b),
        |entry| (entry.source_index, entry.index),
    )?;

    let values = storage
        .gather(&selected)
        .and_then(|values| Tensor::from_numeric_storage(values, output_shape.clone()))
        .map_err(|message| topk_internal(kind, message))?;
    let indices =
        Tensor::new(indices, output_shape).map_err(|message| topk_internal(kind, message))?;
    Ok(TopKEvaluation {
        values: tensor::tensor_into_value(values),
        indices: tensor::tensor_into_value(indices),
    })
}

pub(super) fn evaluate_complex(
    kind: TopKKind,
    tensor: ComplexTensor,
    args: &TopKArgs,
) -> BuiltinResult<TopKEvaluation> {
    let shape = normalize_shape(tensor.shape().to_vec());
    let storage = tensor.into_complex_storage();
    let dim = selected_dim(&shape, args.dim);
    let axis = dim.saturating_sub(1);
    let axis_len = shape.get(axis).copied().unwrap_or(1);
    let take = args.k.min(axis_len);
    if axis >= shape.len() && take != 0 {
        let indices = Tensor::new(vec![1.0; storage.len()], shape.clone())
            .map_err(|message| topk_internal(kind, message))?;
        let values = ComplexTensor::from_complex_storage(storage, shape)
            .map_err(|message| topk_internal(kind, message))?;
        return Ok(TopKEvaluation {
            values: complex_tensor_into_value(values),
            indices: tensor::tensor_into_value(indices),
        });
    }
    let output_shape = output_shape_for_topk(kind, &shape, axis, take)?;
    if storage.is_empty() || take == 0 {
        let values = storage
            .gather(&[])
            .and_then(|storage| ComplexTensor::from_complex_storage(storage, output_shape.clone()))
            .map_err(|message| topk_internal(kind, message))?;
        let indices = Tensor::new(Vec::new(), output_shape)
            .map_err(|message| topk_internal(kind, message))?;
        return Ok(TopKEvaluation {
            values: complex_tensor_into_value(values),
            indices: tensor::tensor_into_value(indices),
        });
    }

    let comparison_values = storage.materialize_f64();
    let (selected, indices) = select_slices(
        kind,
        &shape,
        axis,
        take,
        |index, input_index| {
            Ok(ComplexEntry {
                value: comparison_values[input_index],
                index,
                source_index: input_index,
            })
        },
        |a, b| compare_complex_entries(kind, args.comparison, a, b),
        |entry| (entry.source_index, entry.index),
    )?;

    let values = storage
        .gather(&selected)
        .and_then(|storage| ComplexTensor::from_complex_storage(storage, output_shape.clone()))
        .map_err(|message| topk_internal(kind, message))?;
    let indices =
        Tensor::new(indices, output_shape).map_err(|message| topk_internal(kind, message))?;
    Ok(TopKEvaluation {
        values: complex_tensor_into_value(values),
        indices: tensor::tensor_into_value(indices),
    })
}

/// Walk each column-major slice once. The comparators use the original
/// position to break ties, so partial selection preserves first occurrences.
fn select_slices<T>(
    kind: TopKKind,
    shape: &[usize],
    axis: usize,
    take: usize,
    entry: impl Fn(usize, usize) -> BuiltinResult<T>,
    compare: impl Fn(&T, &T) -> Ordering,
    position: impl Fn(&T) -> (usize, usize),
) -> BuiltinResult<(Vec<usize>, Vec<f64>)> {
    let len = checked_element_count(kind, shape)?;
    let stride = checked_element_count(kind, &shape[..axis])?;
    let width = shape[axis];
    // Callers handle empty inputs, zero counts and trailing axes separately.
    let input_block = stride * width;
    let output_block = stride * take;
    let output_len = len / width * take;
    let mut selected = vec![0; output_len];
    let mut indices = vec![0.; output_len];
    let mut entries = Vec::with_capacity(width);
    for page in 0..len / input_block {
        for offset in 0..stride {
            entries.clear();
            let base = page * input_block + offset;
            for index in 0..width {
                entries.push(entry(index, base + index * stride)?);
            }
            if take < width {
                entries.select_nth_unstable_by(take, &compare);
            }
            entries[..take].sort_unstable_by(&compare);
            for (rank, item) in entries[..take].iter().enumerate() {
                let out = page * output_block + offset + rank * stride;
                let (source, index) = position(item);
                selected[out] = source;
                indices[out] = (index + 1) as f64;
            }
        }
    }
    Ok((selected, indices))
}
