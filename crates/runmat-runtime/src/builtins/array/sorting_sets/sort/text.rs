//! `sort` of text arrays (sort.html): a cell array of character vectors and
//! a string array sort elements by UTF-16 code order, case-sensitive, stable
//! for equal texts, along the first non-singleton dimension or the requested
//! one; `I` holds the positions along that dimension. Missing strings are
//! placed by `MissingPlacement` (`auto`: last for ascend, first for descend).

use super::{
    default_dimension, dimension_length, sort_internal, sort_invalid_argument, stride_before,
    MissingPlacementResolved, SortArgs, SortDirection, SortEvaluation,
};
use runmat_value::{CellArray, StringArray, Tensor, Value};
use std::cmp::Ordering;

/// The UTF-16 code units of every element when `cell` is a cell array of
/// character vectors (1-by-N rows or `''`).
fn cellstr_keys(cell: &CellArray) -> Option<Vec<Option<Vec<u16>>>> {
    cell.iter_column_major()
        .map(|value| match value {
            Value::CharArray(chars) if chars.is_text_row() || chars.data().is_empty() => {
                Some(Some(chars.data().iter().map(|unit| unit.raw()).collect()))
            }
            _ => None,
        })
        .collect()
}

/// Stable permutation of every slice along the sort dimension, in column-major
/// positions: `result[position]` is the source position whose element lands
/// there, and `indices[position]` its 1-based place along the dimension.
/// `None` keys are missing.
fn text_permutation<T: Ord>(
    keys: &[Option<T>],
    shape: &[usize],
    args: &SortArgs,
) -> (Vec<usize>, Vec<f64>) {
    let dim = args.dimension.unwrap_or_else(|| default_dimension(shape));
    let length = dimension_length(shape, dim);
    let before = stride_before(shape, dim);
    let total = keys.len();
    let mut sources: Vec<usize> = (0..total).collect();
    let mut indices = vec![0.0; total];
    let missing = args.missing.resolve(args.direction);
    if length > 0 && total > 0 {
        let groups = total / length;
        let mut order: Vec<usize> = Vec::with_capacity(length);
        for group in 0..groups {
            let (inner, outer) = (group % before, group / before);
            let base = inner + outer * before * length;
            order.clear();
            order.extend(0..length);
            order.sort_by(
                |&a, &b| match (&keys[base + a * before], &keys[base + b * before]) {
                    (Some(left), Some(right)) => match args.direction {
                        SortDirection::Ascend => left.cmp(right),
                        SortDirection::Descend => right.cmp(left),
                    },
                    (None, None) => Ordering::Equal,
                    (None, Some(_)) => match missing {
                        MissingPlacementResolved::First => Ordering::Less,
                        MissingPlacementResolved::Last => Ordering::Greater,
                    },
                    (Some(_), None) => match missing {
                        MissingPlacementResolved::First => Ordering::Greater,
                        MissingPlacementResolved::Last => Ordering::Less,
                    },
                },
            );
            for (target, &source) in order.iter().enumerate() {
                let position = base + target * before;
                sources[position] = base + source * before;
                indices[position] = (source + 1) as f64;
            }
        }
    }
    (sources, indices)
}

pub(super) fn sort_cellstr(
    cell: CellArray,
    args: &SortArgs,
) -> crate::BuiltinResult<SortEvaluation> {
    let keys = cellstr_keys(&cell).ok_or_else(|| {
        sort_invalid_argument("sort: a cell array input must contain only character vectors")
    })?;
    let shape = cell.shape().to_vec();
    let (sources, indices) = text_permutation(&keys, &shape, args);
    let values = cell.to_column_major();
    let sorted = sources
        .iter()
        .map(|&source| values[source].clone())
        .collect();
    let sorted = CellArray::from_column_major(sorted, shape.clone())
        .map_err(|e| sort_internal(format!("sort: {e}")))?;
    let indices = Tensor::new(indices, shape).map_err(|e| sort_internal(format!("sort: {e}")))?;
    Ok(SortEvaluation {
        sorted: Value::Cell(sorted),
        indices: Value::Tensor(indices),
    })
}

pub(super) fn sort_chars(
    chars: runmat_value::CharArray,
    args: &SortArgs,
) -> crate::BuiltinResult<SortEvaluation> {
    chars.validate_layout().map_err(sort_invalid_argument)?;
    let keys: Vec<_> = chars.data().iter().map(|u| Some(u.raw())).collect();
    let shape = chars.shape.to_vec();
    let (sources, indices) = text_permutation(&keys, &shape, args);
    let sorted = runmat_value::CharArray::from_column_major(
        sources.into_iter().map(|i| chars.data()[i]).collect(),
        shape.clone(),
    )
    .map_err(sort_internal)?;
    Ok(SortEvaluation {
        sorted: Value::CharArray(sorted),
        indices: Value::Tensor(Tensor::new(indices, shape).map_err(sort_internal)?),
    })
}
pub(super) fn sort_string_array(
    strings: StringArray,
    args: &SortArgs,
) -> crate::BuiltinResult<SortEvaluation> {
    let keys: Vec<Option<Vec<u16>>> = strings
        .data()
        .iter()
        .map(|element| element.as_str().map(|text| text.encode_utf16().collect()))
        .collect();
    let shape = strings.shape().to_vec();
    let (sources, indices) = text_permutation(&keys, &shape, args);
    let elements = sources
        .iter()
        .map(|&source| strings.data()[source].clone())
        .collect();
    let sorted = StringArray::from_elements_unbounded(elements, shape.clone())
        .map_err(|e| sort_internal(format!("sort: {e}")))?;
    let indices = Tensor::new(indices, shape).map_err(|e| sort_internal(format!("sort: {e}")))?;
    Ok(SortEvaluation {
        sorted: Value::StringArray(sorted),
        indices: Value::Tensor(indices),
    })
}
