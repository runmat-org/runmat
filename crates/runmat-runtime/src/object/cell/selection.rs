use runmat_value::{CellArray, ExactArrayStorage, Value};

use crate::indexing::selectors::{selector_from_host_value_dim, SliceSelector};

use super::{mex, parse_cell_index_value_for_len};
use crate::RuntimeError;

#[cfg(test)]
mod tests;

pub(super) fn row_major_pos_from_linear(
    cell: &CellArray,
    index: usize,
) -> Result<usize, RuntimeError> {
    if index == 0 || index > cell.data().len() {
        return Err(mex("CellIndexOutOfBounds", "Cell index out of bounds"));
    }
    if cell.rows <= 1 || cell.cols <= 1 {
        return Ok(index - 1);
    }
    let zero_based = index - 1;
    let page_len = cell.rows.checked_mul(cell.cols).ok_or_else(|| {
        mex(
            "CellIndexOutOfBounds",
            "Cell array shape exceeds supported size",
        )
    })?;
    let page = zero_based / page_len;
    let within_page = zero_based % page_len;
    let row = within_page % cell.rows;
    let column = within_page / cell.rows;
    Ok(page * page_len + row * cell.cols + column)
}

pub(super) fn cell_selector_extent(
    cell: &CellArray,
    selector_count: usize,
    position: usize,
) -> Result<usize, RuntimeError> {
    if selector_count == 0 || position >= selector_count {
        return Err(mex(
            "CellIndexOutOfBounds",
            "Cell selector position is out of bounds",
        ));
    }
    if selector_count == 1 {
        return Ok(cell.data().len());
    }
    if position + 1 == selector_count {
        return cell.shape[position.min(cell.shape.len())..]
            .iter()
            .try_fold(1usize, |length, extent| length.checked_mul(*extent))
            .ok_or_else(shape_size_error);
    }
    Ok(cell.shape.get(position).copied().unwrap_or(1))
}

pub(super) fn linear_index_from_subscripts(
    cell: &CellArray,
    indices: &[usize],
) -> Result<usize, RuntimeError> {
    linear_index_from_subscripts_by(cell, indices.len(), |axis, _| Ok(indices[axis]))
}

fn linear_index_from_subscripts_by(
    cell: &CellArray,
    count: usize,
    mut index_at: impl FnMut(usize, usize) -> Result<usize, RuntimeError>,
) -> Result<usize, RuntimeError> {
    for axis in 0..count {
        cell_selector_extent(cell, count, axis)?;
    }
    let mut zero_based = 0usize;
    let mut stride = 1usize;
    for axis in 0..count {
        let extent = cell_selector_extent(cell, count, axis)?;
        let index = index_at(axis, extent)?;
        if index == 0 || index > extent {
            return Err(mex(
                "CellSubscriptOutOfBounds",
                "Cell subscript out of bounds",
            ));
        }
        zero_based = zero_based
            .checked_add(
                (index - 1)
                    .checked_mul(stride)
                    .ok_or_else(index_size_error)?,
            )
            .ok_or_else(index_size_error)?;
        stride = stride.checked_mul(extent).ok_or_else(shape_size_error)?;
    }
    zero_based.checked_add(1).ok_or_else(index_size_error)
}

pub(super) fn expand_cell_subscripts(
    cell: &CellArray,
    indices: &[Value],
) -> Result<Vec<Value>, RuntimeError> {
    CellSelection::new(cell, indices)?.collect()
}

fn is_colon(value: &Value) -> bool {
    matches!(value, Value::String(text) if text == ":")
        || matches!(value, Value::CharArray(chars) if chars.rows == 1 && chars.data().len() == 1 && chars.data()[0].raw() == u16::from(b':'))
}

/// Preserve column-major expansion without materializing the Cartesian product.
enum Selectors<'a> {
    Linear(&'a Value),
    Logical(ExactArrayStorage<usize>),
    Axes(ExactArrayStorage<SliceSelector>),
}

pub(super) struct CellSelection<'a> {
    cell: &'a CellArray,
    selectors: Selectors<'a>,
    len: usize,
}

pub(super) fn logical_positions(
    context: Option<&crate::context::RuntimeContext>,
    value: &Value,
    extent: usize,
) -> Result<ExactArrayStorage<usize>, RuntimeError> {
    use crate::indexing::selectors::{logical_indices_linear_in_context, truth_indices};
    match value {
        Value::LogicalArray(mask) => logical_indices_linear_in_context(context, mask, extent),
        Value::Bool(selected) => truth_indices(context, *selected),
        _ => Err(mex("CellIndexType", "Expected a logical cell index")),
    }
}

impl<'a> CellSelection<'a> {
    pub(super) fn new(cell: &'a CellArray, indices: &'a [Value]) -> Result<Self, RuntimeError> {
        Self::in_context(None, cell, indices)
    }

    pub(super) fn in_context(
        context: Option<&crate::context::RuntimeContext>,
        cell: &'a CellArray,
        indices: &'a [Value],
    ) -> Result<Self, RuntimeError> {
        if let [value @ (Value::LogicalArray(_) | Value::Bool(_))] = indices {
            let positions = logical_positions(context, value, cell.data().len())?;
            return Ok(Self {
                cell,
                len: positions.len(),
                selectors: Selectors::Logical(positions),
            });
        }
        let (selectors, len) = match indices {
            [] => return Err(mex("CellIndexType", "Unsupported cell index type")),
            [value] => {
                let len = match value {
                    _ if is_colon(value) => cell.data().len(),
                    Value::Num(_) | Value::Int(_) => 1,
                    Value::Tensor(tensor) => tensor.len(),
                    _ => return Err(mex("CellIndexType", "Unsupported cell index type")),
                };
                (Selectors::Linear(value), len)
            }
            _ => {
                // An empty axis makes the product empty, even if an earlier
                // partial product overflowed. Validate every axis first.
                let mut len = Some(1usize);
                let axes = crate::context::host_allocation::initialize_host_array(
                    context,
                    indices.len(),
                    |axis| {
                        let extent = cell_selector_extent(cell, indices.len(), axis)?;
                        let value = &indices[axis];
                        let selector = match value {
                            _ if is_colon(value) => SliceSelector::Colon,
                            Value::Bool(_) | Value::LogicalArray(_) => {
                                SliceSelector::Indices(logical_positions(context, value, extent)?)
                            }
                            Value::Tensor(t) if t.len() != 1 => {
                                selector_from_host_value_dim(context, value, extent, true)?
                            }
                            _ => SliceSelector::Scalar(parse_cell_index_value_for_len(
                                value, extent,
                            )?),
                        };
                        let count = selector.selection_len(extent);
                        len = if count == 0 {
                            Some(0)
                        } else {
                            len.and_then(|n| n.checked_mul(count))
                        };
                        Ok(selector)
                    },
                )?;
                (Selectors::Axes(axes), len.ok_or_else(selection_size_error)?)
            }
        };
        Ok(Self {
            cell,
            selectors,
            len,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn value_at(&self, ordinal: usize) -> Result<Value, RuntimeError> {
        self.value_ref_at(ordinal).cloned()
    }

    pub(super) fn value_ref_at(&self, ordinal: usize) -> Result<&'a Value, RuntimeError> {
        let linear = self.linear_at(ordinal)?;
        Ok(&self.cell.data()[row_major_pos_from_linear(self.cell, linear)?])
    }

    pub(super) fn linear_at(&self, ordinal: usize) -> Result<usize, RuntimeError> {
        if ordinal >= self.len {
            return Err(index_size_error());
        }
        let linear = match &self.selectors {
            Selectors::Logical(positions) => positions[ordinal],
            Selectors::Linear(value) if is_colon(value) => ordinal + 1,
            Selectors::Linear(Value::Tensor(tensor)) if tensor.len() != 1 => {
                super::parse_positive_cell_index(super::index_scalar_from_numeric(
                    tensor
                        .numeric_value_at(ordinal)
                        .expect("validated numeric tensor storage"),
                )?)?
            }
            Selectors::Linear(value) => {
                parse_cell_index_value_for_len(value, self.cell.data().len())?
            }
            Selectors::Axes(axes) => {
                let mut remainder = ordinal;
                linear_index_from_subscripts_by(self.cell, axes.len(), |axis, extent| {
                    let count = axes[axis].selection_len(extent);
                    let position = remainder % count;
                    remainder /= count;
                    axes[axis]
                        .selection_value(position)
                        .ok_or_else(index_size_error)
                })?
            }
        };
        Ok(linear)
    }

    pub(super) fn collect(&self) -> Result<Vec<Value>, RuntimeError> {
        (0..self.len).map(|index| self.value_at(index)).collect()
    }
}

fn shape_size_error() -> RuntimeError {
    mex(
        "CellIndexOutOfBounds",
        "Cell array shape exceeds supported size",
    )
}

fn index_size_error() -> RuntimeError {
    mex(
        "CellIndexOutOfBounds",
        "Cell array index exceeds supported size",
    )
}

fn selection_size_error() -> RuntimeError {
    mex(
        "CellIndexOutOfBounds",
        "Cell selection exceeds supported size",
    )
}
