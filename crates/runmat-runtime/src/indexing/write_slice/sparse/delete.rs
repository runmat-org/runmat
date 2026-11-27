//! Same sparse deletion-axis policy, admitted metadata and canonical rebuild.
use super::*;

#[derive(Clone, Copy)]
pub(in crate::indexing) enum Axis {
    Rows,
    Columns,
}

pub(in crate::indexing::write_slice) fn delete(
    context: Option<&RuntimeContext>,
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let owner = Owner::new(context)?;
    let mut work = 0usize;
    if source.integer_storage().is_some() {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed assignment")?;
    }
    if !is_empty_delete_rhs(rhs) {
        return Err(mex(
            "DeletionRequiresEmptyRhs",
            "Indexed deletion requires empty RHS",
        ));
    }
    if plan.indices.is_empty() {
        owner.check()?;
        return Ok(Value::SparseTensor(source));
    }
    // One geometry owner for every array class: the shared null-assignment
    // shape (vectors keep orientation, other arrays become a row, only one
    // non-colon subscript) decides the result; this module only rebuilds CSC.
    let source_shape = [source.rows, source.cols];
    let total = source
        .rows
        .checked_mul(source.cols)
        .ok_or_else(|| mex("ShapeMismatch", "SparseTensor deletion size overflow"))?;
    let mut removed = Scratch::<usize>::new(context, plan.indices.len())?;
    for (slot, &index) in removed.as_mut_slice().iter_mut().zip(plan.indices.iter()) {
        output::step(&owner, &mut work)?;
        let index = index as usize;
        if index >= total {
            return Err(mex("IndexOutOfBounds", "Index out of bounds"));
        }
        *slot = index;
    }
    owner.check()?;
    removed.as_mut_slice().sort_unstable();
    let distinct = {
        let slice = removed.as_mut_slice();
        let mut kept = 0usize;
        for position in 0..slice.len() {
            if kept == 0 || slice[kept - 1] != slice[position] {
                slice[kept] = slice[position];
                kept += 1;
            }
        }
        kept
    };
    let linear = &removed.as_slice()[..distinct];
    let shape = crate::indexing::write_slice::deleted_shape(plan, &source_shape, total - distinct)?;
    if shape.len() != 2 {
        return Err(mex(
            "UnsupportedDeletion",
            "Sparse deletion results must be two-dimensional",
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    if plan.dims >= 2 && rows == source.rows && cols < source.cols && source.rows > 0 {
        let mut columns = Vec::with_capacity(source.cols - cols);
        for &index in linear {
            let column = index / source.rows;
            if columns.last() != Some(&column) {
                columns.push(column);
            }
        }
        return rebuild(context, source, Axis::Columns, &columns);
    }
    if plan.dims >= 2 && cols == source.cols && rows < source.rows && source.cols > 0 {
        let mut deleted_rows: Vec<usize> =
            linear.iter().map(|&index| index % source.rows).collect();
        deleted_rows.sort_unstable();
        deleted_rows.dedup();
        return rebuild(context, source, Axis::Rows, &deleted_rows);
    }
    relinearize(context, source, linear, rows, cols)
}

/// Linear deletion (and any deletion whose result is reshaped): survivors keep
/// column-major source order, so a stored entry at linear position `p` moves to
/// `p - (deleted positions before p)` in the `rows x cols` result.
pub(in crate::indexing) fn relinearize(
    context: Option<&RuntimeContext>,
    source: SparseTensor,
    removed: &[usize],
    rows: usize,
    cols: usize,
) -> Result<Value, RuntimeError> {
    let owner = Owner::new(context)?;
    let mut work = 0usize;
    let survivor = |column: usize, entry: usize| -> Option<usize> {
        let linear = column * source.rows + source.row_indices[entry];
        match removed.binary_search(&linear) {
            Ok(_) => None,
            Err(before) => Some(linear - before),
        }
    };
    let mut nnz = 0usize;
    for column in 0..source.cols {
        for entry in source.col_ptrs[column]..source.col_ptrs[column + 1] {
            output::step(&owner, &mut work)?;
            if survivor(column, entry).is_some() {
                nnz += 1;
            }
        }
    }
    owner.check()?;
    let result = output::build(context, &source, rows, cols, nnz, |destination| {
        let mut written = 0usize;
        let mut next_column = 0usize;
        destination.pointer(0, 0)?;
        for column in 0..source.cols {
            for entry in source.col_ptrs[column]..source.col_ptrs[column + 1] {
                output::step(&owner, &mut work)?;
                let Some(position) = survivor(column, entry) else {
                    continue;
                };
                let (row, target) = (position % rows, position / rows);
                while next_column < target {
                    next_column += 1;
                    destination.pointer(next_column, written)?;
                }
                destination.set(written, row, output::element(&source, entry))?;
                written += 1;
            }
        }
        while next_column < cols {
            next_column += 1;
            destination.pointer(next_column, written)?;
        }
        owner.check()
    })?;
    owner.check()?;
    Ok(Value::SparseTensor(result))
}

pub(in crate::indexing) fn rebuild(
    context: Option<&RuntimeContext>,
    source: SparseTensor,
    axis: Axis,
    removed: &[usize],
) -> Result<Value, RuntimeError> {
    let owner = Owner::new(context)?;
    let mut work = 0usize;
    let (bound, label) = if matches!(axis, Axis::Rows) {
        (source.rows, "row")
    } else {
        (source.cols, "column")
    };
    if removed.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(map_slice_shape_error(
            "sparse deletion",
            format!("SparseTensor {label} deletion indices must be unique"),
        ));
    }
    if removed.iter().any(|&index| index >= bound) {
        return Err(map_slice_shape_error(
            "sparse deletion",
            format!("SparseTensor {label} deletion index exceeds dimension"),
        ));
    }
    let (rows, cols) = if matches!(axis, Axis::Rows) {
        (source.rows - removed.len(), source.cols)
    } else {
        (source.rows, source.cols - removed.len())
    };
    let source_columns = || {
        (0..source.cols)
            .filter(|column| matches!(axis, Axis::Rows) || removed.binary_search(column).is_err())
    };
    let map_row = |row| {
        if matches!(axis, Axis::Columns) {
            Some(row)
        } else {
            match removed.binary_search(&row) {
                Ok(_) => None,
                Err(before) => Some(row - before),
            }
        }
    };
    let mut nnz = 0usize;
    source.visit_rebuilt_csc(
        source_columns(),
        map_row,
        |event| {
            if matches!(event, SparseCscMergeEvent::Stored { .. }) {
                nnz = nnz
                    .checked_add(1)
                    .ok_or_else(|| mex("ShapeMismatch", "SparseTensor deletion nnz overflow"))?;
            }
            Ok(())
        },
        || output::step(&owner, &mut work),
        |detail| map_slice_shape_error("sparse deletion", detail),
    )?;
    owner.check()?;
    let result = output::build(context, &source, rows, cols, nnz, |destination| {
        let mut written = 0;
        destination.pointer(0, 0)?;
        source.visit_rebuilt_csc(
            source_columns(),
            map_row,
            |event| {
                match event {
                    SparseCscMergeEvent::Stored { row, entry } => {
                        destination.set(written, row, output::element(&source, entry))?;
                        written += 1;
                    }
                    SparseCscMergeEvent::ColumnEnd { column } => {
                        destination.pointer(column + 1, written)?
                    }
                    SparseCscMergeEvent::Update { .. } => {
                        unreachable!("rebuild has no update input")
                    }
                }
                Ok(())
            },
            || output::step(&owner, &mut work),
            |detail| map_slice_shape_error("sparse deletion", detail),
        )?;
        owner.check()
    })?;
    owner.check()?;
    Ok(Value::SparseTensor(result))
}
