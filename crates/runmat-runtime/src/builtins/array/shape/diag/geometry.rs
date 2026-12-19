//! Diagonal metadata shares the concrete parser, dimensions and public modes.
use super::*;
pub(in crate::builtins) struct DiagonalGeometry {
    input_rows: usize,
    input_columns: usize,
    output_rows: usize,
    output_columns: usize,
    start_row: usize,
    start_column: usize,
    vector: bool,
    passthrough: bool,
}
impl DiagonalGeometry {
    pub(in crate::builtins) fn copies_uniform(&self) -> bool {
        !self.vector || self.passthrough
    }
    pub(in crate::builtins) fn output_shape(&self) -> [usize; 2] {
        [self.output_rows, self.output_columns]
    }
    pub(in crate::builtins) fn source(&self, output: usize) -> Option<usize> {
        if self.passthrough {
            return (output < self.output_rows).then_some(output);
        }
        if self.vector {
            if self.output_rows == 0 {
                return None;
            }
            let row = output % self.output_rows;
            let column = output / self.output_rows;
            if column >= self.output_columns || row < self.start_row || column < self.start_column {
                return None;
            }
            let row = row - self.start_row;
            let column = column - self.start_column;
            let count = self.input_rows.checked_mul(self.input_columns)?;
            (row == column && row < count).then_some(row)
        } else {
            if output >= self.output_rows {
                return None;
            }
            Some(self.start_row + output + (self.start_column + output) * self.input_rows)
        }
    }
    pub(in crate::builtins) fn project(&self, input: usize) -> Option<usize> {
        if self.passthrough {
            return Some(input);
        }
        if self.vector {
            let row = self.start_row.checked_add(input)?;
            let column = self.start_column.checked_add(input)?;
            if row < self.output_rows && column < self.output_columns {
                Some(row + column * self.output_rows)
            } else {
                None
            }
        } else {
            if self.input_rows == 0 {
                return None;
            }
            let row = input % self.input_rows;
            let column = input / self.input_rows;
            if column >= self.input_columns || row < self.start_row || column < self.start_column {
                return None;
            }
            let row = row - self.start_row;
            let column = column - self.start_column;
            (row == column && row < self.output_rows).then_some(row)
        }
    }
}
pub(in crate::builtins) async fn diagonal_geometry(
    shape: &[usize],
    arguments: crate::call::FunctionArgumentView<'_>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<DiagonalGeometry>> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "diag affine geometry",
        "complete metadata planning workspace is not certified",
    )?;
    crate::context::RuntimeScopeFactory::new(runtime.cloned(), move || async move {
        ensure_diag_geometry_compatibility(Some(shape), arguments)?;
        let args = ParsedDiagArgs::parse(arguments).await?;
        if !matches!(
            args.template,
            OutputTemplate::Native | OutputTemplate::Double
        ) {
            return Ok(None);
        }
        plan(shape, &args).map(Some)
    })
    .construct()
    .await
}

fn plan(shape: &[usize], args: &ParsedDiagArgs) -> BuiltinResult<DiagonalGeometry> {
    let (rows, columns) = matrix_dims(shape)?;
    let vector = rows == 1 || columns == 1;
    validate_vector_mode(vector, args)?;
    let shift = args.offset.unsigned_abs();
    let (start_row, start_column) = if args.offset >= 0 {
        (0, shift)
    } else {
        (shift, 0)
    };
    let (output_rows, output_columns) = if args.vector_mode {
        (vector_length(rows, columns), 1)
    } else if vector {
        vector_output_dims(vector_length(rows, columns), args)?
    } else {
        if args.size_override.is_some() {
            return Err(diag_error(
                MESSAGE_ID_INVALID_INPUT,
                "diag: size overrides require vector inputs",
            ));
        }
        (
            if start_row >= rows || start_column >= columns {
                0
            } else {
                (rows - start_row).min(columns - start_column)
            },
            1,
        )
    };
    Ok(DiagonalGeometry {
        input_rows: rows,
        input_columns: columns,
        output_rows,
        output_columns,
        start_row,
        start_column,
        vector,
        passthrough: args.vector_mode,
    })
}

pub(super) fn sparse(
    context: Option<&crate::context::RuntimeContext>,
    source: &runmat_value::SparseTensor,
    args: &ParsedDiagArgs,
) -> BuiltinResult<Value> {
    use crate::indexing::{plan::admission::Owner, read_slice::sparse_output};
    if !matches!(args.template, OutputTemplate::Native) {
        return Err(diag_error(
            MESSAGE_ID_INVALID_INPUT,
            "diag: sparse input requires native output storage",
        ));
    }
    let geometry = plan(&[source.rows, source.cols], args)?;
    let [rows, cols] = geometry.output_shape();
    let overflow = || diag_error(MESSAGE_ID_INVALID_INPUT, "diag: sparse dimensions overflow");
    rows.checked_mul(cols).ok_or_else(overflow)?;
    source.rows.checked_mul(source.cols).ok_or_else(overflow)?;
    let owner = Owner::new(context)?;
    // Both vector placement and extraction preserve CSC order. Count first so
    // even a very long diagonal needs no temporary array of source indices.
    let visit = |mut output: Option<&mut sparse_output::Destination<'_>>| -> BuiltinResult<usize> {
        let mut count = 0;
        let mut pointer = 0;
        let mut work = 0;
        for col in 0..source.cols {
            sparse_output::step(&owner, &mut work)?;
            for at in source.col_ptrs[col]..source.col_ptrs[col + 1] {
                sparse_output::step(&owner, &mut work)?;
                let Some(index) = geometry.project(source.row_indices[at] + col * source.rows)
                else {
                    continue;
                };
                if let Some(dest) = output.as_deref_mut() {
                    while pointer <= index / rows {
                        sparse_output::step(&owner, &mut work)?;
                        dest.pointer(pointer, count)?;
                        pointer += 1;
                    }
                    dest.set(count, index % rows, sparse_output::element(source, at))?;
                }
                count += 1;
            }
        }
        if let Some(dest) = output {
            for col in pointer..=cols {
                sparse_output::step(&owner, &mut work)?;
                dest.pointer(col, count)?;
            }
        }
        owner.check()?;
        Ok(count)
    };
    let nnz = visit(None)?;
    sparse_output::build(context, source, rows, cols, nnz, |dest| {
        visit(Some(dest)).map(|_| ())
    })
    .map(Value::SparseTensor)
}
