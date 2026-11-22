//! Authored linear constraints retain the original dense or sparse matrix.
//! The shared pair admits constructor updates and selected solver lowering.

#[cfg(test)]
use super::{
    authored_fields, fixed_asset_count, publish_authored_fields, read_authored_pair,
    FunctionArgumentView, RootedValue, RootedValueLease, RuntimeContext,
};
use super::{invalid, is_empty, optional_real, Fields, Property, Real, Work};
use crate::BuiltinResult;
use runmat_value::{SparseCscValidation, SparseTensor, Value};

#[cfg(test)]
#[path = "linear/append.rs"]
mod append;

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum Kind {
    Equality,
    Inequality,
}

#[cfg(test)]
impl Kind {
    fn properties(self) -> (Property, Property) {
        match self {
            Self::Equality => Property::LINEAR[0],
            Self::Inequality => Property::LINEAR[1],
        }
    }

    fn writer(self, operation: Update) -> &'static str {
        match (self, operation) {
            (Self::Equality, Update::Replace) => "setEquality",
            (Self::Inequality, Update::Replace) => "setInequality",
            (Self::Equality, Update::Append) => "addEquality",
            (Self::Inequality, Update::Append) => "addInequality",
        }
    }

    fn getter(self) -> &'static str {
        match self {
            Self::Equality => "getEquality",
            Self::Inequality => "getInequality",
        }
    }
}

/// Replace the selected pair without reprojecting the other authored fields.
/// The existing Rows owner validates and normalizes input for both solvers.
#[cfg(test)]
pub(super) async fn set(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    kind: Kind,
) -> BuiltinResult<RootedValue> {
    update(runtime, args, kind, Update::Replace).await
}

/// Append to the selected pair in original row order, or set the initial pair.
#[cfg(test)]
pub(super) async fn add(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    kind: Kind,
) -> BuiltinResult<RootedValue> {
    update(runtime, args, kind, Update::Append).await
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum Update {
    Replace,
    Append,
}

#[cfg(test)]
async fn update(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    kind: Kind,
    operation: Update,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, kind.writer(operation))?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let (Some(source @ Value::Object(receiver)), Some(matrix), Some(rhs), None) =
        (args.get(0), args.get(1), args.get(2), args.get(3))
    else {
        return Err(invalid(
            "a linear constraint update requires a Portfolio, matrix, and right-hand side",
        ));
    };
    let mut fields = authored_fields(receiver)?;
    let (matrix_key, rhs_key) = kind.properties();
    let established = fixed_asset_count(&fields, None)?;
    let rows = Rows::admit(Some(matrix), Some(rhs), rhs_key, &mut work).await?;
    if matches!(operation, Update::Append) {
        let Some(rows) = rows.as_ref() else {
            // Appending zero rows changes neither constraint property.
            return RootedValue::in_captured_context(source.clone(), runtime, &work.captured);
        };
        if let Some(prior) = Rows::admit(
            fields[matrix_key as usize],
            fields[rhs_key as usize],
            rhs_key,
            &mut work,
        )
        .await?
        {
            if established != Some(rows.columns()) || established != Some(prior.columns()) {
                return Err(invalid(
                    "linear constraint column count differs from NumAssets",
                ));
            }
            let (matrix, rhs) = append::stack(&prior, rows, &mut work).await?;
            fields[matrix_key as usize] = Some(&matrix);
            fields[rhs_key as usize] = Some(&rhs);
            return publish_authored_fields(&work, receiver, fields);
        }
    }
    let count;
    let projected;
    if let Some(rows) = rows {
        let width = rows.columns();
        if established.is_some_and(|size| size != width) {
            return Err(invalid(
                "linear constraint column count differs from NumAssets",
            ));
        }
        count = Value::Num(width as f64);
        if established.is_none() {
            fields[Property::NumAssets as usize] = Some(&count);
        }
        projected = rows.project_rhs(rhs_key, &mut work).await?;
        fields[rhs_key as usize] = Some(&projected);
    } else {
        // Rows admitted exactly two empty inputs. Do not unset NumAssets
        // when the caller clears a constraint that established the width.
        fields[rhs_key as usize] = Some(rhs);
    }
    fields[matrix_key as usize] = Some(matrix);
    publish_authored_fields(&work, receiver, fields)
}

/// Return the actual retained matrix and optional RHS under the original
/// selection. Neither converting sparse storage nor walking rows is needed.
#[cfg(test)]
pub(super) fn get(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    kind: Kind,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    let (matrix, rhs) = kind.properties();
    read_authored_pair(runtime, args, kind.getter(), [matrix, rhs], products)
}

pub(super) struct Constraints<'a> {
    equality: Option<Rows<'a>>,
    inequality: Option<Rows<'a>>,
}

impl<'a> Constraints<'a> {
    pub(super) async fn admit(fields: &Fields<'a>, work: &mut Work<'_>) -> BuiltinResult<Self> {
        let [(ae, be), (ai, bi)] = Property::LINEAR;
        Ok(Self {
            equality: Rows::admit(fields[ae as usize], fields[be as usize], be, work).await?,
            inequality: Rows::admit(fields[ai as usize], fields[bi as usize], bi, work).await?,
        })
    }

    pub(super) fn pairs(&self) -> [Option<&Rows<'a>>; 2] {
        [self.equality.as_ref(), self.inequality.as_ref()]
    }
}

pub(super) struct Rows<'a> {
    matrix: &'a Value,
    coefficients: Coefficients<'a>,
    rhs: Real<'a>,
}

#[derive(Clone, Copy)]
pub(super) enum Coefficients<'a> {
    Dense {
        shape: [usize; 2],
        data: &'a [f64],
    },
    Sparse {
        matrix: &'a SparseTensor,
        data: &'a [f64],
    },
}

impl<'a> Rows<'a> {
    async fn admit(
        matrix: Option<&'a Value>,
        rhs: Option<&'a Value>,
        rhs_key: Property,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        let matrix = matrix.filter(|matrix| !is_empty(matrix));
        let rhs = optional_real(rhs, rhs_key)?;
        let (matrix, rhs) = match (matrix, rhs) {
            (None, None) => return Ok(None),
            (Some(matrix), Some(rhs)) => (matrix, rhs),
            _ => {
                return Err(invalid(
                    "a linear constraint requires both its matrix and right-hand side",
                ))
            }
        };
        let coefficients = Coefficients::admit(matrix, work).await?;
        let [rows, _] = coefficients.shape();
        let width = rhs
            .asset_extent(rhs_key)
            .map_err(|_| invalid("linear constraint right-hand side must be a vector"))?;
        if width != rows && width != 1 {
            return Err(invalid(
                "linear constraint right-hand side must have one value per row",
            ));
        }
        rhs.validate(rhs_key, work).await?;
        Ok(Some(Self {
            matrix,
            coefficients,
            rhs,
        }))
    }

    pub(super) fn matrix(&self) -> &'a Value {
        self.matrix
    }

    pub(super) fn rows(&self) -> usize {
        self.coefficients.shape()[0]
    }

    pub(super) fn columns(&self) -> usize {
        self.coefficients.shape()[1]
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) fn column(&self, column: usize) -> Column<'_> {
        self.coefficients.column(column)
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) fn rhs(&self, row: usize) -> f64 {
        self.rhs.vector_value(row)
    }

    pub(super) async fn project_rhs(
        &self,
        property: Property,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Value> {
        self.rhs.project(property, self.rows(), work).await
    }
}

impl<'a> Coefficients<'a> {
    pub(super) async fn admit(matrix: &'a Value, work: &mut Work<'_>) -> BuiltinResult<Self> {
        let coefficients = match matrix {
            Value::Num(scalar) => Coefficients::Dense {
                shape: [1, 1],
                data: std::slice::from_ref(scalar),
            },
            Value::Tensor(tensor) => {
                let [rows, columns] = tensor.shape() else {
                    return Err(invalid("linear constraint matrix must be two-dimensional"));
                };
                tensor
                    .validate_shape()
                    .map_err(|_| invalid("invalid linear constraint shape"))?;
                Coefficients::Dense {
                    shape: [*rows, *columns],
                    data: tensor.as_f64_slice().ok_or_else(|| {
                        invalid("linear constraint matrix requires real double storage")
                    })?,
                }
            }
            Value::SparseTensor(sparse) => {
                let data = sparse
                    .as_f64_slice()
                    .ok_or_else(|| invalid("linear sparse matrix requires real double storage"))?;
                validate_sparse_matrix(sparse, data.len(), work).await?;
                Coefficients::Sparse {
                    matrix: sparse,
                    data,
                }
            }
            _ => return Err(invalid("linear constraint matrix must be real double")),
        };
        let [rows, columns] = coefficients.shape();
        if rows == 0 || columns == 0 {
            return Err(invalid(
                "clear a linear constraint by setting both properties to []",
            ));
        }
        let data = match coefficients {
            Coefficients::Dense { data, .. } | Coefficients::Sparse { data, .. } => data,
        };
        for chunk in data.chunks(Work::CHUNK) {
            if chunk.iter().any(|entry| !entry.is_finite()) {
                return Err(invalid("linear constraint coefficients must be finite"));
            }
            work.completed(chunk.len()).await?;
        }
        Ok(coefficients)
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) fn column(self, column: usize) -> Column<'a> {
        match self {
            Coefficients::Dense {
                shape: [rows, _],
                data,
            } => Column::Dense(&data[column * rows..(column + 1) * rows]),
            Coefficients::Sparse { matrix, data } => {
                let range = matrix.col_ptrs[column]..matrix.col_ptrs[column + 1];
                Column::Sparse(&matrix.row_indices[range.clone()], &data[range])
            }
        }
    }

    pub(super) fn shape(self) -> [usize; 2] {
        match self {
            Self::Dense { shape, .. } => shape,
            Self::Sparse { matrix, .. } => [matrix.rows, matrix.cols],
        }
    }
}

pub(super) async fn validate_sparse_matrix(
    sparse: &SparseTensor,
    stored_values: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    let mut validator = SparseCscValidation::new(
        sparse.rows,
        sparse.cols,
        sparse.col_ptrs.clone(),
        sparse.row_indices.clone(),
        stored_values,
    )
    .map_err(|_| invalid("invalid sparse constraint matrix"))?;
    let quantum = std::num::NonZeroUsize::new(Work::CHUNK).expect("positive work chunk");
    loop {
        let done = validator
            .advance(quantum)
            .map_err(|_| invalid("invalid sparse constraint matrix"))?;
        work.completed(Work::CHUNK).await?;
        if done {
            return Ok(());
        }
    }
}

#[cfg(any(test, feature = "portfolio-qualification"))]
pub(super) enum Column<'a> {
    Dense(&'a [f64]),
    Sparse(&'a [usize], &'a [f64]),
}

#[cfg(test)]
pub(super) async fn stack_coefficients(
    top: Coefficients<'_>,
    bottom: Coefficients<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    append::stack_coefficients(top, bottom, work).await
}

#[cfg(any(test, feature = "portfolio-qualification"))]
impl Column<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Dense(values) | Self::Sparse(_, values) => values.len(),
        }
    }

    pub(super) fn at(&self, index: usize) -> (usize, f64) {
        match self {
            Self::Dense(values) => (index, values[index]),
            Self::Sparse(rows, values) => (rows[index], values[index]),
        }
    }
}
