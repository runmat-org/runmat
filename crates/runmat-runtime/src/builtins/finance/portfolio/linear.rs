//! Authored linear constraints retain the original dense or sparse matrix.
//! The shared pair admits constructor updates and selected solver lowering.

use super::{invalid, is_empty, optional_real, Fields, Property, Real, Work};
use crate::BuiltinResult;
use runmat_value::{SparseCscValidation, SparseTensor, Value};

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
enum Coefficients<'a> {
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
                let mut validator = SparseCscValidation::new(
                    sparse.rows,
                    sparse.cols,
                    sparse.col_ptrs.clone(),
                    sparse.row_indices.clone(),
                    data.len(),
                )
                .map_err(|_| invalid("invalid sparse linear constraint matrix"))?;
                let quantum =
                    std::num::NonZeroUsize::new(Work::CHUNK).expect("positive work chunk");
                loop {
                    let done = validator
                        .advance(quantum)
                        .map_err(|_| invalid("invalid sparse linear constraint matrix"))?;
                    work.completed(Work::CHUNK).await?;
                    if done {
                        break;
                    }
                }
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
        let width = rhs
            .asset_extent(rhs_key)
            .map_err(|_| invalid("linear constraint right-hand side must be a vector"))?;
        if width != rows && width != 1 {
            return Err(invalid(
                "linear constraint right-hand side must have one value per row",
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

    pub(super) fn column(&self, column: usize) -> Column<'_> {
        match self.coefficients {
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

impl Coefficients<'_> {
    fn shape(self) -> [usize; 2] {
        match self {
            Self::Dense { shape, .. } => shape,
            Self::Sparse { matrix, .. } => [matrix.rows, matrix.cols],
        }
    }
}

pub(super) enum Column<'a> {
    Dense(&'a [f64]),
    Sparse(&'a [usize], &'a [f64]),
}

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
