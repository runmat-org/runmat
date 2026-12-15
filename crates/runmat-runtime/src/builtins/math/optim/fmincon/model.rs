//! Original constraint identities survive sparse SQP linearization. A solver
//! certificate for this model is only a statement about the local subproblem.
use super::{evaluation::Point, workspace};
use crate::builtins::math::optim::common::ScalarCooperation;
use crate::{build_runtime_error, BuiltinResult};
use clarabel::{algebra::CscMatrix, solver::SupportedConeT};
use runmat_builtins::BuiltinCatalogIdentity;
mod borrowed;
mod values;
pub(super) use borrowed::GeometryView;
pub(super) use values::ConstraintValues;

pub(super) struct LinearConstraints {
    pub matrix: CscMatrix<f64>,
    pub rhs: Vec<f64>,
}
pub(super) struct Geometry {
    pub variables: usize,
    pub inequality: LinearConstraints,
    pub equality: LinearConstraints,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}
/// A row with a single coefficient bounds one variable. Intersect
/// these intervals in original constraint units, allowing the solver's
/// feasibility tolerance. Coupled rows cannot certify a conflict here.
pub(super) async fn contradictory_intervals(
    geometry: &Geometry,
    tolerance: f64,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<bool> {
    if geometry.inequality.rhs.is_empty() && geometry.equality.rhs.is_empty() {
        return Ok(false);
    }
    let mut intervals = workspace::capacity(geometry.variables, super::IDENTITY)?;
    for (&lo, &hi) in geometry.lower.iter().zip(&geometry.upper) {
        intervals.push((lo - tolerance, hi + tolerance));
        cooperation.completed(1).await?;
    }
    for (constraints, equality) in [(&geometry.inequality, false), (&geometry.equality, true)] {
        let matrix = &constraints.matrix;
        if constraints.rhs.is_empty() {
            continue;
        }
        let mut counts = workspace::capacity(matrix.m, super::IDENTITY)?;
        counts.resize(matrix.m, 0usize);
        for (&row, &a) in matrix.rowval.iter().zip(&matrix.nzval) {
            if a != 0. {
                counts[row] += 1;
            }
            cooperation.completed(1).await?;
        }
        for (row, &b) in constraints.rhs.iter().enumerate() {
            if counts[row] == 0 && (b < -tolerance || (equality && b > tolerance)) {
                return Ok(true);
            }
            cooperation.completed(1).await?;
        }
        for (column, (lo, hi)) in intervals.iter_mut().enumerate() {
            for index in matrix.colptr[column]..matrix.colptr[column + 1] {
                cooperation.completed(1).await?;
                let row = matrix.rowval[index];
                let a = matrix.nzval[index];
                if a == 0. || counts[row] != 1 {
                    continue;
                }
                let b = constraints.rhs[row];
                if a > 0. {
                    *hi = hi.min(((b + tolerance) / a).next_up());
                    if equality {
                        *lo = lo.max(((b - tolerance) / a).next_down());
                    }
                } else {
                    *lo = lo.max(((b + tolerance) / a).next_down());
                    if equality {
                        *hi = hi.min(((b - tolerance) / a).next_up());
                    }
                }
                if *lo > *hi {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    EqualityLinear(usize),
    EqualityNonlinear(usize),
    InequalityLinear(usize),
    InequalityNonlinear(usize),
    Lower(usize),
    Upper(usize),
}
pub(super) struct Linearization {
    pub semi_infinite: Option<super::semi_infinite::GenerationStamp>,
    pub a: CscMatrix<f64>,
    /// b=-c(x), so original/local violation is obtained from -b at p=0.
    pub b: Vec<f64>,
    pub roles: Vec<Role>,
    pub equalities: usize,
    pub cones: Vec<SupportedConeT<f64>>,
}

fn invalid(owner: BuiltinCatalogIdentity, detail: &str) -> crate::RuntimeError {
    build_runtime_error(format!("{}: {detail}", owner.name))
        .with_builtin(owner.name)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
async fn activity(
    matrix: &borrowed::MatrixView<'_>,
    x: &[f64],
    owner: BuiltinCatalogIdentity,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Option<Vec<f64>>> {
    let mut result = workspace::capacity(matrix.m, owner)?;
    for _ in 0..matrix.m {
        result.push(0.0);
        cooperation.completed(1).await?;
    }
    for column in 0..matrix.n {
        for (row, value) in matrix.column(column) {
            result[row] += value * x[column];
            if !result[row].is_finite() {
                return Ok(None);
            }
            cooperation.completed(1).await?;
        }
        cooperation.completed(1).await?;
    }
    Ok(Some(result))
}

impl Geometry {
    pub fn view(&self) -> GeometryView<'_> {
        GeometryView::owned(self)
    }
    pub async fn violation(
        &self,
        x: &[f64],
        point: &Point,
        owner: BuiltinCatalogIdentity,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Option<(f64, f64)>> {
        self.view().violation(x, point, owner, cooperation).await
    }
    pub async fn linearize(
        &self,
        x: &[f64],
        point: &Point,
        owner: BuiltinCatalogIdentity,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Linearization> {
        self.view().linearize(x, point, owner, cooperation).await
    }
    pub async fn linearize_with_values(
        &self,
        x: &[f64],
        point: &Point,
        values: ConstraintValues,
        owner: BuiltinCatalogIdentity,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Linearization> {
        self.view()
            .linearize_with_values(x, point, values, owner, cooperation)
            .await
    }
}

impl Linearization {
    pub async fn violation(
        &self,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<(f64, f64)> {
        let mut max = 0.0f64;
        let mut sum = 0.0;
        for (row, &rhs) in self.b.iter().enumerate() {
            let value = if row < self.equalities {
                rhs.abs()
            } else {
                (-rhs).max(0.0)
            };
            max = max.max(value);
            sum += value;
            cooperation.completed(1).await?;
        }
        Ok((max, sum))
    }
}
