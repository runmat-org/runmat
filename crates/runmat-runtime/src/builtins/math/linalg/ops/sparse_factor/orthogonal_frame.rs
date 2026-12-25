//! Original-owner Gaussian Householder frame, without a retained dense Q.
use super::{SparseCompleteQrError as Error, SparseQrDecomposition};
use crate::{
    context::{host_allocation::HostAllocationError, RuntimeContext},
    execution::CpuCooperationBudget,
    BuiltinResult, RuntimeError,
};
use runmat_builtins::BuiltinCatalogIdentity;
use runmat_value::SparseTensor;

pub(crate) struct OrthogonalFrame {
    factor: SparseQrDecomposition<f64>,
    signs: Vec<f64>,
    dimension: usize,
    runtime: Option<RuntimeContext>,
    owner: BuiltinCatalogIdentity,
}

fn failure(
    error: Error,
    runtime: Option<&RuntimeContext>,
    owner: BuiltinCatalogIdentity,
) -> RuntimeError {
    let mut result = match error {
        Error::Execution(source) => crate::builtins::common::map_control_flow_with_builtin(
            source.into_runtime_error_in_context(runtime),
            owner.name,
        ),
        Error::Admission(source) => crate::context::host_allocation::host_allocation_runtime_error(
            runtime,
            "RunMat:OrthogonalFrame:Allocation",
            "original QR frame workspace",
            source,
        ),
        source => crate::build_runtime_error(format!(
            "{}: orthogonal QR frame failed: {source}",
            owner.name
        ))
        .with_builtin(owner.name)
        .with_source(source)
        .build(),
    };
    result.gpu_gather_retry = crate::GpuGatherRetry::Never;
    result
}
fn capacity<T>(
    n: usize,
    runtime: Option<&RuntimeContext>,
    owner: BuiltinCatalogIdentity,
) -> BuiltinResult<Vec<T>> {
    runmat_value::exact_capacity_vec(n).map_err(|source| {
        failure(
            Error::Admission(HostAllocationError::Numeric(source)),
            runtime,
            owner,
        )
    })
}
fn require_budget(
    runtime: Option<&RuntimeContext>,
    budget: Option<&CpuCooperationBudget>,
    owner: BuiltinCatalogIdentity,
) -> BuiltinResult<()> {
    let matches = match (runtime, budget) {
        (None, None) => true,
        (Some(runtime), Some(budget)) => budget
            .cancellation_token()
            .same_generation(&runtime.cancellation()),
        _ => false,
    };
    if !matches {
        return Err(failure(
            Error::Admission(HostAllocationError::StaleAuthority),
            runtime,
            owner,
        ));
    }
    Ok(())
}
fn capture_runtime(
    runtime: Option<&RuntimeContext>,
    budget: Option<&CpuCooperationBudget>,
    owner: BuiltinCatalogIdentity,
) -> BuiltinResult<Option<RuntimeContext>> {
    require_budget(runtime, budget, owner)?;
    Ok(runtime.map(|runtime| {
        runtime
            .clone()
            .with_cancellation_token(budget.expect("paired original budget").cancellation_token())
    }))
}
async fn tick(
    budget: &mut Option<&mut CpuCooperationBudget>,
    runtime: Option<&RuntimeContext>,
    owner: BuiltinCatalogIdentity,
) -> BuiltinResult<()> {
    if let Some(budget) = budget.as_deref_mut() {
        budget
            .checkpoint(1)
            .await
            .map_err(|e| failure(Error::Execution(e), runtime, owner))?;
    }
    Ok(())
}
#[derive(Clone, Copy)]
enum Shape {
    Square,
    Thin,
}
impl OrthogonalFrame {
    /// One original RNG turn. Explicit None retains the existing unmanaged
    /// context-free stream/math path; it never creates a context or budget.
    pub(crate) async fn random(
        dimension: usize,
        runtime: Option<&RuntimeContext>,
        owner: BuiltinCatalogIdentity,
        mut budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<Option<Self>> {
        let owned_runtime = capture_runtime(runtime, budget.as_deref(), owner)?;
        let runtime = owned_runtime.as_ref();
        let count = dimension
            .checked_mul(dimension)
            .ok_or_else(|| failure(Error::DimensionMismatch, runtime, owner))?;
        let pointer_count = dimension
            .checked_add(1)
            .filter(|_| dimension != 0)
            .ok_or_else(|| failure(Error::DimensionMismatch, runtime, owner))?;
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            owner.name,
            "finite host-memory execution has no complete random QR frame fill bound",
        )?;
        let mut pointers = capacity(pointer_count, runtime, owner)?;
        let mut indices = capacity(count, runtime, owner)?;
        pointers.push(0usize);
        for _ in 0..dimension {
            for row in 0..dimension {
                indices.push(row);
                tick(&mut budget, runtime, owner).await?;
            }
            pointers.push(indices.len());
        }
        let mut turn =
            crate::builtins::common::random::acquire_original_turn(runtime, owner.name).await?;
        let values = match budget.as_deref_mut() {
            Some(budget) => {
                crate::builtins::common::random::generate_normal_cooperative(
                    &mut turn, count, owner.name, runtime, budget,
                )
                .await?
            }
            None => crate::builtins::common::random::generate_normal(&mut turn, count, owner.name)?,
        };
        drop(turn);
        let input = {
            let _entry = runtime.map(RuntimeContext::enter);
            SparseTensor::new(dimension, dimension, pointers, indices, values)
                .map_err(|detail| failure(Error::InvalidTopology(detail), runtime, owner))?
        };
        Self::factor_owned(&input, owned_runtime, owner, budget, Shape::Square).await
    }

    async fn factor_owned(
        input: &SparseTensor,
        owned_runtime: Option<RuntimeContext>,
        owner: BuiltinCatalogIdentity,
        mut budget: Option<&mut CpuCooperationBudget>,
        shape: Shape,
    ) -> BuiltinResult<Option<Self>> {
        let runtime = owned_runtime.as_ref();
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            owner.name,
            "finite host-memory execution has no complete orthogonal frame fill bound",
        )?;
        if input.rows == 0
            || input.cols == 0
            || match shape {
                Shape::Square => input.rows != input.cols,
                Shape::Thin => input.rows < input.cols,
            }
            || input.is_complex()
            || input.as_f64_slice().is_none()
        {
            return Err(failure(Error::DimensionMismatch, runtime, owner));
        }
        let factor = SparseQrDecomposition::<f64>::factor_optional(input, false, runtime)
            .await
            .map_err(|e| failure(e, runtime, owner))?;
        let mut signs = capacity(input.cols, runtime, owner)?;
        for column in 0..input.cols {
            let (rows, values) = factor
                .r_column_optional(column, runtime)
                .map_err(|e| failure(e, runtime, owner))?;
            let diagonal = rows.binary_search(&column).ok().map(|i| values[i]);
            let Some(value) = diagonal.filter(|v| v.is_finite() && *v != 0.0) else {
                return Ok(None);
            };
            signs.push(if value < 0.0 { -1.0 } else { 1.0 });
            tick(&mut budget, runtime, owner).await?;
        }
        factor
            .check_owner_optional(runtime)
            .map_err(|e| failure(Error::Admission(e), runtime, owner))?;
        Ok(Some(Self {
            factor,
            signs,
            dimension: input.rows,
            runtime: owned_runtime,
            owner,
        }))
    }
    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    /// Apply the retained Haar frame to one caller-owned vector. N+1 polls
    /// can transform their sum/simplex ray with one Householder application.
    pub(crate) async fn transform_into(
        &self,
        output: &mut [f64],
        mut budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<()> {
        let runtime = self.runtime.as_ref();
        require_budget(runtime, budget.as_deref(), self.owner)?;
        if output.len() != self.dimension() {
            return Err(failure(Error::DimensionMismatch, runtime, self.owner));
        }
        self.factor
            .check_owner_optional(runtime)
            .map_err(|e| failure(Error::Admission(e), runtime, self.owner))?;
        for value in output.iter() {
            if !value.is_finite() {
                return Err(failure(Error::NonFiniteInput, runtime, self.owner));
            }
            tick(&mut budget, runtime, self.owner).await?;
        }
        for (value, &sign) in output.iter_mut().zip(&self.signs) {
            *value *= sign;
            tick(&mut budget, runtime, self.owner).await?;
        }
        self.factor
            .apply_q_optional(output, 1, false, runtime)
            .await
            .map_err(|e| failure(e, runtime, self.owner))?;
        self.factor
            .check_owner_optional(runtime)
            .map_err(|e| failure(Error::Admission(e), runtime, self.owner))?;
        Ok(())
    }
}

/// Thin orthonormal embedding of an actual sparse basis. The complement of
/// the span is not exposed as a sampler direction; callers supply zero tail.
pub(crate) struct OrthogonalSpan(OrthogonalFrame);
impl OrthogonalSpan {
    pub(crate) async fn factor(
        input: &SparseTensor,
        runtime: Option<&RuntimeContext>,
        owner: BuiltinCatalogIdentity,
        budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<Option<Self>> {
        let runtime = capture_runtime(runtime, budget.as_deref(), owner)?;
        OrthogonalFrame::factor_owned(input, runtime, owner, budget, Shape::Thin)
            .await
            .map(|frame| frame.map(Self))
    }
    pub(crate) fn dimension(&self) -> usize {
        self.0.dimension()
    }
    pub(crate) fn rank(&self) -> usize {
        self.0.signs.len()
    }
    pub(crate) async fn embed_into(
        &self,
        output: &mut [f64],
        mut budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<()> {
        let runtime = self.0.runtime.as_ref();
        require_budget(runtime, budget.as_deref(), self.0.owner)?;
        if output.len() != self.dimension() {
            return Err(failure(Error::DimensionMismatch, runtime, self.0.owner));
        }
        for &value in &output[self.rank()..] {
            if value != 0.0 {
                return Err(failure(Error::DimensionMismatch, runtime, self.0.owner));
            }
            tick(&mut budget, runtime, self.0.owner).await?;
        }
        self.0.transform_into(output, budget).await
    }
}

#[cfg(test)]
mod tests;
