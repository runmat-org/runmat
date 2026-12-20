//! A preconditioner built on a symmetrically permuted matrix.

use crate::csr::CsrRef;
use crate::error::{SolverError, SolverResult};
use crate::operator::Preconditioner;
use crate::ordering::{order, Ordering, Permutation};
use crate::scalar::Scalar;

/// `M⁻¹ = Pᵀ M̃⁻¹ P`, where `M̃` is a preconditioner of `P A Pᵀ`: an incomplete factorization
/// in a better row order (reverse Cuthill–McKee for ILU), applied in `A`'s numbering.
pub struct Reordered<P> {
    permutation: Permutation,
    inner: P,
}

impl<P> Reordered<P> {
    /// Orders `matrix` by `ordering` and builds the inner preconditioner on `P A Pᵀ`.
    pub fn new<T: Scalar>(
        matrix: CsrRef<'_, T>,
        ordering: &Ordering,
        build: impl FnOnce(CsrRef<'_, T>) -> SolverResult<P>,
    ) -> SolverResult<Self> {
        let permutation = order(matrix, ordering)?;
        let permuted = matrix.submatrix(&permutation.perm, &permutation.perm);
        let inner = build(permuted.as_ref())?;
        Ok(Self { permutation, inner })
    }

    pub fn inner(&self) -> &P {
        &self.inner
    }

    pub fn permutation(&self) -> &Permutation {
        &self.permutation
    }
}

impl<T: Scalar, P: Preconditioner<T>> Preconditioner<T> for Reordered<P> {
    fn apply(&self, r: &[T], z: &mut [T]) -> SolverResult<()> {
        let perm = &self.permutation.perm;
        if r.len() != perm.len() || z.len() != perm.len() {
            return Err(SolverError::Dimension(
                "reordered preconditioner extents".into(),
            ));
        }
        let permuted = perm.iter().map(|&old| r[old]).collect::<Vec<_>>();
        let mut solved = vec![T::zero(); perm.len()];
        self.inner.apply(&permuted, &mut solved)?;
        for (new, &old) in perm.iter().enumerate() {
            z[old] = solved[new];
        }
        Ok(())
    }
    fn reference_apply_work(
        &self,
    ) -> SolverResult<Option<runmat_simulation_usage::OperationCount>> {
        self.inner.reference_apply_work()
    }
    fn label(&self) -> &'static str {
        "reordered"
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        self.inner.is_symmetric_positive_definite()
    }
}
