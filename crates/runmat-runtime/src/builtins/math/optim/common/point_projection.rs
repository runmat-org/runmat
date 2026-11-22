//! Canonicalize redundant supplied decision coordinates before a solver
//! checks the original primal and dual certificate.

use super::ScalarCooperation;
use crate::BuiltinResult;
use std::future::Future;

pub(in crate::builtins::math::optim) trait PointProjection {
    fn apply<'a>(
        &'a mut self,
        point: &'a mut [f64],
        cooperation: &'a mut ScalarCooperation,
    ) -> impl Future<Output = BuiltinResult<bool>> + 'a;
}

pub(in crate::builtins::math::optim) struct KeepPoint;

impl PointProjection for KeepPoint {
    async fn apply(&mut self, _: &mut [f64], _: &mut ScalarCooperation) -> BuiltinResult<bool> {
        Ok(true)
    }
}

#[cfg(any(test, feature = "portfolio-qualification"))]
pub(in crate::builtins::math::optim) struct ProjectPoint<P>(pub P);

#[cfg(any(test, feature = "portfolio-qualification"))]
impl<P> PointProjection for ProjectPoint<P>
where
    P: std::ops::AsyncFnMut(&mut [f64], &mut ScalarCooperation) -> BuiltinResult<bool>,
{
    async fn apply(
        &mut self,
        point: &mut [f64],
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        (self.0)(point, cooperation).await
    }
}
