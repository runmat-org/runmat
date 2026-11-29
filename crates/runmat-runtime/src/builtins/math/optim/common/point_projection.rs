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
