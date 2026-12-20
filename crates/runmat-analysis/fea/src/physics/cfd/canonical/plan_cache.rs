//! Small cache of numerical plans shared across one prepared fluid source.

use super::CanonicalFluidPlan;
use runmat_execution::Digest;

/// Plans shared by the problems of one immutable prepared source. Capacity is small: a
/// steady study uses one sample; a transient study's interval endpoints are not retained.
#[derive(Default)]
pub struct CanonicalFluidPlanCache {
    plans: std::sync::Mutex<Vec<(Digest, std::sync::Arc<CanonicalFluidPlan>)>>,
}

const PLAN_CACHE_CAPACITY: usize = 2;

impl CanonicalFluidPlanCache {
    pub(super) fn get(&self, key: &Digest) -> Option<std::sync::Arc<CanonicalFluidPlan>> {
        let plans = self.plans.lock().unwrap_or_else(|e| e.into_inner());
        plans.iter().find(|(k, _)| k == key).map(|(_, p)| p.clone())
    }
    pub(super) fn insert(&self, key: Digest, plan: std::sync::Arc<CanonicalFluidPlan>) {
        let mut plans = self.plans.lock().unwrap_or_else(|e| e.into_inner());
        if plans.iter().any(|(k, _)| *k == key) {
            return;
        }
        if plans.len() == PLAN_CACHE_CAPACITY {
            plans.remove(0);
        }
        plans.push((key, plan));
    }
}
